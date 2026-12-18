"""Train-fold implicit layer affinity as a weak model input and regularizer.

The implicit model is fitted from Sheet10/11 orebody top/bottom picks of
training holes only (geologist block polygons are dropped because they are
drawn from every hole).  It yields a continuous affinity in [0, 1]: 1 inside a
modelled layer, decaying with anisotropic distance (vertical and lateral
scales in metres) outside it.

* Model input: on the training grid every XY column takes the value from a
  GemPy fit that excludes the spatial fold of its nearest training hole
  (out-of-fold), so the network cannot read a training hole's own picks back
  from the channel.  Validation/test/inference grids use the full train fit.
* Training regulariser: probabilities above ``floor + (1 - floor) * affinity``
  are penalised on unobserved voxels only (observed labels stay authoritative).
* Optional fold-local Sheet1 corridors add weak shape information without
  modifying classification labels. All held-out hole observations stay excluded.
* Mapping weighting is opt-in; production uses a separate observation-constrained
  geological band and unchanged model probabilities by default.
"""

import contextlib
import hashlib
import io

import numpy as np
import pandas as pd

CHANNEL = 'implicit_layer_affinity'
DEFAULTS = {
    'enabled': False,
    'vertical_scale_m': 10.0,
    'lateral_scale_m': 150.0,
    'oof_folds': 5,
    'mapping_floor': 0.6,
    'loss_weight': 0.2,
    'apply_mapping_weight': False,
    'observed_shape_enabled': False,
    'observed_shape_extension_m': 200.,
    'inside_shape_weight': 0.05,
}


def implicit_layer_config(config=None):
    values = {**DEFAULTS, **(config or {})}
    for name in ('vertical_scale_m', 'lateral_scale_m'):
        if not np.isfinite(values[name]) or values[name] <= 0:
            raise ValueError(f'implicit_layer_prior.{name} must be positive and finite')
    if not 0.0 <= float(values['mapping_floor']) <= 1.0:
        raise ValueError('implicit_layer_prior.mapping_floor must be within [0, 1]')
    if not np.isfinite(values['loss_weight']) or values['loss_weight'] < 0:
        raise ValueError('implicit_layer_prior.loss_weight must be nonnegative')
    if int(values['oof_folds']) < 2:
        raise ValueError('implicit_layer_prior.oof_folds must be >= 2')
    if (not np.isfinite(values['observed_shape_extension_m']) or
            values['observed_shape_extension_m'] < 0):
        raise ValueError('implicit_layer_prior.observed_shape_extension_m must be nonnegative')
    if not np.isfinite(values['inside_shape_weight']) or values['inside_shape_weight'] < 0:
        raise ValueError('implicit_layer_prior.inside_shape_weight must be nonnegative')
    return values


def _hole_key(value):
    return str(value).strip().casefold()


def _layer_labels(grade_data, area, holes, voxel_meta):
    """GemPy label volume from the given holes' orebody picks; None if unmodelable."""
    from .geo_modeling.run_gempy_modeling import _model_family
    from .geo_modeling.sources_observed import load_observed_orebody_pairs

    intersections = grade_data['intersections']
    keep = (pd.to_numeric(intersections['area_id'], errors='coerce').eq(int(area)) &
            intersections['hole_id_norm'].map(_hole_key).isin({_hole_key(h) for h in holes}))
    subset = {**grade_data, 'intersections': intersections[keep], 'polygons': []}
    with contextlib.redirect_stdout(io.StringIO()):
        pairs, _ = load_observed_orebody_pairs(grade_data=subset, area_ids=[int(area)])
        for pair in pairs:
            pair.provenance['_voxel_meta'] = voxel_meta
        try:
            labels, outcomes, _, _ = _model_family(pairs)
        except Exception as exc:  # GemPy failures must not stop training
            return None, [f'{type(exc).__name__}: {exc}']
    reasons = [f"{o.object_key}:{o.status}" for o in outcomes]
    return (labels if labels is not None and np.any(labels) else None), reasons


def _affinity(labels, spacing, settings):
    from scipy.ndimage import distance_transform_edt
    if labels is None:
        return None
    inside = np.asarray(labels) > 0
    dx, dy, dz = map(float, spacing)
    # Metric anisotropy: one unit = vertical_scale vertically, lateral_scale in XY.
    sampling = (dz / settings['vertical_scale_m'],
                dy / settings['lateral_scale_m'], dx / settings['lateral_scale_m'])
    distance = distance_transform_edt(~inside, sampling=sampling)
    return np.exp(-distance).astype(np.float32)


def _grid_meta(meta):
    grid = {name: np.asarray(meta[name], dtype=np.float64)
            for name in ('x_coords', 'y_coords', 'z_coords', 'spacing', 'origin')}
    grid['shape'] = tuple(len(grid[name]) for name in ('z_coords', 'y_coords', 'x_coords'))
    return grid


def fit_layer_affinity(grade_data, area, train_frame, voxel_meta, config=None, oof=False):
    """Return ``(affinity, audit)`` on the voxel grid from training holes only."""
    from scipy.spatial import cKDTree
    from .spatial_training import spatial_hole_folds

    settings = implicit_layer_config(config)
    grid = _grid_meta(voxel_meta)
    holes = sorted({_hole_key(h) for h in train_frame['hole_id'].dropna()})
    full_labels, full_reasons = _shape_labels(grade_data, area, train_frame, grid, settings)
    full = _affinity(full_labels, grid['spacing'], settings)
    audit = {'source': 'train_holes_implicit_layers_and_optional_Sheet1_shape_polygons_dropped',
             'fit_holes': holes, 'uses_validation_or_test_labels': False,
             'full_fit_objects': full_reasons, 'settings': settings,
             'available': full is not None}
    if full is None:
        return np.zeros(grid['shape'], np.float32), audit
    if not oof:
        audit['channel_semantics'] = 'full_train_fit'
        return full, audit
    frame = train_frame.assign(hole_id=train_frame['hole_id'].map(_hole_key))
    folds = list(spatial_hole_folds(frame, int(settings['oof_folds'])))
    sites = frame.groupby('hole_id')[['x', 'y']].median()
    fold_of_hole = {}
    for fold, (_, held, _) in enumerate(folds):
        for hole in set(frame.iloc[held]['hole_id']):
            fold_of_hole[hole] = fold
    tree = cKDTree(sites[['x', 'y']].to_numpy(float))
    yy, xx = np.meshgrid(grid['y_coords'], grid['x_coords'], indexing='ij')
    nearest = sites.index.to_numpy()[tree.query(np.column_stack([xx.ravel(), yy.ravel()]))[1]]
    column_fold = np.array([fold_of_hole[h] for h in nearest]).reshape(xx.shape)
    result = np.zeros(grid['shape'], np.float32)
    fold_reasons = []
    for fold in range(len(folds)):
        retained = [h for h in holes if fold_of_hole.get(h) != fold]
        retained_frame = frame[frame['hole_id'].isin(retained)]
        labels, reasons = _shape_labels(grade_data, area, retained_frame, grid, settings)
        values = _affinity(labels, grid['spacing'], settings)
        fold_reasons.append({'fold': fold, 'objects': reasons, 'available': values is not None})
        if values is not None:
            result[:, column_fold == fold] = values[:, column_fold == fold]
    audit.update(channel_semantics='out_of_fold_by_nearest_training_hole_spatial_fold',
                 oof_folds=fold_reasons)
    return result, audit


def _shape_labels(grade_data, area, frame, grid, settings):
    labels, reasons = _layer_labels(grade_data, area, frame['hole_id'].dropna(), grid)
    if not settings.get('observed_shape_enabled'):
        return labels, reasons
    from .geo_modeling.production_evidence import production_evidence, constrain_production_geometry
    from .geo_modeling.stratiform_mask import build_stratiform_geo_mask
    from .geo_modeling.mask_policy import resolve_interpretation_mask_policy, stratiform_mask_kwargs

    evidence = production_evidence(frame, grid, area)
    base = np.zeros(grid['shape'], dtype=np.int32) if labels is None else labels
    parameters = stratiform_mask_kwargs(resolve_interpretation_mask_policy(area, grid))
    parameters['xy_extension_m'] = float(settings['observed_shape_extension_m'])
    result = build_stratiform_geo_mask(base, evidence['positive'], grid,
                                      observed_negative_mask=evidence['negative'], **parameters)
    mask, audit = constrain_production_geometry(result['mask'], evidence)
    audit.update(role='training_fold_only_weak_shape_not_classification_labels',
                 shape_voxels=int(mask.sum()))
    return (mask.astype(np.int32) if mask.any() else None), list(reasons) + [audit]


def insert_affinity_channel(result, affinity, audit, full_affinity=None):
    """Insert the affinity as a derived channel (kept out of core compression)."""
    geo, target, meta = result
    affinity = np.asarray(affinity, np.float32)
    if affinity.shape != geo.shape[1:]:
        raise ValueError(f'affinity shape {affinity.shape} != grid {geo.shape[1:]}')
    padding = meta.get('padding_mask')
    if padding is not None:
        affinity = np.where(np.asarray(padding, bool), 0., affinity).astype(np.float32)
    slices = meta['channel_slices']
    position = slices['derived'].stop
    geo = np.concatenate([geo[:position], affinity[None], geo[position:]], axis=0)
    meta = dict(meta)
    meta['derived_channel_names'] = list(meta.get('derived_channel_names', [])) + [CHANNEL]
    names = list(meta['all_channel_names'])
    names.insert(position, CHANNEL)
    meta['all_channel_names'] = names
    meta['name_to_idx'] = {name: index for index, name in enumerate(names)}
    meta['idx_to_name'] = {index: name for name, index in meta['name_to_idx'].items()}
    shift = lambda bounds: slice(bounds.start + 1, bounds.stop + 1)
    meta['channel_slices'] = {
        'core': slices['core'], 'derived': slice(slices['derived'].start, position + 1),
        'thickness': shift(slices['thickness']), 'lith_thick': shift(slices['lith_thick'])}
    meta['thickness_channel_idx'] = meta['channel_slices']['thickness'].start
    meta['thickness_channel_slice'] = meta['channel_slices']['thickness']
    meta['lith_thick_channel_idx'] = meta['channel_slices']['lith_thick'].start
    meta['lith_thick_channel_slice'] = meta['channel_slices']['lith_thick']
    meta['implicit_layer_prior'] = audit
    meta['implicit_layer_affinity_full'] = (
        np.asarray(full_affinity, np.float32) if full_affinity is not None else affinity)
    return geo, target, meta


def affinity_fingerprint(area, holes, voxel_meta):
    digest = hashlib.sha256(repr((str(area), sorted(holes))).encode())
    for name in ('x_coords', 'y_coords', 'z_coords', 'spacing'):
        digest.update(np.asarray(voxel_meta[name], np.float64).tobytes())
    return digest.hexdigest()


def soft_mapping_probability(probability, affinity, floor):
    """Down-weight off-layer probability; never zero it (soft constraint)."""
    probability = np.asarray(probability, np.float32)
    affinity = np.clip(np.asarray(affinity, np.float32), 0., 1.)
    if affinity.shape != probability.shape:
        raise ValueError('affinity must match probability shape')
    return (probability * (float(floor) + (1. - float(floor)) * affinity)).astype(np.float32)


def layer_prior_loss(logits, affinity, unobserved, floor, inside_weight=0.):
    """Hinge on probability above the layer ceiling, unobserved voxels only."""
    import torch
    probability = torch.sigmoid(logits).squeeze(1)
    ceiling = float(floor) + (1. - float(floor)) * affinity.clamp(0., 1.)
    mask = unobserved.bool()
    if probability.shape != ceiling.shape or mask.shape != probability.shape:
        raise ValueError('layer prior loss tensors must share BxDxHxW shape')
    if not mask.any():
        return logits.sum() * 0.
    excess = (probability - ceiling).clamp_min(0.)
    inside = affinity.clamp(0., 1.) * (1. - probability)
    return excess[mask].mean() + float(inside_weight) * inside[mask].mean()
