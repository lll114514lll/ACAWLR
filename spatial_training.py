"""Hole-grouped spatial folds and observation-only training policies."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def spatial_hole_folds(frame, n_splits=5, hole_col='hole_id', area_col='mining_area'):
    from .datasets import make_hole_key_series

    keys = make_hole_key_series(frame, hole_col, area_col)
    coordinates = frame[['x', 'y']].apply(pd.to_numeric, errors='coerce')
    if not np.isfinite(coordinates.to_numpy()).all():
        raise ValueError('Spatial hole folds require finite physical XY coordinates')
    holes = coordinates.assign(group=keys).groupby('group', sort=False).median()
    sites = holes.groupby(['x', 'y'], sort=True).size().reset_index(name='holes')
    count = min(int(n_splits), len(sites))
    if count < 2:
        raise ValueError('Spatial CV requires at least two distinct drillhole XY sites')

    def partition(indices, parts):
        if parts == 1:
            return [indices]
        points = sites.loc[indices, ['x', 'y']].to_numpy(float)
        axis = int(np.argmax(np.ptp(points, axis=0)))
        ordered = indices[np.lexsort((points[:, 1 - axis], points[:, axis]))]
        left_parts = parts // 2
        cut = max(left_parts, min(len(ordered) - (parts - left_parts),
                                  int(round(len(ordered) * left_parts / parts))))
        return partition(ordered[:cut], left_parts) + partition(ordered[cut:], parts - left_parts)

    assignments = {}
    for fold, indices in enumerate(partition(np.arange(len(sites)), count)):
        for point in sites.loc[indices].itertuples():
            assignments[(point.x, point.y)] = fold
    group_fold = {group: assignments[(point.x, point.y)] for group, point in holes.iterrows()}
    fold_ids = keys.map(group_fold).to_numpy(int)
    for fold in range(count):
        heldout = fold_ids == fold
        yield np.flatnonzero(~heldout), np.flatnonzero(heldout), {
            'fold': fold, 'train_groups': set(keys[~heldout]),
            'test_groups': set(keys[heldout]), 'policy': 'recursive_physical_xy_blocks_whole_holes',
        }


def spatial_validation_holdout(frame, ratio=.2, hole_col='hole_id', area_col='mining_area'):
    if frame.empty:
        return frame.copy(), frame.copy(), set()
    sites = frame.groupby(hole_col)[['x', 'y']].median().drop_duplicates()
    if len(sites) < 2:
        return frame.copy(), frame.iloc[:0].copy(), set()
    folds = list(spatial_hole_folds(frame, max(2, int(round(1. / ratio))), hole_col, area_col))
    fit, heldout, context = folds[0]
    return frame.iloc[fit].copy(), frame.iloc[heldout].copy(), context['test_groups']


def spatial_train_validation_test(frame, test_ratio=.2, valid_ratio=.1,
                                  hole_col='hole_id', area_col='mining_area'):
    if not (0 <= test_ratio < 1 and 0 <= valid_ratio < 1 and test_ratio + valid_ratio < 1):
        raise ValueError('Spatial split ratios must be nonnegative and sum to less than one')
    fit, test, _ = (spatial_validation_holdout(frame, test_ratio, hole_col, area_col)
                    if test_ratio else (frame.copy(), frame.iloc[:0].copy(), set()))
    train, validation, _ = (
        spatial_validation_holdout(fit, valid_ratio / (1. - test_ratio), hole_col, area_col)
        if valid_ratio else (fit, fit.iloc[:0].copy(), set()))
    return train, validation, test


def nested_spatial_hole_folds(frame, n_splits=5, validation_ratio=.2,
                               hole_col='hole_id', area_col='mining_area'):
    for fit_index, test_index, context in spatial_hole_folds(
            frame, n_splits, hole_col, area_col):
        train, validation, _ = spatial_validation_holdout(
            frame.iloc[fit_index], validation_ratio, hole_col, area_col)
        yield train, validation, frame.iloc[test_index].copy(), context


def training_pos_weight(target, observed, valid=None):
    target = np.asarray(target, dtype=float)
    mask = np.asarray(observed, dtype=bool).copy()
    if mask.shape != target.shape:
        raise ValueError('Training observation mask must match classification target')
    if valid is not None:
        if np.shape(valid) != target.shape:
            raise ValueError('Training support mask must match classification target')
        mask &= np.asarray(valid, dtype=bool)
    mask &= np.isfinite(target)
    positives = int((mask & (target > .5)).sum())
    negatives = int((mask & (target <= .5)).sum())
    if min(positives, negatives) == 0:
        raise ValueError('Training fold requires both observed classes for pos_weight')
    return negatives / positives, {
        'source': 'unique_observed_training_fold_only', 'positives': positives,
        'negatives': negatives, 'pos_weight': negatives / positives,
        'uses_validation_or_test': False, 'uses_patch_frequencies': False,
    }


def boundary_hard_negatives(target, observed, spacing, radius_m=(150., 150., 15.),
                            reliable_negative=None):
    target = np.asarray(target, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    radius = np.asarray(radius_m, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    if (target.ndim != 3 or observed.shape != target.shape or radius.shape != (3,) or
            spacing.shape != (3,) or not np.isfinite(np.r_[radius, spacing]).all() or
            min(radius.min(), spacing.min()) <= 0):
        raise ValueError('Hard-negative policy needs matching DHW observations and positive XYZ metres')
    positive = np.argwhere(observed & np.isfinite(target) & (target > .5))
    negative_mask = observed & np.isfinite(target) & (target <= .5)
    if reliable_negative is not None:
        if np.shape(reliable_negative) != target.shape:
            raise ValueError('Reliable negative mask must match target')
        negative_mask &= np.asarray(reliable_negative, dtype=bool)
    negative = np.argwhere(negative_mask)
    result = np.zeros(target.shape, dtype=bool)
    if len(positive) and len(negative):
        scale = (spacing / radius)[::-1]
        distance, _ = cKDTree(positive * scale).query(negative * scale)
        selected = negative[distance <= 1. + 1e-9]
        result[tuple(selected.T)] = True
    return result


class SpatialCompositeHoleKFold:
    def __init__(self, n_splits=5, seed=42):
        self.n_splits, self.seed = int(n_splits), int(seed)

    def split(self, contract):
        yield from spatial_hole_folds(contract.frame, self.n_splits,
                                     contract.hole_col, contract.area_col)


def estimate_site_voxel_labels(frame, dz, target_col='target', hole_col='hole_id'):
    """Estimate observed positive/negative Z-voxels per drillhole.

    Mirrors the half-open interval/voxel overlap ledger: a voxel is positive
    when any mineralized interval overlaps it (thin layers included), and
    negative when only non-mineralized intervals overlap it.  Holes sharing
    an XY site share grid columns, so cells are unioned per (x, y) site.
    Returns ``{hole: (positive, negative)}`` with each site's counts assigned
    to its first hole and zero to co-located holes.
    """
    if not {'z_top_absolute', 'z_bottom_absolute', 'x', 'y'}.issubset(frame.columns):
        raise ValueError('Voxel label estimation needs x, y, z_top_absolute and z_bottom_absolute')
    dz = float(dz)
    low = frame[['z_top_absolute', 'z_bottom_absolute']].min(axis=1).to_numpy(float)
    high = frame[['z_top_absolute', 'z_bottom_absolute']].max(axis=1).to_numpy(float)
    finite = np.isfinite(low) & np.isfinite(high)
    origin = float(np.nanmin(low)) - dz
    target = pd.to_numeric(frame[target_col], errors='coerce').to_numpy(float)
    sites, positive, observed = {}, {}, {}
    for hole, x, y, z0, z1, value, ok in zip(
            frame[hole_col], frame['x'], frame['y'], low, high, target, finite):
        site = (float(x), float(y))
        site_holes = sites.setdefault(site, [])
        if hole not in site_holes:
            site_holes.append(hole)
        if not ok or not np.isfinite(value) or z1 - z0 <= 0:
            continue
        start = int(np.floor((z0 - origin) / dz))
        stop = max(start, int(np.ceil((z1 - origin) / dz)) - 1)
        cells = range(start, stop + 1)
        observed.setdefault(site, set()).update(cells)
        if value > 0:
            positive.setdefault(site, set()).update(cells)
    result = {}
    for site, holes in sites.items():
        pos = len(positive.get(site, ()))
        neg = len(observed.get(site, set()) - positive.get(site, set()))
        result[holes[0]] = (pos, neg)
        for hole in holes[1:]:
            result[hole] = (0, 0)
    return result


def support_aware_spatial_split(frame, test_ratio=.2, valid_ratio=.1, dz=5.,
                                hole_col='hole_id', area_col='mining_area',
                                target_col='target', validation_gates=None,
                                test_gates=None, safety_margin=1.1):
    """Choose spatial XY blocks so validation and test both have class support.

    Candidates are the same recursive physical-XY whole-hole blocks used by
    :func:`spatial_train_validation_test`; every test block and, inside its
    complement, every validation block is scored with label *counts* only
    (never model outputs).  Among candidates meeting all gates for both
    splits, the one keeping the most training positives wins (ties keep block
    order, so an adequate default split is preserved).  Candidates clearing
    every gate by ``safety_margin`` are preferred, since the counts are a
    pre-voxelization estimate.  When no candidate is
    feasible the default blocks are kept unchanged and the result is flagged.
    """
    if not (0 < test_ratio < 1 and 0 < valid_ratio < 1 and test_ratio + valid_ratio < 1):
        raise ValueError('Support-aware split needs positive ratios summing below one')
    labels = estimate_site_voxel_labels(frame, dz, target_col, hole_col)
    # Defaults mirror check_val_support(); callers pass area-specific gates.
    base = {'min_positive': 30, 'min_negative': 30, 'min_holes': 2, 'min_samples': 200}
    gates = {'validation': {**base, **(validation_gates or {})},
             'test': {**base, **(test_gates or {})}}

    def support(part):
        holes = set(part[hole_col])
        pos = sum(labels.get(hole, (0, 0))[0] for hole in holes)
        neg = sum(labels.get(hole, (0, 0))[1] for hole in holes)
        return {'holes': len(holes), 'positive': pos, 'negative': neg}

    def score(stats, gate):
        return min(stats['positive'] / gate['min_positive'],
                   stats['negative'] / gate['min_negative'],
                   stats['holes'] / gate['min_holes'],
                   (stats['positive'] + stats['negative']) / gate['min_samples'])

    candidates = []
    test_folds = list(spatial_hole_folds(
        frame, max(2, int(round(1. / test_ratio))), hole_col, area_col))
    for test_index, (fit_index, held_index, _) in enumerate(test_folds):
        fit, test = frame.iloc[fit_index], frame.iloc[held_index]
        fit_sites = fit.groupby(hole_col)[['x', 'y']].median().drop_duplicates()
        if len(fit_sites) < 2:
            continue
        val_ratio = valid_ratio / (1. - test_ratio)
        for val_index, (train_index, val_held, _) in enumerate(spatial_hole_folds(
                fit, max(2, int(round(1. / val_ratio))), hole_col, area_col)):
            train, validation = fit.iloc[train_index], fit.iloc[val_held]
            stats = {'train': support(train), 'validation': support(validation),
                     'test': support(test)}
            worst = min(score(stats['validation'], gates['validation']),
                        score(stats['test'], gates['test']))
            candidates.append((worst, test_index, val_index, train, validation, test, stats))
    if not candidates:
        train, validation, test = spatial_train_validation_test(
            frame, test_ratio, valid_ratio, hole_col, area_col)
        return train.copy(), validation.copy(), test.copy(), {
            'policy': 'recursive_physical_xy_blocks_whole_holes',
            'support_feasible': False, 'reason': 'no_spatial_candidates'}
    feasible = [item for item in candidates if item[0] >= 1.]
    robust = [item for item in feasible if item[0] >= float(safety_margin)]
    # max() returns the first maximal item, so ties keep block order.
    chosen = (max(robust or feasible, key=lambda item: item[6]['train']['positive'])
              if feasible else candidates[0])
    worst, test_index, val_index, train, validation, test, stats = chosen
    return train.copy(), validation.copy(), test.copy(), {
        'policy': 'support_aware_recursive_physical_xy_blocks_whole_holes',
        'support_feasible': bool(feasible), 'worst_support_ratio': float(worst),
        'test_block': int(test_index), 'validation_block': int(val_index),
        'default_blocks_kept': bool(test_index == 0 and val_index == 0),
        'n_candidates': len(candidates), 'n_feasible': len(feasible),
        'n_robust': len(robust), 'safety_margin': float(safety_margin),
        'estimated_voxel_support': stats, 'dz_m': float(dz),
        'gates': gates,
        'selection_inputs': 'label_counts_only_no_model_outputs',
    }
