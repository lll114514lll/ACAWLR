import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import label

from ACAWLR.data_utils import DRILLHOLE_PATH
from ACAWLR.geo_modeling.sheet1_evidence import rasterize_sheet1_nonmineralized
from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel, write_voxel_excel
from ACAWLR.geo_modeling.xy_extension import extend_column_profiles
from ACAWLR.geo_modeling.production_evidence import production_evidence, constrain_production_geometry
from ACAWLR.implicit_layer_prior import _affinity, implicit_layer_config, insert_affinity_channel
from ACAWLR.networks import ASPNN
from ACAWLR.run_example import load_interval_data
from ACAWLR.standalone.audit_current_mineralization import fingerprint
from ACAWLR.standalone.render_production_evaluation_maps import map_fields, render
from ACAWLR.utils import ACAWLR_VoxelTrainer
from ACAWLR.voxel_prediction_config import AREA_VOXEL_CONFIG
from ACAWLR.voxel_prediction_data import build_voxel_from_intervals


class FrozenVoxelPredictor(ACAWLR_VoxelTrainer):
    def __init__(self, model, metadata, device):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.model.requires_grad_(False)
        self.scaler = None
        self.spatial_coords = None
        self.inference_tile_size = tuple(metadata['inference_tile_size'])
        self.inference_tile_overlap = tuple(metadata['inference_tile_overlap'])


def align_features(geo, meta, expected):
    names = list(meta['all_channel_names'])
    missing = sorted(set(expected) - set(names))
    if missing or len(expected) != len(set(expected)):
        raise ValueError('Frozen checkpoint has missing or duplicate channels: {}'.format(missing))
    return geo[[names.index(name) for name in expected]].astype(np.float32, copy=False)


def expanded_geometry(geometry, meta, controls, negative, extension_m):
    geometry = np.asarray(geometry, dtype=bool)
    meta = dict(meta)
    control_columns = np.zeros(geometry.shape[1:], dtype=bool)
    for point in controls.itertuples(index=False):
        column = int(np.abs(meta['x_coords'] - point.x).argmin())
        row = int(np.abs(meta['y_coords'] - point.y).argmin())
        if (abs(meta['x_coords'][column] - point.x) <= meta['spacing'][0] / 2 + 1e-6 and
                abs(meta['y_coords'][row] - point.y) <= meta['spacing'][1] / 2 + 1e-6):
            control_columns[row, column] = True
    meta['interpretation_control_columns'] = control_columns
    additions, audit = extend_column_profiles(geometry, meta, extension_m, negative)
    allowed = np.asarray(meta['inference_domain_mask'], dtype=bool)
    if meta.get('padding_mask') is not None:
        allowed &= ~np.asarray(meta['padding_mask'], dtype=bool)
    expanded = (geometry | additions) & allowed
    audit.update(original_domain_cells=int((geometry & allowed).sum()),
                 expanded_domain_cells=int(expanded.sum()),
                 added_in_domain_cells=int((expanded & ~geometry).sum()),
                 added_observed_negative_cells=int((additions & negative).sum()))
    return expanded, audit


def predict(area, directory, checkpoint_path, workbook, output, extension_m=200., device='cuda'):
    output.mkdir(parents=True, exist_ok=False)
    probability_path = directory / 'voxel_predictions.xlsx'
    geometry_path = directory / 'gempy_stratiform_geo_mask.npz'
    report_path = directory / 'voxel_metrics_heldout.json'
    paths = [checkpoint_path, workbook, probability_path, geometry_path, report_path]
    inputs = [fingerprint(path) for path in paths]
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    metadata = checkpoint['artifact_metadata']
    decision = metadata['voxel_decision']
    if int(decision['area_key']) != area:
        raise ValueError('Checkpoint area differs from requested production area')
    frame, features, _, target, _, split = load_interval_data(str(workbook))
    all_holes = frame[pd.to_numeric(frame.mining_area, errors='coerce').eq(area)].copy()
    train_holes = split['train_df']
    train_holes = train_holes[pd.to_numeric(train_holes.mining_area, errors='coerce').eq(area)].copy()
    controls = all_holes[['hole_id', 'x', 'y']].drop_duplicates('hole_id').sort_values('x')
    kwargs = {'feature_columns': features, 'target_column': target,
              'voxel_size': tuple(decision['effective_voxel_size_m']),
              'pad_to': int(decision['effective_estimate']['pad_to']),
              'x_range': tuple(decision['x_range']), 'y_range': tuple(decision['y_range']),
              'z_range': tuple(decision['z_range']),
              'xy_bandwidth': decision['bandwidth_m'][0], 'z_bandwidth': decision['bandwidth_m'][1],
              'target_dilation_radius_m': tuple(decision['label_dilation_radius_m'])}
    print('[production] Rebuild original train thickness quantiles; no optimizer or training')
    train_geo, _, train_meta = build_voxel_from_intervals(train_holes, **kwargs)
    expected_train = metadata['class_weight_audit']
    observed = np.asarray(train_meta['classification_observation_mask'], dtype=bool)
    train_target = np.asarray(train_meta['target_raw_any_overlap'])
    if (int((observed & (train_target > .5)).sum()) != expected_train['positives'] or
            int((observed & (train_target <= .5)).sum()) != expected_train['negatives']):
        raise ValueError('Reconstructed training labels differ from frozen checkpoint; do not guess preprocessing')
    quantiles = dict(train_meta['thickness_eval']['quantiles'])
    del train_geo, train_meta
    gc.collect()
    print('[production] Build full-source features including western holes')
    geo, target_grid, meta = build_voxel_from_intervals(
        all_holes, thickness_quantiles=quantiles, hole_reference_df=all_holes, **kwargs)
    meta['area_id'] = area
    meta['inference_domain_mask'] = ~np.asarray(meta['padding_mask'], dtype=bool)
    with np.load(geometry_path) as geometry_data:
        original_geometry = geometry_data['geo_mask'].astype(bool)
        for axis in ('x_coords', 'y_coords', 'z_coords'):
            if not np.allclose(geometry_data[axis], meta[axis], rtol=0, atol=1e-6):
                raise ValueError('Checkpoint grid and source geology axes differ')
    negative = rasterize_sheet1_nonmineralized(frame, meta, area)
    geometry, extension_audit = expanded_geometry(original_geometry, meta, controls, negative, extension_m)
    evidence = production_evidence(frame, meta, area)
    geometry, evidence_audit = constrain_production_geometry(geometry, evidence)
    extension_audit['production_evidence'] = evidence_audit
    settings = implicit_layer_config(AREA_VOXEL_CONFIG[area].get('implicit_layer_prior'))
    affinity = _affinity(geometry, meta['spacing'], settings)
    affinity_audit = {'source': 'all_source_connected_interpretation_production_only',
                      'available': True, 'uses_validation_or_test_labels': True,
                      'independent_evaluation': False, 'settings': settings}
    geo, target_grid, meta = insert_affinity_channel((geo, target_grid, meta), affinity, affinity_audit)
    geo = align_features(geo, meta, metadata['all_channel_names'])
    if not np.isfinite(geo).all():
        raise ValueError('Production features contain nonfinite values')
    state = checkpoint['model_state_dict']
    model = ASPNN(len(metadata['all_channel_names']),
                  base_channels=int(state['geo_encoder.stem.0.weight'].shape[0]),
                  n_levels=1, n_coefficients=int(state['spatial_coord_encoder.2.weight'].shape[0]) - 1,
                  voxel_spacing=meta['spacing'])
    model.load_state_dict(state, strict=True)
    direction = checkpoint.get('direction_prior')
    if direction is None:
        raise ValueError('Inference checkpoint must contain its exact saved direction prior')
    model._direction_prior = direction.to(device=device, dtype=torch.float32)
    predictor = FrozenVoxelPredictor(model, metadata, device)
    print('[production] Frozen-weight full-grid inference; FP32; no posthoc probability multiplier', flush=True)
    probability = predictor.predict_grid(geo, voxel_meta=meta)
    if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise ValueError('Production model returned invalid probability')
    for name, value in model.state_dict().items():
        if not torch.equal(value.detach().cpu(), state[name]):
            raise RuntimeError('Frozen inference changed model state: ' + name)
    production = output / 'production'
    production.mkdir()
    probability = np.where(meta['inference_domain_mask'], probability, np.nan).astype(np.float32)
    np.savez_compressed(production / 'gempy_stratiform_geo_mask.npz', geo_mask=geometry,
                         **{name: meta[name] for name in ('x_coords', 'y_coords', 'z_coords', 'spacing')},
                         metadata_json=json.dumps(extension_audit))
    excel_meta = {name: meta[name] for name in ('x_coords', 'y_coords', 'z_coords', 'spacing', 'valid_mask',
                                               'padding_mask', 'inference_domain_mask')}
    print('[production] Export new prediction Excel, keeping canonical independent inputs unchanged', flush=True)
    write_voxel_excel(production / 'voxel_predictions.xlsx', probability, excel_meta, area)
    baseline = load_area_volume_from_excel(area, probability_path)['probability_raw']
    fields = map_fields(probability, meta, geometry, controls)
    components, component_count = label(fields['production_domain'], np.ones((3, 3, 3)))
    hole_rows = []
    for point in controls.itertuples(index=False):
        column = int(np.abs(meta['x_coords'] - point.x).argmin())
        row = int(np.abs(meta['y_coords'] - point.y).argmin())
        selected = fields['production_domain'][:, row, column]
        positive = np.asarray(meta['classification_observation_mask'], dtype=bool)[:, row, column] & (meta['target_raw_any_overlap'][:, row, column] > .5)
        values = probability[:, row, column]
        codes = components[:, row, column][selected]
        hole_rows.append({'hole_id': point.hole_id, 'x': point.x, 'y': point.y,
                         'old_raw_column_max': float(np.nanmax(baseline[:, row, column])),
                         'production_raw_column_max': float(np.nanmax(values)),
                         'production_in_band_max': float(np.max(values[selected])) if selected.any() else None,
                         'observed_positive_voxels': int(positive.sum()),
                         'positive_interval_max': float(np.max(values[positive])) if positive.any() else None,
                         'geometry_component_ids': ','.join(map(str, np.unique(codes[codes > 0])))})
    pd.DataFrame(hole_rows).to_csv(output / 'hole_prediction_comparison.csv', index=False, encoding='utf-8-sig')
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Canonical inputs/checkpoint changed during inference')
    manifest = {'area': area, 'inputs': inputs, 'training_performed': False,
                'model_weights_changed': False, 'inference_precision': 'FP32',
                'full_source_holes': int(len(controls)), 'original_training_holes': int(train_holes.hole_id.nunique()),
                'production_input_semantics': 'all_source_observation_conditioned_not_independent_prediction',
                'frozen_test_metrics_unchanged': True, 'resource_quantities_recomputed': False,
                'posthoc_mapping_multiplier_applied': False,
                'train_thickness_quantiles_reused': quantiles, 'geometry_extension': extension_audit,
                'geometry_components_26': int(component_count), 'affinity': affinity_audit,
                'western_holes': hole_rows[:4], 'numerics': predictor.last_inference_numerics}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest['western_holes'], indent=2), flush=True)
    del predictor, model, geo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    render(area, directory, workbook, output / 'maps', production_directory=production)
    return manifest


def main():
    parser = argparse.ArgumentParser(description='Frozen-weight full-source production inference with bounded XY extension')
    parser.add_argument('--area', type=int, default=1)
    parser.add_argument('--directory', type=Path, default=Path('ACAWLR/figure/voxel/area1'))
    parser.add_argument('--checkpoint', type=Path, default=Path('ACAWLR/checkpoints/acawlr_voxel_area1/grade_head_model.pt'))
    parser.add_argument('--workbook', type=Path, default=Path(DRILLHOLE_PATH))
    parser.add_argument('--extension-m', type=float, default=200.)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    predict(args.area, args.directory, args.checkpoint, args.workbook, args.output, args.extension_m, args.device)


if __name__ == '__main__':
    main()
