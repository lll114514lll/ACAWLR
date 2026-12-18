import argparse
import gc
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ..data_utils import DRILLHOLE_PATH, PROVENANCE_CONFIG
from ..geo_modeling.current_geo_mask import build_current_geo_mask
from ..geo_modeling.mask_policy import resolve_interpretation_mask_policy
from ..geo_modeling.voxel_grid import load_area_volume_from_excel
from ..networks import ASPNN
from ..run_example import load_interval_data
from ..utils import ACAWLR_VoxelTrainer
from ..visual.grade_viz import plot_orebody_grade_3d
from ..visual.metrics_viz import plot_confusion_matrix
from ..visual.prospect_mapper import plot_depth_slices
from ..visual.resource_summary import apply_resource_density, calculate_resource_summary, plot_resource_summary
from ..visual.sample_population import plot_support_prediction_counts
from ..voxel_output_contract import interpretation_domains
from ..voxel_prediction_pipeline import VoxelPredictionPipeline
from ..voxel_prediction_config import ORE_DENSITY_T_M3


def fit_grade(area, directory, checkpoint_root, frame, features, spatial, target, split, epochs):
    checkpoint_dir = checkpoint_root / f'acawlr_voxel_area{area}'
    path = checkpoint_dir / 'best_model_voxel.pt'
    if not path.exists():
        path = checkpoint_dir / 'last_model_voxel.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    metadata = checkpoint['artifact_metadata']
    decision = metadata['voxel_decision']
    train = split['train_df']
    train = train[train.mining_area.eq(area)].copy()
    grid_spec = {'voxel_size': decision['effective_voxel_size_m'], 'pad_to': 2,
                 'x_range': decision['x_range'], 'y_range': decision['y_range'],
                 'z_range': decision['z_range'], 'xy_bandwidth': decision['bandwidth_m'][0],
                 'z_bandwidth': decision['bandwidth_m'][1],
                 'target_dilation_radius_m': decision['label_dilation_radius_m']}
    pipeline = VoxelPredictionPipeline(features, spatial_columns=spatial, target_column=target,
                                       use_interval_voxel=True, base_channels=6, n_levels=1,
                                       n_coefficients=4)
    geo, _, meta = pipeline._build_split_grid(train, grid_spec, grade_data=split['grade_data'])
    names = metadata['all_channel_names']
    geo = geo[[meta['all_channel_names'].index(name) for name in names]]
    state = checkpoint['model_state_dict']
    model = ASPNN(len(names), base_channels=state['geo_encoder.stem.0.weight'].shape[0],
                  n_levels=1, n_coefficients=state['spatial_coord_encoder.2.weight'].shape[0] - 1,
                  voxel_spacing=meta['spacing'])
    model.load_state_dict(state)
    direction = PROVENANCE_CONFIG.get(area, {'direction': (0., -1.)})['direction']
    boost = 1.
    for name in ('redox_index', 'redox_oxidized', 'redox_reduced'):
        if name in names:
            boost += max(0., float(geo[names.index(name)].mean()))
            break
    trainer = ACAWLR_VoxelTrainer(model, enable_conservation=False,
                                  model_save_dir=str(checkpoint_dir / 'grade_refresh'),
                                  log_dir=str(checkpoint_dir / 'grade_refresh' / 'logs'),
                                  artifact_metadata=metadata)
    model._direction_prior = torch.tensor([[direction[0] * boost, direction[1] * boost, 0.]],
                                           dtype=torch.float32, device=trainer.device)
    grade_meta = dict(meta['grade'])
    for key in ('valid_mask', 'inference_domain_mask', 'padding_mask'):
        grade_meta[key] = meta[key]
    torch.manual_seed(42 + area)
    result = trainer.train_grade_head(geo, grade_meta, n_epochs=epochs, patience=15)
    if trainer.writer is not None:
        trainer.writer.close()
    if not result.get('supported'):
        raise RuntimeError(result.get('reason', 'grade unavailable'))
    result['backbone_checkpoint'] = str(path)
    del trainer, model, geo, checkpoint, pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result, meta


def refresh(areas, root, checkpoint_root, workbook, epochs=80, density=ORE_DENSITY_T_M3):
    frame, features, spatial, target, _, split = load_interval_data(str(workbook))
    rows, reports = [], []
    for area in areas:
        directory = root / f'area{area}'
        source = directory / 'voxel_predictions.xlsx'
        if not source.exists():
            reports.append({'area': area, 'status': 'missing_probability_excel'})
            continue
        volume = load_area_volume_from_excel(area, source)
        probability, meta = volume['probability_raw'], volume['voxel_meta']
        result = None
        error = None
        try:
            result, fitted_meta = fit_grade(area, directory, checkpoint_root, frame, features,
                                            spatial, target, split, epochs)
            for axis in 'xyz':
                if not np.allclose(meta[f'{axis}_coords'], fitted_meta[f'{axis}_coords']):
                    raise ValueError(f'{axis} grade/probability grids differ')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            print(f'[WARN] area{area}: predicted grade unavailable: {error}', flush=True)
        geo_mask, geo_info = build_current_geo_mask(area, meta, directory, workbook)
        if geo_mask is None:
            raise RuntimeError(f'area{area}: geology unavailable: {geo_info}')
        controls = np.zeros(probability.shape[1:], dtype=bool)
        for control in geo_info.get('source_borehole_controls', []):
            column = abs(meta['x_coords'] - control['x']).argmin()
            row = abs(meta['y_coords'] - control['y']).argmin()
            controls[row, column] = True
        policy = resolve_interpretation_mask_policy(area, meta)
        geology = interpretation_domains(probability, meta, geo_mask, policy['boundary_m'], controls)['geology']
        plot_depth_slices(meta['x_coords'], meta['y_coords'], meta['z_coords'],
                          np.where(geology, probability, np.nan), input_order='DHW',
                          voxel_meta=meta, threshold=.5, save_dir=str(directory))
        labels = volume.get('target_raw_any_overlap')
        observed = volume.get('classification_eval_mask', volume.get('classification_observation_mask'))
        if labels is not None and observed is not None:
            selection = observed & np.isfinite(probability) & np.isfinite(labels)
            support = volume.get('inference_support_mask', volume['valid_mask'])
            selection &= support & meta['inference_domain_mask']
            plot_confusion_matrix(labels[selection], probability[selection], threshold=.6,
                                  save_dir=str(directory), prefix='voxel_', sample_split='train_observed_only')
            plot_support_prediction_counts(labels, probability, observed, support,
                                            directory, threshold=.6)
            audit = {'historical_requested_count': 15600, 'support_voxels': int(support.sum()),
                     'observed_voxels': int(selection.sum()),
                     'unknown_support_voxels': int((support & ~observed).sum()),
                     'cause': 'sample_definition_not_model_accuracy',
                     'same_count_cm_status': 'not_created_without_real_labels_for_unknown_voxels'}
            (directory / 'confusion_population_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        grade = None
        if result is not None:
            selection = geology & np.isfinite(result['predicted_conditional_grade_pct'])
            indices = np.argwhere(selection)
            table = pd.DataFrame({axis: np.asarray(meta[f'{axis}_coords'])[indices[:, column]]
                                  for axis, column in zip('xyz', (2, 1, 0))})
            fields = ('predicted_conditional_grade_pct', 'predicted_grade_std_pct',
                      'predicted_grade_ci95_low_pct', 'predicted_grade_ci95_high_pct',
                      'grade_prediction_extrapolated_mask')
            for field in fields:
                table[field] = result[field][selection]
            grade_excel = directory / 'predicted_grade.xlsx'
            table.to_excel(grade_excel, index=False)
            table = pd.read_excel(grade_excel)
            grade = np.full(probability.shape, np.nan, dtype=np.float32)
            indices = tuple(np.searchsorted(meta[f'{axis}_coords'], table[axis]) for axis in 'zyx')
            grade[indices] = table['predicted_conditional_grade_pct']
            _, body = calculate_resource_summary(probability, meta, geology, grade, area, threshold=.5)
            predicted_result = {'conditional_grade_pct': grade, 'grade_valid_mask': np.isfinite(grade),
                                'grade_semantics': 'model_prediction_including_unvalidated_extrapolation',
                                'source_excel': str(grade_excel), 'source_sheet': 'Sheet1'}
            figure = plot_orebody_grade_3d(probability, meta, body_mask=body, grade_result=predicted_result,
                                          area_label=f'area{area}',
                                          title_suffix='地质约束矿体 P≥0.50',
                                          save_path=str(directory / 'probability_grade_3d_predicted.png'))
            if figure is not None:
                plt.close(figure)
        row, _ = calculate_resource_summary(probability, meta, geology, grade, area, density_t_m3=density)
        row['grade_error'] = error
        rows.append(row)
        pd.DataFrame([row]).to_excel(directory / 'orebody_resource_summary.xlsx', index=False)
        plot_resource_summary([row], directory / 'orebody_resource_summary.png')
        reports.append({'area': area, 'grade_status': 'generated' if result is not None else 'unsupported',
                        'grade_error': error, 'source_probability_excel': str(source),
                        'grade_checkpoint': (result or {}).get('grade_checkpoint_path'),
                        'backbone_checkpoint': (result or {}).get('backbone_checkpoint')})
        print(f'[INFO] area{area}: grade={reports[-1]["grade_status"]} volume={row["orebody_volume_m3"]:,.0f} m3', flush=True)
    table = pd.DataFrame(rows)
    table.to_excel(root / 'orebody_resource_summary.xlsx', index=False)
    table.to_csv(root / 'orebody_resource_summary.csv', index=False, encoding='utf-8-sig')
    plot_resource_summary(rows, root / 'orebody_resource_summary.png')
    (root / 'grade_resource_refresh.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
    from ..orebody_resources import export_surface_resources
    export_surface_resources(split['grade_data'], root, density)
    return reports


def refresh_resource_quantities(root, density):
    table = pd.read_excel(root / 'orebody_resource_summary.xlsx')
    rows = [apply_resource_density(row, density) for row in table.to_dict('records')]
    table = pd.DataFrame(rows)
    table.to_excel(root / 'orebody_resource_summary.xlsx', index=False)
    table.to_csv(root / 'orebody_resource_summary.csv', index=False, encoding='utf-8-sig')
    for row in rows:
        directory = root / f'area{int(row["area"])}'
        directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_excel(directory / 'orebody_resource_summary.xlsx', index=False)
        plot_resource_summary([row], directory / 'orebody_resource_summary.png')
    plot_resource_summary(rows, root / 'orebody_resource_summary.png')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--areas', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--root', type=Path, default=Path(__file__).parents[1] / 'figure' / 'voxel')
    parser.add_argument('--checkpoints', type=Path, default=Path(__file__).parents[1] / 'checkpoints')
    parser.add_argument('--workbook', type=Path, default=Path(DRILLHOLE_PATH))
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--density-t-m3', type=float, default=ORE_DENSITY_T_M3)
    parser.add_argument('--quantity-only', action='store_true')
    parser.add_argument('--surface-only', action='store_true')
    args = parser.parse_args()
    if args.surface_only:
        from ..geo_modeling.sources_observed import load_drillhole_frames
        from ..orebody_resources import export_surface_resources
        _, grade_data = load_drillhole_frames(args.workbook)
        export_surface_resources(grade_data, args.root, args.density_t_m3)
    elif args.quantity_only:
        refresh_resource_quantities(args.root, args.density_t_m3)
    else:
        refresh(args.areas, args.root, args.checkpoints, args.workbook, args.epochs, args.density_t_m3)


if __name__ == '__main__':
    main()
