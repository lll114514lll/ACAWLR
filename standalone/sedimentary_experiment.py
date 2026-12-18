"""Isolated area2 ASPNN-backbone ablation with train-hole-only geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from ACAWLR.data_utils import DRILLHOLE_PATH, derive_interval_geometry, parse_lithology
from ACAWLR.sedimentary_interface import CHANNELS, experiment_config
from ACAWLR.voxel_prediction_data import VoxelPatchDataset
from ACAWLR.voxel_prediction_pipeline import VoxelPredictionPipeline
from ACAWLR.utils import ACAWLR_VoxelTrainer


def prepare_frame(workbook, area):
    frame = pd.read_excel(workbook, sheet_name=0)
    frame = frame[frame.mining_area.eq(area)].copy()
    frame['grain_size'] = frame.rock_type.map(lambda value: parse_lithology(value)[1] or parse_lithology(value)[0])
    observed = pd.to_numeric(frame.mineralized, errors='coerce')
    frame['target'] = (observed > 0).astype(np.float32).where(observed.notna())
    from ACAWLR.spatial_priors import _lithologic_interface_class
    frame['sandstone_indicator'] = frame.grain_size.map(_lithologic_interface_class).fillna(0).astype(np.float32)
    frame = derive_interval_geometry(frame)
    frame['depth_log'] = np.log1p((frame.depth_from + frame.depth_to) / 2).astype(np.float32)
    return frame


def make_grids(fit, queries, output, *, geometry, config, spacing, grid_spec=None):
    pipe = VoxelPredictionPipeline(
        ['sandstone_indicator', 'depth_log'], target_column='target',
        spatial_columns=['x', 'y', 'z'], base_channels=4, n_levels=1, n_coefficients=4,
        use_interval_voxel=True, training_config={'sedimentary_interface': {**config, 'enabled': geometry}})
    pipe.split_info = {'sedimentary_source_intervals': fit}
    if grid_spec is None:
        grid_spec = pipe._make_grid_spec(fit, spacing, pad_to=2)
    grid_spec['xy_bandwidth'] = spacing[0] * 2
    grid_spec['z_bandwidth'] = spacing[2] * 2
    grid_spec['target_dilation_radius_m'] = spacing
    training = pipe._build_split_grid(fit, grid_spec, hole_reference_df=fit)
    quantiles = training[2]['thickness_eval']['quantiles']
    heldout = [pipe._build_split_grid(frame, grid_spec, thickness_quantiles=quantiles,
                                     hole_reference_df=fit) for frame in queries]
    return pipe, training, heldout, grid_spec


def train_trial(pipe, training, output, config, epochs, patches, seed):
    geo, target, meta = training
    torch.manual_seed(seed)
    model = pipe._make_model(geo.shape[0], use_attention_fusion=False,
                             use_checkpoint=False, voxel_spacing=meta['spacing'])
    trainer = ACAWLR_VoxelTrainer(
        model, device=pipe.device, scheduler=None, lr=1e-4,
        enable_conservation=False, model_save_dir=str(output), log_dir=str(output / 'logs'),
        thickness_dz=meta['spacing'][2], thickness_spacing=meta['spacing'],
        thickness_loss_weight=.1, classification_loss_weight=1.)
    trainer.sedimentary_config = config
    trainer.inference_tile_size = (24, 24, 24)
    trainer.inference_tile_overlap = (8, 8, 8)
    observed = meta['classification_observation_mask']
    dataset = VoxelPatchDataset(
        geo, meta['target_raw_any_overlap'], patch_sizes=[(12, 16, 8)], n_samples=patches,
        voxel_meta=meta, classification_observation_mask=observed,
        sedimentary_fields=meta.get('sedimentary_constraint_fields'),
        enable_noise=False, pos_center_prob=.3, neg_ring_prob=.3, seed=seed)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    history = []
    geometry_history = []
    for epoch in range(epochs):
        dataset.set_epoch_scale(epoch)
        loss = trainer.train_epoch(loader)
        value = float(loss[0] if isinstance(loss, tuple) else loss)
        if not np.isfinite(value):
            raise RuntimeError('experimental training produced nonfinite loss')
        history.append(value)
        geometry_history.append(trainer.last_train_loss_components.get('sedimentary_geometry', 0.))
        print(f'[sedimentary] {output.name} epoch={epoch + 1}/{epochs} loss={value:.6f}')
    torch.save({'state_dict': model.state_dict(), 'config': config, 'channels': meta['all_channel_names'],
                'history': history, 'geometry_state': pipe._sedimentary_models.get(2).state
                if pipe._sedimentary_models.get(2) is not None else None}, output / 'checkpoint.pt')
    trainer.sedimentary_history = geometry_history
    return trainer, history


def score(trainer, grid):
    geo, target, meta = grid
    prediction = trainer.predict_grid(geo, voxel_meta=meta)
    mask = meta['classification_observation_mask'] & ~meta['padding_mask']
    true, probability = meta['target_raw_any_overlap'][mask], prediction[mask]
    usable = np.isfinite(probability)
    true, probability = true[usable], probability[usable]
    if len(np.unique(true)) < 2:
        return {'AP': None, 'AUC': None, 'n': len(true), 'positive': int(true.sum())}
    return {'AP': float(average_precision_score(true, probability)),
            'AUC': float(roc_auc_score(true, probability)), 'n': len(true), 'positive': int(true.sum())}


def postprocess(workbook, frame, meta, probability):
    from ACAWLR.geo_modeling.sources_observed import load_observed_orebody_pairs
    from ACAWLR.geo_modeling.run_gempy_modeling import _model_family
    from ACAWLR.geo_modeling.sheet1_evidence import rasterize_sheet1_mineralization
    from ACAWLR.geo_modeling.stratiform_mask import build_stratiform_geo_mask
    pairs, _ = load_observed_orebody_pairs(workbook_path=workbook, area_ids=[2])
    for pair in pairs:
        pair.provenance['_voxel_meta'] = meta
    labels, outcomes, _, _ = _model_family(pairs)
    if labels is None:
        raise RuntimeError('no supported Sheet11 GemPy body; third result cannot be produced')
    evidence = rasterize_sheet1_mineralization(frame, meta, area=2)
    observed = evidence['mask'] if isinstance(evidence, dict) else evidence[0]
    result = build_stratiform_geo_mask(labels, observed, meta)
    mask = result['mask']
    return np.where(mask, probability, np.nan), result


def write_products(output, frame, meta, baseline, soft, geometry, post, report):
    depth, row, column = np.meshgrid(meta['z_coords'], meta['y_coords'], meta['x_coords'], indexing='ij')
    voxels = pd.DataFrame({'x': column.ravel(), 'y': row.ravel(), 'z': depth.ravel(),
                           'probability_baseline_raw': baseline.ravel(),
                           'probability_soft_raw': soft.ravel(),
                           'probability_geology_postprocessed': post.ravel()})
    for index, name in enumerate(CHANNELS):
        voxels[name] = geometry[:, index]
    voxels['padding'] = meta['padding_mask'].ravel()
    path = output / 'area2_sedimentary_experiment.xlsx'
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        voxels.to_excel(writer, sheet_name='voxel_predictions', index=False)
        frame.to_excel(writer, sheet_name='source_intervals', index=False)
        pd.DataFrame(report['inner_selection']).to_excel(writer, sheet_name='inner_selection', index=False)
    displayed = pd.read_excel(path, sheet_name='voxel_predictions')
    displayed = displayed[~displayed.padding]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, field, title in zip(axes, ('probability_baseline_raw', 'probability_soft_raw',
                                       'probability_geology_postprocessed'),
                                   ('Baseline raw', 'Sedimentary soft raw', 'GemPy / geo_mask postprocessing')):
        plane = displayed.groupby(['y', 'x'])[field].max().unstack('x')
        artist = axis.pcolormesh(plane.columns, plane.index, plane.to_numpy(),
                                 cmap='YlOrRd', vmin=0, vmax=1, shading='nearest')
        holes = frame.groupby('hole_id')[['x', 'y']].first()
        axis.scatter(holes.x, holes.y, c='black', s=12, label='Boreholes')
        axis.set_title(title)
        axis.set_xlabel('X (m)')
        axis.set_ylabel('Y (m)')
        axis.legend(loc='upper right')
        fig.colorbar(artist, ax=axis, label='Mineralization probability')
    fig.savefig(output / 'area2_three_results.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    plane = displayed.groupby(['y', 'x'])['interface_confidence'].max().unstack('x')
    artist = axes[0].pcolormesh(plane.columns, plane.index, plane.to_numpy(), vmin=0, vmax=.5, shading='nearest')
    axes[0].set_title('Area2 confidence (maximum 0.5; outside hull = 0)')
    fig.colorbar(artist, ax=axes[0], label='Geometry weight')
    section = displayed[displayed.y == displayed.y.iloc[(len(displayed) // 2)]]
    artist = axes[1].scatter(section.x, section.z, c=section.interface_distance_signed,
                             cmap='RdBu_r', s=12, vmin=-50, vmax=50)
    axes[1].set_title('Implicit interface distance section')
    axes[1].set_ylabel('Z elevation (m)')
    fig.colorbar(artist, ax=axes[1], label='First-order signed distance (m)')
    fig.savefig(output / 'area2_interface_preview.png', dpi=180)
    plt.close(fig)
    (output / 'experiment_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workbook', default=DRILLHOLE_PATH)
    parser.add_argument('--output', type=Path, default=Path('ACAWLR/figure/sedimentary_experiment/area2'))
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--patches', type=int, default=32)
    parser.add_argument('--oof-only', action='store_true')
    parser.add_argument('--spacing', type=float, nargs=3, default=(50., 50., 10.))
    args = parser.parse_args()
    if args.epochs < 1 or args.patches < 2 or min(args.spacing) <= 0:
        raise ValueError('epochs/patches/spacing must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    frame = prepare_frame(args.workbook, 2)
    holes = np.random.RandomState(42).permutation(sorted(frame.hole_id.unique())).tolist()
    if len(holes) < 7:
        raise ValueError('experiment requires at least seven independent area2 holes')
    outer_fit = frame[frame.hole_id.isin(holes[:-2])]
    outer_test = frame[frame.hole_id.isin(holes[-2:])]
    inner_fit = outer_fit[outer_fit.hole_id != holes[-3]]
    inner_validation = outer_fit[outer_fit.hole_id == holes[-3]]
    config = experiment_config({'enabled': True})
    if args.oof_only:
        from ACAWLR.run_example import _build_composite_hole_oof_prior, _deployment_prior_state
        split = {'train_holes': {(2, hole) for hole in holes[:-2]},
                 'val_holes': set(), 'test_holes': {(2, hole) for hole in holes[-2:]},
                 'sedimentary_config': config, 'sedimentary_source_intervals': frame}
        augmented, columns = _build_composite_hole_oof_prior(frame, split, ['x', 'y', 'z'])
        augmented.to_excel(args.output / 'area2_sedimentary_oof.xlsx', index=False)
        state = _deployment_prior_state(split, 2)
        torch.save(state, args.output / 'area2_sedimentary_oof_deployment.pt')
        audit = {'rows': len(augmented), 'prior_columns': columns,
                 'prior_input_dim': state['prior_input_dim'],
                 'fit_holes': holes[:-2], 'test_holes': holes[-2:],
                 'uses_validation_test_labels': False, 'geometry_creates_positive_labels': False,
                 'geometry_available_in_full_train': state['sedimentary_interface_state'] is not None}
        audit['fold_geometry'] = split.get('sedimentary_oof_audit', [])
        (args.output / 'oof_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print(json.dumps(audit))
        return
    inner_trials = []
    extent_pipe = VoxelPredictionPipeline(['sandstone_indicator', 'depth_log'],
        use_interval_voxel=True, training_config={'sedimentary_interface': {'enabled': False}})
    shared_grid = extent_pipe._make_grid_spec(outer_fit, tuple(args.spacing), pad_to=2,
        x_range=(float(frame.x.min() - args.spacing[0]), float(frame.x.max() + args.spacing[0])),
        y_range=(float(frame.y.min() - args.spacing[1]), float(frame.y.max() + args.spacing[1])),
        vertical_reference_df=frame)
    pipe, training, heldout, _ = make_grids(inner_fit, [inner_validation], args.output,
        geometry=True, config=config, spacing=tuple(args.spacing), grid_spec=shared_grid)
    if pipe._sedimentary_models.get(2) is None:
        raise RuntimeError('inner-fold geometry unavailable; do not select ineffective soft weights')
    for tangent, cross in ((0., 0.), (.02, .002), (.05, .005)):
        trial = {**config, 'tangent_weight': tangent, 'cross_weight': cross}
        output = args.output / f'inner_{tangent}_{cross}'
        output.mkdir(exist_ok=True)
        trainer, history = train_trial(pipe, training, output, trial, args.epochs, args.patches, 42)
        metrics = score(trainer, heldout[0])
        inner_trials.append({'tangent': tangent, 'cross': cross, **metrics, 'loss': history[-1],
                             'geometry_loss': trainer.sedimentary_history[-1]})
        del trainer
        torch.cuda.empty_cache()
    supported = [trial for trial in inner_trials if trial['AP'] is not None]
    if not supported:
        raise RuntimeError('inner validation has no dual-class metric; cannot select lambda from test')
    best = max(supported, key=lambda trial: (trial['AP'], -trial['tangent'], -trial['cross']))
    chosen = {**config, 'tangent_weight': best['tangent'], 'cross_weight': best['cross']}
    baseline_pipe, baseline_grid, baseline_queries, grid_spec = make_grids(
        outer_fit, [outer_test], args.output, geometry=False, config=config,
        spacing=tuple(args.spacing), grid_spec=shared_grid)
    baseline_dir = args.output / 'baseline'
    baseline_dir.mkdir(exist_ok=True)
    trainer, _ = train_trial(baseline_pipe, baseline_grid, baseline_dir,
        {**config, 'enabled': False}, args.epochs, args.patches, 42)
    baseline_metrics = score(trainer, baseline_queries[0])
    baseline = trainer.predict_grid(baseline_grid[0], voxel_meta=baseline_grid[2])
    del trainer
    torch.cuda.empty_cache()
    soft_pipe, soft_grid, soft_queries, _ = make_grids(outer_fit, [outer_test], args.output,
        geometry=True, config=chosen, spacing=tuple(args.spacing), grid_spec=grid_spec)
    soft_dir = args.output / 'soft'
    soft_dir.mkdir(exist_ok=True)
    features_dir = args.output / 'features_only'
    features_dir.mkdir(exist_ok=True)
    features_trainer, _ = train_trial(soft_pipe, soft_grid, features_dir,
        {**chosen, 'tangent_weight': 0., 'cross_weight': 0.}, args.epochs, args.patches, 42)
    features_metrics = score(features_trainer, soft_queries[0])
    del features_trainer
    torch.cuda.empty_cache()
    trainer, _ = train_trial(soft_pipe, soft_grid, soft_dir, chosen, args.epochs, args.patches, 42)
    soft_metrics = score(trainer, soft_queries[0])
    soft = trainer.predict_grid(soft_grid[0], voxel_meta=soft_grid[2])
    meta = soft_grid[2]
    interface = soft_pipe._sedimentary_models[2]
    depth, row, column = np.meshgrid(meta['z_coords'], meta['y_coords'], meta['x_coords'], indexing='ij')
    geometry = interface.sample(np.column_stack([column.ravel(), row.ravel(), depth.ravel()]))
    post_status = 'available'
    try:
        post, post_info = postprocess(args.workbook, frame, meta, soft)
        post_audit = post_info.get('details', {})
    except Exception as exc:
        post = np.full_like(soft, np.nan)
        post_status = f'unavailable: {exc}'
        post_audit = {}
        print(f'[WARN] third postprocessed result unavailable: {exc}')
    report = {'experiment': 'area2_small_scale_ASPNN_backbone_ablation',
        'model': 'AnisotropicVoxelBackbone3D', 'epochs': args.epochs,
        'base_features': ['sandstone_indicator', 'depth_log'],
        'patches_per_epoch': args.patches, 'spacing_m': list(args.spacing),
        'conservation': 'disabled_in_isolated_ablation_not_production_training',
        'fit_holes': holes[:-2], 'test_holes': holes[-2:], 'inner_validation_hole': holes[-3],
        'inner_selection': inner_trials, 'selected_weights': chosen,
        'selection_source': 'outer_training_holes_inner_validation_AP_only',
        'baseline_test': baseline_metrics, 'soft_test': soft_metrics,
        'features_only_test': features_metrics,
        'soft_geometry_loss_history': trainer.sedimentary_history,
        'evaluation_role': 'diagnostic_two_test_holes_short_training_not_formal_improvement',
        'geometry': {name: value for name, value in interface.state.items() if name not in ('axes', 'fields', 'controls')},
        'postprocessing_status': post_status, 'postprocessing_audit': post_audit,
        'postprocessing_role': 'observation_conditioned_all_source_data_not_independent_evaluation',
        'plots_data_source': 'output_Excel_voxel_predictions_not_npz',
        'geometry_creates_positive_labels': False,
        'raw_predictions_preserved': True}
    write_products(args.output, frame, meta, baseline, soft, geometry, post, report)
    print(json.dumps({'baseline': baseline_metrics, 'soft': soft_metrics,
                      'selected': best, 'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
