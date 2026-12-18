import argparse
import copy
import json
import random
import shutil
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ACAWLR.data_utils import DRILLHOLE_PATH
from ACAWLR.datasets import split_frames_by_hole_key
from ACAWLR.geo_modeling.connectivity_audit import audit_hole_connectivity
from ACAWLR.geo_modeling.current_geo_mask import build_current_geo_mask
from ACAWLR.geo_modeling.production_evidence import production_evidence, constrain_production_geometry
from ACAWLR.geo_modeling.sources_observed import load_drillhole_frames
from ACAWLR.geo_modeling.voxel_grid import write_voxel_excel
from ACAWLR.implicit_layer_prior import CHANNEL, _affinity, implicit_layer_config
from ACAWLR.run_example import load_interval_data
from ACAWLR.standalone.audit_current_mineralization import fingerprint
from ACAWLR.standalone.predict_connected_production import FrozenVoxelPredictor
from ACAWLR.standalone.render_production_evaluation_maps import map_fields, render
from ACAWLR.visual.production_3d import write_production_3d_suite
from ACAWLR.visual.threshold_reporting import heldout_split_report
from ACAWLR.voxel_prediction_config import AREA_VOXEL_CONFIG, DEFAULT_TRAINING_CONFIG
from ACAWLR.voxel_prediction_pipeline import VoxelPredictionPipeline
from ACAWLR.voxel_prediction_support import build_classification_evaluation_mask


def training_policy(epochs, smoke=False):
    config = copy.deepcopy(DEFAULT_TRAINING_CONFIG)
    main = config['area_overrides'][1]['aspnn_main']
    main.update(epochs=int(epochs), amp_enabled=False)
    if smoke:
        main.update(train_patches_per_epoch=16, batch_size=2, spatial_cv_folds=2)
        config['aspnn_main'].update(val_patches_per_epoch=8, spatial_cv_folds=2)
        config['redox_head'].update(epochs=1, patience=1)
        config['grade_head'].update(epochs=1, patience=1)
    return config


def run(output, workbook, epochs=80, device=None, smoke=False, prepare_only=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    workbook = Path(workbook).resolve()
    source = fingerprint(workbook)
    state = {'status': 'preparing', 'workbook': source, 'epochs': int(epochs),
             'smoke_only': bool(smoke), 'reference_image_is_training_target': False,
             'evaluation_policy': 'whole_hole_holdout_train_only_shape',
             'production_policy': 'all_source_conditioning_no_independent_score_claim',
             'weights_initialized_from_archive': False}

    def status(value, **fields):
        state.update(status=value, **fields)
        (output / 'run_status.json').write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')

    status('preparing')
    try:
        package = Path(__file__).resolve().parents[1]
        sources = list(package.glob('*.py'))
        for folder in ('geo_modeling', 'visual', 'standalone'):
            sources.extend((package / folder).glob('*.py'))
        source_files = []
        for path in sorted(sources):
            snapshot = output / 'code_snapshot' / path.relative_to(package)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, snapshot)
            source_files.append(fingerprint(path))
        (output / 'source_fingerprints.json').write_text(json.dumps(source_files, ensure_ascii=False, indent=2), encoding='utf-8')
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        frame, features, spatial, target, _, split = load_interval_data(str(workbook))
        config = training_policy(epochs, smoke)
        pipeline = VoxelPredictionPipeline(features, spatial_columns=spatial, target_column=target,
            base_channels=6, n_levels=1, n_coefficients=4, n_epochs=epochs,
            use_interval_voxel=True, training_config=config, device=device)
        pipeline.split_info = split
        pipeline.grade_data = split.get('grade_data')
        pipeline.classified_holes = split.get('classified_holes')
        pipeline.interface_metadata = copy.deepcopy(split.get('preprocessing', {}).get('interface', {}))
        (output / 'configuration.json').write_text(json.dumps(
            {'training': config, 'area1': AREA_VOXEL_CONFIG[1]}, ensure_ascii=False, indent=2), encoding='utf-8')
        if prepare_only:
            status('prepared_not_trained', area1_holes=int(frame.loc[frame.mining_area.eq(1), 'hole_id'].nunique()))
            return state
        status('training')
        pipeline.train_per_area(frame, [1], output_base=str(output / 'checkpoints/model'), split_info=split)
        result = pipeline.area_results.get(1)
        if not result or result.get('failed') or result.get('skipped') or 'trainer' not in result:
            raise RuntimeError('Area1 training did not produce a usable result: ' + str(result))
        status('exporting_independent')
        independent_root = output / 'independent'
        pipeline.export_voxel_artifacts(str(independent_root), areas=['area1'])
        independent = independent_root / 'area1'
        partitions = split_frames_by_hole_key(frame, split)[:3]
        assignment = pd.concat([part.loc[part.mining_area.eq(1), ['hole_id']].drop_duplicates().assign(split=name)
                                for name, part in zip(('train', 'validation', 'test'), partitions)])
        assignment.to_csv(independent / 'hole_split_assignment.csv', index=False, encoding='utf-8-sig')
        raw = np.asarray(result['probability_inference_raw'])
        meta = result['voxel_meta']
        write_voxel_excel(independent / 'voxel_predictions.xlsx', raw, meta, 1, grade_result=result.get('grade_result'))
        build_current_geo_mask(1, meta, independent, workbook)
        reports = {}
        for name, meta_key, volume_key, target_key in (
                ('validation', 'val_meta', 'val_prospect_volume_raw', '_val_target_grid'),
                ('test', 'test_meta', 'test_prospect_volume_raw', '_test_target_grid')):
            split_meta = result.get(meta_key)
            values = result.get(volume_key)
            if split_meta is None or values is None:
                continue
            truth = np.asarray(split_meta.get('target_raw_any_overlap', result[target_key]))
            selected, _ = build_classification_evaluation_mask(truth, voxel_meta=split_meta, split_name=name)
            selected &= np.isfinite(truth) & np.isfinite(values)
            if selected.any():
                reports[name] = heldout_split_report(truth[selected], np.asarray(values)[selected], {'production': .6}, name)
        if 'test' not in reports:
            raise RuntimeError('No independent test observations; do not fabricate a report')
        (independent / 'voxel_metrics_heldout.json').write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding='utf-8')
        status('production_inference')
        all_holes = frame[frame.mining_area.eq(1)].copy()
        decision = result['voxel_decision']
        grid = pipeline._make_grid_spec(all_holes, tuple(decision['effective_voxel_size_m']),
            int(decision['effective_estimate']['pad_to']), tuple(decision['x_range']),
            tuple(decision['y_range']), decision, vertical_reference_df=all_holes)
        geo, _, production_meta = pipeline._build_split_grid(all_holes, grid,
            thickness_quantiles=meta['thickness_eval']['quantiles'],
            hole_reference_df=all_holes, grade_data=pipeline.grade_data, include_block_targets=False)
        production_meta['area_id'] = 1
        production_meta['inference_domain_mask'] = ~np.asarray(production_meta['padding_mask'], dtype=bool)
        production = output / 'production'
        production.mkdir()
        geometry, geometry_audit = build_current_geo_mask(1, production_meta, production, workbook)
        if geometry is None:
            raise RuntimeError('Production implicit geometry unavailable')
        settings = implicit_layer_config(AREA_VOXEL_CONFIG[1]['implicit_layer_prior'])
        geo[production_meta['name_to_idx'][CHANNEL]] = _affinity(geometry, production_meta['spacing'], settings)
        trainer = result['trainer']
        frozen_state = {name: value.detach().cpu().clone() for name, value in trainer.model.state_dict().items()}
        predictor = FrozenVoxelPredictor(trainer.model,
            {'inference_tile_size': trainer.inference_tile_size, 'inference_tile_overlap': trainer.inference_tile_overlap}, trainer.device)
        probability = predictor.predict_grid(geo, voxel_meta=production_meta)
        probability = np.where(production_meta['inference_domain_mask'], probability, np.nan)
        grade = {}
        if result.get('grade_result', {}).get('supported'):
            grade_meta = dict(production_meta['grade'])
            grade_meta.update({name: production_meta[name] for name in ('valid_mask', 'padding_mask', 'inference_domain_mask')})
            grade = trainer.predict_grade_grid(geo, grade_meta)
            grade['supported'] = True
        if not all(torch.equal(value, trainer.model.state_dict()[name].detach().cpu()) for name, value in frozen_state.items()):
            raise RuntimeError('Production inference changed trained model state')
        write_voxel_excel(production / 'voxel_predictions.xlsx', probability, production_meta, 1, grade_result=grade)
        intervals, _ = load_drillhole_frames(workbook)
        evidence = production_evidence(intervals, production_meta, 1)
        geometry, constraints = constrain_production_geometry(geometry, evidence)
        controls = all_holes[['hole_id', 'x', 'y']].drop_duplicates('hole_id')
        domain = map_fields(probability, production_meta, geometry, controls)['production_domain']
        coverage, connectivity = audit_hole_connectivity(probability, production_meta, domain, controls)
        coverage.to_csv(production / 'drillhole_connectivity_audit.csv', index=False, encoding='utf-8-sig')
        np.savez_compressed(production / 'production_interpretation_domains.npz', geometry=domain,
                            excluded=evidence['excluded'], positive=evidence['positive'],
                            **{name: production_meta[name] for name in ('x_coords', 'y_coords', 'z_coords')})
        if evidence['audit']['outside_grid_holes'] or (evidence['positive'] & ~domain).any():
            raise RuntimeError('Production grid or boundary policy drops source-positive holes')
        suite = write_production_3d_suite(1, probability, production_meta, domain, intervals, production / 'production_3d', grade)
        render(1, independent, workbook, output / 'maps', production_directory=production)
        if fingerprint(workbook) != source:
            raise RuntimeError('Source workbook changed during retraining')
        status('complete', training_performed=True, production_3d=suite,
               production_constraints=constraints, geometry=geometry_audit, connectivity=connectivity,
               independent_test=reports['test'], resource_quantities_recomputed=False)
        return state
    except Exception as exc:
        status('failed', error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description='Retrain Area1 with fold-only implicit weak shape and full-source separate production 3-D suite')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workbook', type=Path, default=Path(DRILLHOLE_PATH))
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--device', default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    run(args.output, args.workbook, args.epochs, args.device, args.smoke, args.prepare_only)


if __name__ == '__main__':
    main()
