import json
import os
import tempfile
from io import StringIO

import numpy as np
import pandas as pd
import torch


CAPABILITY_COMPONENTS = (
    ('voxel_mineralization', 'mineralization', 'binary_voxel'),
    ('voxel_lithology', 'lithology_proportion', 'three_class_proportion'),
    ('voxel_redox_legacy', 'redox_signed_proxy', 'legacy_regression'),
    ('voxel_redox_class', 'redox_color_proxy_binary_v1', 'binary_voxel'),
    ('voxel_grade', 'conditional_grade_pct', 'heteroscedastic_regression'),
    ('tabular_baseline', 'mineralization', 'binary_interval'),
    ('segment_geological_gnnwr', 'mineralization', 'binary_interval'),
    ('spatial_field_refiner', 'prospectivity_field', 'derived_refinement'),
    ('drillhole_gnnwr', 'mineralized_hole', 'binary_drillhole'),
    ('conservation', 'lithology_thickness', 'derived_conservation'),
)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run_compile_smoke():
    """Exercise the formal redox head through forward/backward/step/checkpoint."""
    from ACAWLR.networks import AnisotropicVoxelBackbone3D
    from ACAWLR.utils import ACAWLR_VoxelTrainer

    torch.manual_seed(42)
    model = AnisotropicVoxelBackbone3D(
        geo_channels=3, base_channels=4, n_levels=1,
        n_coefficients=2, use_attention_fusion=False, n_lithologies=3)
    with tempfile.TemporaryDirectory(prefix='acawlr_compile_smoke_') as tmp_dir:
        trainer = ACAWLR_VoxelTrainer(
            model, device=torch.device('cpu'), enable_conservation=False,
            model_save_dir=tmp_dir, log_dir=tmp_dir)
        shape = (8, 8, 8)
        geo = np.random.RandomState(42).normal(
            size=(3, *shape)).astype(np.float32)
        target = np.zeros(shape, dtype=np.int8)
        target[..., shape[-1] // 2:] = 1
        meta = {
            'all_channel_names': ['redox_index', 'lith_color_red', 'independent'],
            'redox': {
                'target_grid': target,
                'observed_mask': np.ones(shape, dtype=bool),
                'conflict_mask': np.zeros(shape, dtype=bool),
                'source_grid': np.ones(shape, dtype=np.uint8),
                'hole_code_grid': np.zeros(shape, dtype=np.int32),
                'label_mode': 'color_proxy_binary_v1',
            },
        }
        result = trainer.train_redox_class_head(
            geo, meta, geo, meta, n_epochs=2, patience=2)
        prediction = trainer.predict_redox_grid(geo, meta)
        checkpoint_roundtrip = os.path.exists(os.path.join(
            trainer.model_save_dir, 'best_model_multitask.pt'))
        if checkpoint_roundtrip:
            checkpoint = torch.load(
                os.path.join(trainer.model_save_dir, 'best_model_multitask.pt'),
                map_location='cpu', weights_only=False)
            checkpoint_roundtrip = bool(
                checkpoint.get('trained') and
                checkpoint.get('class_names') == ['reduced', 'oxidized'])
    passed = bool(
        result.get('trained') and result.get('gradient_verified') and
        result.get('parameter_changed') and prediction.get('supported') and
        np.asarray(prediction.get('probability_reduced')).shape == shape and
        np.allclose(
            prediction['probability_reduced'] +
            prediction['probability_oxidized'], 1.0, atol=1e-6))
    return {
        'passed': passed,
        'target': 'redox_color_proxy_binary_v1',
        'two_logit_shape': [1, 2, *shape],
        'gradient_verified': bool(result.get('gradient_verified')),
        'parameter_changed': bool(result.get('parameter_changed')),
        'checkpoint_roundtrip': checkpoint_roundtrip,
    }


def _row(component, target, task_type, **values):
    row = {
        'component': component,
        'target': target,
        'task_type': task_type,
        'status': 'UNSUPPORTED_NO_DATA',
        'present': False,
        'loss_wired': False,
        'gradient_verified': False,
        'trained': False,
        'data_supported': False,
        'formal_predictable': False,
        'artifact_present': False,
        'metrics_split': None,
        'formal': False,
        'reason': None,
    }
    row.update(values)
    return row


def _has_independent_test(result):
    """Return true only for explicit, independent test evidence."""
    if not isinstance(result, dict) or result.get('failed') or result.get('skipped'):
        return False
    split = result.get('metrics_split', result.get('evaluation_split'))
    if str(split).casefold() != 'test':
        return False
    return result.get('test_available', True) is not False


def _trained_result(result):
    """Do not treat a trainer object alone as proof of completed training."""
    if not isinstance(result, dict) or result.get('failed') or result.get('skipped'):
        return False
    return bool(result.get('trained') or result.get('history') or
                (result.get('trainer') is not None and result.get('metrics') is not None))


def _set_training_status(row, results, *, reason):
    completed = [r for r in results if _trained_result(r)]
    independent = [r for r in completed if _has_independent_test(r)]
    row['trained'] = bool(completed)
    row['formal'] = bool(independent)
    row['formal_predictable'] = bool(independent)
    row['metrics_split'] = next((
        r.get('metrics_split', r.get('evaluation_split'))
        for r in independent or completed
        if r.get('metrics_split', r.get('evaluation_split'))), None)
    if independent:
        row['status'] = 'FORMAL_TRAINED'
    elif completed:
        row['status'] = 'TRAINED_TRAIN_ONLY'
        row['reason'] = reason
    return row


def build_capability_report(voxel_pipeline=None, all_area_results=None,
                            refined_maps=None, drillhole_results=None,
                            compile_smoke=None):
    rows = {name: _row(name, target, task_type)
            for name, target, task_type in CAPABILITY_COMPONENTS}

    voxel_results = []
    if voxel_pipeline is not None:
        voxel_results.extend((voxel_pipeline.area_results or {}).values())
        if voxel_pipeline.total_result:
            voxel_results.append(voxel_pipeline.total_result)
    trained_voxel = [r for r in voxel_results if _trained_result(r)]
    if trained_voxel:
        mineral = rows['voxel_mineralization']
        mineral.update(
            present=True, loss_wired=True, data_supported=True,
            artifact_present=any(
                r.get('prospect_volume_raw') is not None for r in trained_voxel))
        _set_training_status(
            mineral, trained_voxel,
            reason='trained, but no independent test evaluation is available')

        lith = rows['voxel_lithology']
        lith.update(
            status='DERIVED_NONLEARNED', present=True, data_supported=True,
            formal_predictable=False, artifact_present=any(
                r.get('voxel_semantics') is not None for r in trained_voxel),
            metrics_split='train', formal=False,
            reason='frozen_lithology_prior derived from conservation metadata')

        legacy = rows['voxel_redox_legacy']
        legacy.update(
            status='PREDICT_ONLY_UNTRAINED', present=True,
            formal_predictable=False, reason='legacy head is not wired to a trainable loss')

        redox_results = [r.get('redox_result') or {} for r in trained_voxel]
        supported_redox = [r for r in redox_results if r.get('supported')]
        trained_redox = [r for r in supported_redox if r.get('trained')]
        redox = rows['voxel_redox_class']
        redox.update(
            present=bool(supported_redox),
            loss_wired=any(r.get('loss_wired') or r.get('trained')
                           for r in supported_redox),
            data_supported=bool(supported_redox))
        if trained_redox:
            _set_training_status(
                redox, trained_redox,
                reason='redox head trained, but no independent test evaluation is available')
            redox.update(
                gradient_verified=all(r.get('gradient_verified', False)
                                       for r in trained_redox),
                artifact_present=any(r.get('predictions_by_split')
                                     for r in trained_redox))
        elif supported_redox:
            redox.update(
                status='FORMAL_TRAINABLE_NOT_TRAINED',
                reason=next((r.get('reason') for r in supported_redox
                             if r.get('reason')),
                            'redox target is supported but no completed training result exists'))
        else:
            redox.update(
                status='UNSUPPORTED_NO_DATA',
                reason=next((r.get('reason') for r in redox_results
                             if r.get('reason')), 'no supported redox target'))

        grade_results = [r.get('grade_result') or {} for r in trained_voxel]
        supported_grade = [r for r in grade_results if r.get('supported')]
        grade = rows['voxel_grade']
        grade.update(
            present=bool(supported_grade),
            loss_wired=any(r.get('loss_wired', False) for r in supported_grade),
            data_supported=bool(supported_grade))
        if supported_grade:
            grade.update(
                status=('TRAINED_TRAIN_ONLY' if any(
                    r.get('trained') for r in supported_grade)
                        else 'FORMAL_TRAINABLE_NOT_TRAINED'),
                trained=any(r.get('trained') for r in supported_grade),
                gradient_verified=all(r.get('gradient_verified', False)
                                      for r in supported_grade),
                formal_predictable=False, artifact_present=any(
                    r.get('predictions') is not None for r in supported_grade),
                metrics_split=next((r.get('metrics_split') for r in supported_grade
                                    if r.get('metrics_split')), 'train'),
                formal=False,
                reason='grade head reports support-fit diagnostics without independent test evidence')
        else:
            grade.update(status='UNSUPPORTED_NO_DATA', reason='no supported grade target')

        cons = rows['conservation']
        has_cons = any(getattr(r.get('trainer'), '_cons_T_grid', None) is not None
                       for r in trained_voxel)
        cons.update(
            status=('DERIVED_NONLEARNED' if has_cons else 'UNSUPPORTED_NO_DATA'),
            present=has_cons, data_supported=has_cons,
            formal_predictable=False, artifact_present=has_cons,
            reason='T/p/t are constrained derived fields, not an independent target')

    area_results = all_area_results or {}
    if area_results:
        # This input is the GeologicalGNNWR result in the current runner; do
        # not duplicate its evidence as a separate tabular baseline.
        segment_results = [r for r in area_results.values()
                           if isinstance(r, dict) and not r.get('skipped')
                           and not r.get('failed')]
        segment = rows['segment_geological_gnnwr']
        segment.update(
            present=bool(segment_results), data_supported=bool(segment_results),
            loss_wired=any(r.get('loss_wired', False) for r in segment_results),
            artifact_present=bool(segment_results))
        _set_training_status(
            segment, segment_results,
            reason='trained, but no independent test evaluation is available')
        if not segment_results:
            segment['reason'] = 'no completed GeologicalGNNWR result'
        rows['tabular_baseline']['reason'] = (
            'baseline evidence was not supplied separately from GeologicalGNNWR')

    if refined_maps:
        rows['spatial_field_refiner'].update(
            status='DERIVED_NONLEARNED', present=True, data_supported=True,
            formal_predictable=False, artifact_present=True,
            reason='refines a trained prospectivity field; upstream validation is required')
    if drillhole_results:
        results = [r for r in drillhole_results.values() if isinstance(r, dict)] \
            if isinstance(drillhole_results, dict) else [
                r for r in drillhole_results if isinstance(r, dict)]
        row = rows['drillhole_gnnwr']
        completed = [r for r in results if _trained_result(r)]
        row.update(
            present=bool(completed), data_supported=bool(completed),
            loss_wired=any(r.get('loss_wired', False) for r in completed),
            artifact_present=bool(completed))
        _set_training_status(
            row, completed,
            reason='trained, but no independent test evaluation is available')
        if not completed:
            row['reason'] = 'no completed drillhole result'

    return {
        'schema_version': 1,
        'compile_smoke': compile_smoke,
        'components': list(rows.values()),
    }


def _atomic_write_text(path, payload):
    """Write UTF-8 text with replace-on-success and read-back validation."""
    directory = os.path.dirname(os.path.abspath(path)) or '.'
    basename = os.path.basename(path)
    fd, temporary = tempfile.mkstemp(
        prefix=f'.{basename}.', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        with open(temporary, 'r', encoding='utf-8', newline='') as handle:
            if handle.read() != payload:
                raise IOError(f'atomic read-back validation failed: {path}')
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_capability_report(report, save_dir='./figure'):
    os.makedirs(save_dir, exist_ok=True)
    json_path = os.path.join(save_dir, 'capability_report.json')
    csv_path = os.path.join(save_dir, 'capability_report.csv')
    safe = _json_safe(report)
    json_payload = json.dumps(safe, ensure_ascii=False, indent=2, sort_keys=True)
    _atomic_write_text(json_path, json_payload)
    csv_buffer = StringIO()
    pd.DataFrame(safe['components']).to_csv(
        csv_buffer, index=False, encoding='utf-8-sig')
    _atomic_write_text(csv_path, chr(0xfeff) + csv_buffer.getvalue())
    print('\n  当前训练/预测能力:')
    for row in safe['components']:
        print(f"    {row['component']:<28} {row['status']:<30} "
              f"split={row.get('metrics_split') or '-'} formal={row.get('formal')}")
    print(f"  capability report: {json_path}, {csv_path}")
    return json_path, csv_path
