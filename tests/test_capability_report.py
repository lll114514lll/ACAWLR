from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ACAWLR.capability import (
    CAPABILITY_COMPONENTS,
    build_capability_report, run_compile_smoke, write_capability_report)


def test_compile_smoke_verifies_formal_redox_training_loop():
    result = run_compile_smoke()
    assert result['passed']
    assert result['gradient_verified']
    assert result['parameter_changed']
    assert result['checkpoint_roundtrip']


def test_capability_report_keeps_all_components_and_writes_files(tmp_path):
    report = build_capability_report(compile_smoke={'passed': True})
    names = {row['component'] for row in report['components']}
    assert 'voxel_redox_class' in names
    assert 'voxel_redox_legacy' in names
    assert 'conservation' in names
    paths = write_capability_report(report, save_dir=str(tmp_path))
    assert all(path.endswith(('.json', '.csv')) for path in paths)
    assert all(Path(path).exists() for path in paths)


def _component(report, name):
    return next(row for row in report['components'] if row['component'] == name)


def _trained_voxel_result(**overrides):
    result = {
        'trained': True,
        'metrics_split': 'test',
        'trainer': SimpleNamespace(_cons_T_grid=np.ones((1, 1, 1))),
        'prospect_volume_raw': np.zeros((1, 1, 1)),
        'voxel_semantics': {},
        'redox_result': {
            'supported': True,
            'trained': True,
            'loss_wired': True,
            'gradient_verified': True,
            'metrics_split': 'test',
            'predictions_by_split': {'test': {}},
        },
        'grade_result': {
            'supported': True,
            'trained': True,
            'loss_wired': True,
            'gradient_verified': True,
            'predictions': np.zeros((1, 1, 1)),
        },
    }
    result.update(overrides)
    return result


def test_capability_defaults_have_stable_schema_and_order():
    report = build_capability_report()
    assert report['schema_version'] == 1
    assert report['compile_smoke'] is None
    assert [row['component'] for row in report['components']] == [
        name for name, _, _ in CAPABILITY_COMPONENTS]
    expected = {
        'component', 'target', 'task_type', 'status', 'present',
        'loss_wired', 'gradient_verified', 'trained', 'data_supported',
        'formal_predictable', 'artifact_present', 'metrics_split',
        'formal', 'reason',
    }
    for row in report['components']:
        assert set(row) == expected
        assert row['status'] == 'UNSUPPORTED_NO_DATA'
        assert not any(row[key] for key in (
            'present', 'loss_wired', 'gradient_verified', 'trained',
            'data_supported', 'formal_predictable', 'artifact_present',
            'formal'))
        assert row['metrics_split'] is None
        assert row['reason'] is None


def test_capability_statuses_separate_formal_learned_and_derived_evidence():
    pipeline = SimpleNamespace(
        area_results={'area1': _trained_voxel_result()},
        total_result=None)
    report = build_capability_report(
        voxel_pipeline=pipeline,
        all_area_results={
            'area1': {'trained': True, 'loss_wired': True,
                      'evaluation_split': 'test'},
        },
        refined_maps={'area1': {}},
        drillhole_results={
            'area1': {'trained': True, 'loss_wired': True,
                      'evaluation_split': 'validation'},
        })

    mineral = _component(report, 'voxel_mineralization')
    assert mineral['status'] == 'FORMAL_TRAINED'
    assert mineral['formal'] and mineral['formal_predictable']
    lith = _component(report, 'voxel_lithology')
    assert lith['status'] == 'DERIVED_NONLEARNED'
    assert lith['trained'] is False
    assert lith['formal_predictable'] is False
    legacy = _component(report, 'voxel_redox_legacy')
    assert legacy['status'] == 'PREDICT_ONLY_UNTRAINED'
    assert legacy['loss_wired'] is False
    redox = _component(report, 'voxel_redox_class')
    assert redox['status'] == 'FORMAL_TRAINED'
    assert redox['formal'] and redox['gradient_verified']
    grade = _component(report, 'voxel_grade')
    assert grade['status'] == 'TRAINED_TRAIN_ONLY'
    assert grade['trained'] and not grade['formal']
    conservation = _component(report, 'conservation')
    assert conservation['status'] == 'DERIVED_NONLEARNED'
    assert conservation['formal_predictable'] is False
    segment = _component(report, 'segment_geological_gnnwr')
    assert segment['status'] == 'FORMAL_TRAINED'
    assert segment['formal']
    baseline = _component(report, 'tabular_baseline')
    assert baseline['status'] == 'UNSUPPORTED_NO_DATA'
    assert baseline['present'] is False
    drillhole = _component(report, 'drillhole_gnnwr')
    assert drillhole['status'] == 'TRAINED_TRAIN_ONLY'
    assert drillhole['formal'] is False
    refiner = _component(report, 'spatial_field_refiner')
    assert refiner['status'] == 'DERIVED_NONLEARNED'
    assert refiner['formal_predictable'] is False


def test_capability_rejects_unsupported_or_failed_training_evidence():
    pipeline = SimpleNamespace(
        area_results={
            'failed': {'trained': True, 'failed': True},
            'skipped': {'trained': True, 'skipped': True},
            'active': _trained_voxel_result(
                metrics_split='validation',
                redox_result={'supported': True, 'trained': False,
                              'reason': 'single_class'},
                grade_result={'supported': False}),
        },
        total_result=None)
    report = build_capability_report(voxel_pipeline=pipeline)
    mineral = _component(report, 'voxel_mineralization')
    assert mineral['status'] == 'TRAINED_TRAIN_ONLY'
    assert mineral['formal'] is False
    redox = _component(report, 'voxel_redox_class')
    assert redox['status'] == 'FORMAL_TRAINABLE_NOT_TRAINED'
    assert redox['present'] and not redox['loss_wired']
    assert redox['reason'] == 'single_class'
    grade = _component(report, 'voxel_grade')
    assert grade['status'] == 'UNSUPPORTED_NO_DATA'
    assert grade['loss_wired'] is False
    assert _component(report, 'conservation')['status'] == 'DERIVED_NONLEARNED'
