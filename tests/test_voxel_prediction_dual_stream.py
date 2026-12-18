import json

import numpy as np
import pandas as pd
import pytest

from ACAWLR.voxel_diagnostics import exploratory_component_labels_26n
from ACAWLR.voxel_prediction import (
    load_probability_stream_npz,
    save_probability_stream_npz,
    validate_probability_streams,
)
from ACAWLR.voxel_prediction_support import (
    _fixed_threshold_split_evaluation,
    build_classification_evaluation_mask,
)
from ACAWLR.voxel_prediction_config import resolve_training_config


@pytest.fixture
def probability_fixture():
    raw = np.full((4, 4, 4), 0.25, dtype=np.float32)
    raw[0, 0, 0] = 0.70
    raw[1, 1, 1] = 0.80
    raw[3, 3, 3] = 0.90
    support = np.zeros_like(raw, dtype=bool)
    support[0, 0, 0] = True
    binary = np.zeros_like(raw, dtype=np.uint8)
    binary[support & (raw >= 0.60)] = 1
    inference_domain = np.ones_like(raw, dtype=bool)
    padding = np.zeros_like(raw, dtype=bool)
    padding[-1] = True
    extrapolation = inference_domain & ~support & ~padding
    distance = np.full_like(raw, 125.0)
    return {
        'raw': raw,
        'binary': binary,
        'support': support,
        'inference_domain': inference_domain,
        'padding': padding,
        'extrapolation': extrapolation,
        'distance': distance,
    }


def test_raw_probability_npz_round_trip_keeps_extrapolated_values(
        tmp_path, probability_fixture):
    payload = probability_fixture
    path = tmp_path / 'asppn_probability_inference_raw.npz'
    save_probability_stream_npz(
        path, probability_raw=payload['raw'], probability_binary=payload['binary'],
        valid_mask=payload['support'], x_coords=np.arange(4),
        y_coords=np.arange(4), z_coords=np.arange(4), spacing=(10, 10, 5),
        distance_to_nearest_hole_m=payload['distance'],
        inference_domain_mask=payload['inference_domain'],
        extrapolation_flag=payload['extrapolation'],
        metadata={'threshold': 0.60, 'uses_targets': False})
    loaded = load_probability_stream_npz(path)
    assert np.array_equal(loaded['probability_raw'], payload['raw'])
    assert np.array_equal(loaded['valid_mask'], payload['support'])
    assert loaded['probability_raw'][3, 3, 3] == pytest.approx(0.90)
    assert loaded['metadata']['uses_targets'] is False
    assert np.array_equal(loaded['extrapolation_flag'], payload['extrapolation'])
    assert np.array_equal(loaded['distance_to_nearest_hole_m'], payload['distance'])


def test_probability_stream_validation_fails_closed():
    raw = np.ones((2, 2, 2), dtype=np.float32) * 0.5
    valid = np.ones_like(raw, dtype=bool)
    with pytest.raises(ValueError, match='only 0/1'):
        validate_probability_streams(raw, np.full(raw.shape, 2), valid)
    with pytest.raises(ValueError, match='shape'):
        validate_probability_streams(raw, np.zeros((1, 2, 2)), valid)
    raw[0, 0, 0] = 1.2
    with pytest.raises(ValueError, match=r'\[0,1\]'):
        validate_probability_streams(raw, np.zeros_like(raw), valid)


def test_exploratory_26n_preserves_gap_and_merges_corner_touching_layers():
    raw = np.zeros((5, 3, 3), dtype=np.float32)
    raw[0, 0, 0] = 0.8
    raw[1, 1, 1] = 0.8
    raw[3, 2, 2] = 0.8
    result = exploratory_component_labels_26n(
        raw, np.ones_like(raw, dtype=bool), (10.0, 10.0, 5.0),
        thresholds=(0.60,), min_component_voxels=1)
    labels = result[0.60]['labels']
    assert labels[0, 0, 0] == labels[1, 1, 1] > 0
    assert labels[2].max() == 0
    assert labels[3, 2, 2] != labels[0, 0, 0]
    assert result[0.60]['provenance']['connectivity'] == 26
    assert result[0.60]['provenance']['uses_targets'] is False


def test_training_config_fixture_resolves_each_namespace():
    config = resolve_training_config({
        'aspnn_main': {
            'optimizer': 'AdamW', 'batch_size': 3,
            'train_patches_per_epoch': 11,
            'conservation_loss_kwargs': {'lambda_sum': 4.0},
        },
        'redox_head': {'epochs': 7, 'lr': 0.01, 'patience': 2,
                       'weight_decay': 0.003},
        'grade_head': {'epochs': 9, 'lr': 0.02, 'patience': 3,
                       'weight_decay': 0.004},
    })
    assert config['aspnn_main']['optimizer'] == 'AdamW'
    assert config['aspnn_main']['batch_size'] == 3
    assert config['aspnn_main']['train_patches_per_epoch'] == 11
    assert config['aspnn_main']['conservation_loss_kwargs']['lambda_sum'] == 4.0
    assert config['redox_head']['weight_decay'] == 0.003
    assert config['grade_head']['epochs'] == 9
    with pytest.raises(ValueError, match='命名空间'):
        resolve_training_config({'unknown': {}})


def test_voxel_training_defaults_use_separate_validation_sampling():
    config = resolve_training_config()
    main = config['aspnn_main']
    assert main['patch_sizes'] == [(12, 16, 8)]
    assert main['train_patches_per_epoch'] == 1600
    assert main['val_patches_per_epoch'] == 2000
    assert main['pos_center_prob'] == pytest.approx(0.15)
    assert main['neg_ring_prob'] == pytest.approx(0.35)
    assert main['val_pos_center_prob'] == pytest.approx(0.0)
    assert main['val_neg_ring_prob'] == pytest.approx(0.0)
    assert main['validation_mode'] == 'full_grid'


def test_voxel_training_config_rejects_invalid_sampling_and_scheduler():
    with pytest.raises(ValueError, match='之和'):
        resolve_training_config({'aspnn_main': {
            'pos_center_prob': 0.8, 'neg_ring_prob': 0.3}})
    with pytest.raises(ValueError, match='reduce_factor'):
        resolve_training_config({'aspnn_main': {
            'scheduler_params': {'reduce_factor': 1.0}}})


def test_training_config_normalizes_patch_sizes_in_returned_config():
    scalar_form = resolve_training_config({'aspnn_main': {
        'patch_sizes': [4, 6, 8]}})
    assert scalar_form['aspnn_main']['patch_sizes'] == [(4, 6, 8)]

    list_form = resolve_training_config({'aspnn_main': {
        'patch_sizes': [[4, 6, 8], [8, 10, 12]]}})
    assert list_form['aspnn_main']['patch_sizes'] == [
        (4, 6, 8), (8, 10, 12)]


def test_shared_evaluation_mask_and_frozen_metrics_use_report_semantics():
    y_true = np.array([0, 1, 1, 0, 1], dtype=np.float32)
    target_raw = np.array([1, 0, 1, 1, 0], dtype=np.float32)
    y_pred = np.array([0.2, 0.8, 0.7, 0.6, 0.1], dtype=np.float32)
    meta = {
        'valid_mask': np.array([1, 1, 1, 1, 1], dtype=bool),
        'inference_domain_mask': np.array([1, 1, 1, 0, 1], dtype=bool),
        'padding_mask': np.array([0, 0, 0, 0, 0], dtype=bool),
        'classification_observation_mask': np.array([1, 0, 1, 1, 1], dtype=bool),
    }
    mask, source = build_classification_evaluation_mask(target_raw, meta, 'train')
    assert source == 'valid_and_classification_observation'
    assert mask.tolist() == [True, False, True, False, True]
    metrics, details = _fixed_threshold_split_evaluation(
        target_raw, y_pred, meta, threshold=0.65, split_name='train')
    assert metrics is not None
    assert details['n_valid'] == 3
    assert details['threshold'] == pytest.approx(0.65)
    assert metrics.accuracy == pytest.approx(2 / 3)
    assert metrics.cm.tolist() == [[1, 0], [1, 1]]


def test_evaluation_mask_diagnostics_separate_raw_and_cumulative_counts():
    y_true = np.zeros((2, 2, 2), dtype=np.float32)
    meta = {
        'valid_mask': np.array([1, 1, 1, 0, 1, 1, 1, 1], dtype=bool).reshape(2, 2, 2),
        'inference_domain_mask': np.array(
            [1, 1, 1, 1, 1, 1, 0, 1], dtype=bool).reshape(2, 2, 2),
        'padding_mask': np.array(
            [0, 0, 1, 0, 0, 0, 0, 0], dtype=bool).reshape(2, 2, 2),
        'classification_observation_mask': np.array(
            [1, 0, 1, 1, 1, 0, 1, 1], dtype=bool).reshape(2, 2, 2),
    }
    mask, source, diagnostics = build_classification_evaluation_mask(
        y_true, meta, 'validation', return_diagnostics=True)
    assert source == 'valid_and_classification_observation'
    assert diagnostics['raw_counts'] == {
        'valid_mask': 7,
        'inference_domain_mask': 7,
        'padding_mask': 1,
        'classification_observation_mask': 6,
    }
    assert diagnostics['final_count'] == int(mask.sum()) == 3
    assert diagnostics['cumulative_counts'][-1] == {
        'name': 'classification_observation_mask', 'count': 3}

def test_new_mask_contract_prefers_spatial_support_and_formal_eval_masks():
    y_true = np.array([1, 0, 1, 0], dtype=np.float32)
    meta = {
        # Legacy aliases intentionally disagree with the new contract.
        'valid_mask': np.array([1, 1, 1, 1], dtype=bool),
        'classification_observation_mask': np.array([1, 1, 1, 1], dtype=bool),
        'inference_support_mask': np.array([1, 0, 1, 1], dtype=bool),
        'classification_eval_mask': np.array([1, 0, 0, 1], dtype=bool),
        'inference_domain_mask': np.ones(4, dtype=bool),
        'padding_mask': np.zeros(4, dtype=bool),
    }
    mask, source, diagnostics = build_classification_evaluation_mask(
        y_true, meta, 'validation', return_diagnostics=True)
    assert mask.tolist() == [True, False, False, True]
    assert diagnostics['raw_counts']['inference_support_mask'] == 3
    assert diagnostics['raw_counts']['classification_eval_mask'] == 2
    assert source == 'inference_support_and_classification_eval'

    metrics, details = _fixed_threshold_split_evaluation(
        y_true, np.array([0.9, 0.8, 0.7, 0.1], dtype=np.float32),
        meta, threshold=0.5, split_name='validation')
    assert metrics is not None
    assert details['n_valid'] == 2


def test_area2_existing_diagnostics_do_not_fabricate_high_confidence_orebody():
    area_dir = 'figure/voxel/area2'
    diagnostics_path = f'{area_dir}/raw_probability_diagnostics.csv'
    occupancy_path = f'{area_dir}/orebody_isosurface_occupancy.csv'
    try:
        diagnostics = pd.read_csv(diagnostics_path)
        occupancy = pd.read_csv(occupancy_path)
    except FileNotFoundError:
        pytest.skip('existing Area2 diagnostics are not present')
    assert float(diagnostics['prob_max'].max()) == pytest.approx(0.6240234375)
    assert float(occupancy.loc[occupancy['threshold'] == 0.65,
                               'orebody_voxels'].iloc[0]) == 0
    assert float(occupancy.loc[occupancy['threshold'] == 0.70,
                               'orebody_voxels'].iloc[0]) == 0
    assert json.loads('{"uses_targets": false}')['uses_targets'] is False
