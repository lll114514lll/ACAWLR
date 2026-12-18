import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from ACAWLR.networks import ASPNN
from ACAWLR.utils import ACAWLR_VoxelTrainer
from ACAWLR.thickness_conservation import (
    evaluate_mineralized_thickness_by_hole,
    integrate_mineralized_thickness_by_hole,
)
from ACAWLR.voxel_prediction import (
    VoxelPatchDataset,
    _aggregate_interval_voxel_overlaps,
    _build_interval_voxel_overlap_table,
    _build_conservation_meta,
)


def _ledger(frame, z_low, z_high, target, *, x=None, y=None, nz=6):
    n = len(frame)
    return _build_interval_voxel_overlap_table(
        frame,
        x_index=np.full(n, 0 if x is None else x, dtype=np.int64),
        y_index=np.full(n, 0 if y is None else y, dtype=np.int64),
        z_low=np.asarray(z_low, dtype=float),
        z_high=np.asarray(z_high, dtype=float),
        grid_origin_z=0.0,
        dz=5.0,
        nz=nz,
        nx=1,
        ny=1,
        target_values=np.asarray(target, dtype=float),
        lithology_values=np.full(n, 'sandstone', dtype=object),
    )


def test_interval_overlap_fraction_for_sub_voxel_segment():
    frame = pd.DataFrame({'hole_id': ['H1']})
    table, diagnostics = _ledger(frame, [1.0], [3.0], [1.0])
    assert table['overlap_m'].to_numpy().tolist() == [2.0]
    assert diagnostics['interval_conservation_max_error_m'] == pytest.approx(0.0)
    aggregate = _aggregate_interval_voxel_overlaps(
        table, frame, [], ['sandstone'], (6, 1, 1), 5.0)
    assert aggregate['mineralized_overlap_m'][0, 0, 0] == pytest.approx(2.0)
    assert aggregate['mineralized_fraction'][0, 0, 0] == pytest.approx(0.4)


def test_thick_interval_is_split_without_repeating_full_thickness():
    frame = pd.DataFrame({'hole_id': ['H1']})
    table, diagnostics = _ledger(frame, [0.0], [12.0], [1.0], nz=4)
    assert table['overlap_m'].to_numpy().tolist() == [5.0, 5.0, 2.0]
    assert table['overlap_m'].sum() == pytest.approx(12.0)
    assert diagnostics['source_clipped_thickness_sum_m'] == pytest.approx(12.0)
    aggregate = _aggregate_interval_voxel_overlaps(
        table, frame, [], ['sandstone'], (4, 1, 1), 5.0)
    assert aggregate['mineralized_overlap_m'].sum() == pytest.approx(12.0)


def test_duplicate_and_same_hole_overlap_are_quarantined():
    frame = pd.DataFrame({'hole_id': ['H1', 'H1', 'H1']})
    table, diagnostics = _ledger(
        frame, [0.0, 0.0, 4.0], [5.0, 5.0, 8.0], [1.0, 1.0, 1.0])
    assert diagnostics['duplicate_intervals'] == 1
    assert diagnostics['overlap_conflict_intervals'] == 2
    assert set(table['qc_status']) == {
        'duplicate_interval', 'interval_overlap_conflict'}
    assert _aggregate_interval_voxel_overlaps(
        table, frame, [], ['sandstone'], (6, 1, 1), 5.0)['observation_mask'].sum() == 0


def test_nan_target_is_unknown_not_reliable_negative():
    frame = pd.DataFrame({'hole_id': ['H1']})
    table, _ = _ledger(frame, [0.0], [5.0], [np.nan])
    assert not bool(table.loc[0, 'target_observed'])
    aggregate = _aggregate_interval_voxel_overlaps(
        table, frame, [], ['sandstone'], (2, 1, 1), 5.0)
    assert aggregate['observation_mask'][0, 0, 0]
    assert not aggregate['classification_observation_mask'][0, 0, 0]
    assert not aggregate['reliable_negative_mask'][0, 0, 0]


def test_conservation_meta_excludes_invalid_overlap_rows():
    frame = pd.DataFrame({
        'hole_id': ['H1', 'H1', 'H2'],
        'x': [0.0, 0.0, 0.0], 'y': [0.0, 0.0, 0.0],
    })
    table, _ = _ledger(
        frame, [0.0, 1.0, 3.0], [2.0, 3.0, 5.0], [1.0, 1.0, 0.0])
    conservation = _build_conservation_meta(
        frame, np.array([0.0]), np.array([0.0]), (1, 1), {},
        lithology_keys=['sandstone'], interval_overlap_table=table)
    assert conservation['hole_totals'] == {'H2': pytest.approx(2.0)}
    assert conservation['hole_lith_thickness']['sandstone'] == {
        'H2': pytest.approx(2.0)}


def test_multiple_holes_same_cell_are_flagged_not_physically_summed():
    frame = pd.DataFrame({'hole_id': ['H1', 'H2']})
    table, _ = _ledger(frame, [0.0, 0.0], [5.0, 5.0], [1.0, 1.0])
    aggregate = _aggregate_interval_voxel_overlaps(
        table, frame, [], ['sandstone'], (2, 1, 1), 5.0)
    assert aggregate['mineralized_overlap_m'][0, 0, 0] == pytest.approx(5.0)
    assert aggregate['source_observation_count'][0, 0, 0] == 2
    assert aggregate['multi_hole_conflict_mask'][0, 0, 0]
    assert not aggregate['thickness_observation_mask'][0, 0, 0]


def test_mixed_valid_and_conflict_cell_is_excluded_from_thickness_regression():
    frame = pd.DataFrame({'hole_id': ['H1', 'H1', 'H1']})
    table, _ = _ledger(
        frame, [0.0, 1.0, 3.0], [2.0, 3.0, 5.0], [1.0, 0.0, 0.0])
    aggregate = _aggregate_interval_voxel_overlaps(
        table, frame, [], ['sandstone'], (2, 1, 1), 5.0)
    assert aggregate['interval_conflict_mask'][0, 0, 0]
    assert aggregate['observation_mask'][0, 0, 0]
    # Real-source conflicts remain classification evidence; only thickness
    # regression quarantines the ambiguous overlap.
    assert aggregate['classification_observation_mask'][0, 0, 0]
    assert not aggregate['thickness_observation_mask'][0, 0, 0]


def test_patch_dataset_extended_thickness_api_is_conditional():
    geo = np.zeros((1, 4, 4, 4), dtype=np.float32)
    target = np.zeros((4, 4, 4), dtype=np.float32)
    target[1, 1, 1] = 1
    fraction = np.full_like(target, 0.4)
    metres = np.full_like(target, 2.0)
    observed = np.ones_like(target, dtype=bool)
    legacy = VoxelPatchDataset(
        geo, target, patch_sizes=[(4, 4, 4)], n_samples=1, enable_noise=False)
    extended = VoxelPatchDataset(
        geo, target, patch_sizes=[(4, 4, 4)], n_samples=1, enable_noise=False,
        thickness_fraction_target=fraction, thickness_m_target=metres,
        thickness_observation_mask=observed)
    assert len(legacy[0]) == 4
    item = extended[0]
    assert len(item) == 7
    assert item[4].shape == item[5].shape == item[6].shape == (4, 4, 4)


def test_thickness_head_returns_bounded_fraction_and_metres():
    model = ASPNN(
        geo_channels=2, base_channels=4, n_levels=1,
        use_attention_fusion=False, use_checkpoint=False)
    geo = torch.randn(1, 2, 8, 8, 8)
    logits, (fraction, metres) = model(
        geo, return_logits=True, return_mineralized_thickness=True,
        thickness_dz=5.0)
    assert logits.shape == fraction.shape == metres.shape == (1, 1, 8, 8, 8)
    assert float(fraction.min()) >= 0.0
    assert float(fraction.max()) <= 1.0
    assert torch.allclose(metres, fraction * 5.0)


def test_thickness_loss_ignores_unobserved_zero_targets():
    predicted = torch.tensor([[[[[0.8, 0.8]]]]], requires_grad=True)
    target = torch.tensor([[[[[0.0, 99.0]]]]])
    observed = torch.tensor([[[[[True, False]]]]])
    loss, count = ACAWLR_VoxelTrainer._masked_thickness_loss(
        predicted, target, observed)
    assert count == 1
    assert loss.item() == pytest.approx(0.75)
    loss.backward()
    assert predicted.grad[0, 0, 0, 0, 0].abs() > 0
    assert predicted.grad[0, 0, 0, 0, 1] == 0


def test_thin_layer_metadata_has_physical_reporting_bins():
    from ACAWLR.thickness_conservation import evaluate_thin_layer_voxels

    meta = {
        'spacing': (10.0, 10.0, 5.0),
        'valid_mask': np.ones((1, 1, 2), dtype=bool),
        'thickness_eval': {
            'interval_observation_mask': np.ones((1, 1, 2), dtype=bool),
            'mineralized_overlap_m': np.array([[[1.0, 3.0]]], dtype=np.float32),
            'mineralized_thickness_reporting_bin': np.array(
                [[[1, 2]]], dtype=np.int8),
        },
    }
    prediction = {
        'predicted_mineralized_occupancy_fraction': np.array(
            [[[0.2, 0.6]]], dtype=np.float32),
        'predicted_mineralized_thickness_m': np.array(
            [[[1.0, 3.0]]], dtype=np.float32),
    }
    report = evaluate_thin_layer_voxels(
        np.array([[[0.9, 0.9]]], dtype=np.float32), prediction, meta,
        threshold=0.5, split_name='test')
    rows = report['bins'].set_index('truth_bin')
    assert report['formal_independent']
    assert rows.loc['lt_2m', 'detection_recall'] == pytest.approx(1.0)
    assert rows.loc['2m_to_lt_dz', 'mae_m'] == pytest.approx(0.0)


def test_per_hole_vertical_integration_uses_fraction_times_dz():
    meta = {
        'spacing': (10.0, 10.0, 5.0),
        'x_coords': np.array([0.0]),
        'y_coords': np.array([0.0]),
        'valid_mask': np.ones((3, 1, 1), dtype=bool),
    }
    holes = pd.DataFrame({
        'mining_area': [1], 'hole_id': ['H1'],
        'x': [0.0], 'y': [0.0],
        'depth_from': [0.0], 'depth_to': [12.0], 'mineralized': [1.0],
    })
    prediction = {'predicted_mineralized_occupancy_fraction': np.array(
        [[[1.0]], [[1.0]], [[0.4]]], dtype=np.float32)}
    rows = integrate_mineralized_thickness_by_hole(
        prediction, meta, holes)
    assert rows.loc[0, 'predicted_mineralized_thickness_m'] == pytest.approx(12.0)
    evaluated = evaluate_mineralized_thickness_by_hole(
        prediction, meta, holes)
    assert evaluated['metrics']['mae_m'] == pytest.approx(0.0, abs=1e-6)


def test_duplicate_interval_does_not_hide_first_valid_classification_observation():
    frame = pd.DataFrame({'hole_id': ['H1', 'H1']})
    table, _ = _ledger(frame, [0.0, 0.0], [5.0, 5.0], [0.0, 0.0])
    aggregate = _aggregate_interval_voxel_overlaps(
        table, frame, [], ['sandstone'], (2, 1, 1), 5.0)
    assert aggregate['observation_mask'][0, 0, 0]
    assert aggregate['classification_observation_mask'][0, 0, 0]
    assert aggregate['reliable_negative_mask'][0, 0, 0]
    assert not aggregate['interval_conflict_mask'][0, 0, 0]


def test_interval_builder_exposes_padded_classification_counts_and_masks():
    frame = pd.DataFrame({
        'hole_id': ['H1', 'H1'],
        'x': [0.0, 0.0], 'y': [0.0, 0.0],
        'depth_from': [0.0, 5.0], 'depth_to': [5.0, 10.0],
        'mineralized': [1.0, 0.0],
        'feature': [2.0, 3.0],
    })
    from ACAWLR.voxel_prediction import build_voxel_from_intervals

    _, target, meta = build_voxel_from_intervals(
        frame, ['feature'], voxel_size=(10.0, 10.0, 5.0), pad_to=4)
    shape = target.shape
    for key in ('valid_mask', 'classification_observation_mask',
                'reliable_negative_mask', 'target_unknown_mask'):
        assert meta[key].shape == shape
    counts = meta['classification_mask_counts']
    assert counts['observed_positive'] == int(
        (meta['classification_observation_mask'] &
         (meta['target_raw'] > 0)).sum())
    assert counts['observed_positive'] > 0
    assert counts['reliable_negative'] == int(meta['reliable_negative_mask'].sum())
    assert counts['reliable_negative'] > 0
    assert counts['unknown_in_support'] == int(
        (meta['target_unknown_mask']).sum())


def test_long_interval_support_covers_observations_not_only_midpoint():
    from ACAWLR.voxel_prediction import build_voxel_from_intervals

    frame = pd.DataFrame({
        'hole_id': ['H1', 'H1'], 'x': [0., 0.], 'y': [0., 0.],
        'depth_from': [0., 120.], 'depth_to': [120., 240.],
        'mineralized': [1., 0.], 'feature': [2., 3.],
    })
    _, _, meta = build_voxel_from_intervals(
        frame, ['feature'], voxel_size=(10., 10., 5.), pad_to=4)
    observed = meta['classification_observation_mask']
    assert observed.any()
    assert not (observed & ~meta['valid_mask']).any()
    assert not (meta['valid_mask'] & meta['padding_mask']).any()
    np.testing.assert_array_equal(meta['classification_eval_mask'], observed)


def test_interval_thickness_eval_padding_preserves_unknown_sentinel():
    frame = pd.DataFrame({
        'hole_id': ['H1'],
        'x': [0.0], 'y': [0.0],
        'depth_from': [0.0], 'depth_to': [5.0],
        'mineralized': [1.0], 'feature': [2.0],
    })
    from ACAWLR.voxel_prediction import build_voxel_from_intervals

    _, target, meta = build_voxel_from_intervals(
        frame, ['feature'], voxel_size=(10.0, 10.0, 5.0), pad_to=4)
    thickness_eval = meta['thickness_eval']
    for key in (
            'mineralized_thickness_grid', 'mineralized_overlap_m',
            'mineralized_occupancy_fraction', 'mineralized_log1p_grid',
            'interval_observation_mask', 'thin_layer_observed_mask',
            'thickness_binned'):
        assert thickness_eval[key].shape == target.shape
    observed = thickness_eval['interval_observation_mask']
    valid = np.asarray(meta['valid_mask'], dtype=bool)
    assert np.all(thickness_eval['thickness_binned'][~valid] == -1)
    assert np.all(
        thickness_eval['mineralized_thickness_reporting_bin'][~observed] == -1)
    assert np.all(thickness_eval['mineralized_overlap_m'][~observed] == 0)


def test_dilated_training_positive_remains_unknown_outside_observation():
    frame = pd.DataFrame({
        'hole_id': ['H1'],
        'x': [0.0], 'y': [0.0],
        'depth_from': [0.0], 'depth_to': [5.0],
        'mineralized': [1.0], 'feature': [2.0],
    })
    from ACAWLR.voxel_prediction import build_voxel_from_intervals

    _, target, meta = build_voxel_from_intervals(
        frame, ['feature'], voxel_size=(10.0, 10.0, 5.0), pad_to=4,
        target_dilation_radius_m=5.0)
    observed = np.asarray(meta['classification_observation_mask'], dtype=bool)
    valid = np.asarray(meta['valid_mask'], dtype=bool)
    unknown_positive = (target > 0) & valid & ~observed
    assert unknown_positive.any()
    assert np.all(meta['target_unknown_mask'][unknown_positive])


def test_interval_builder_records_100m_25m_support_and_separates_unknowns():
    frame = pd.DataFrame({
        'hole_id': ['H1'],
        'x': [0.0], 'y': [0.0], 'depth_from': [0.0], 'depth_to': [5.0],
        'mineralized': [1.0], 'feature': [2.0],
    })
    from ACAWLR.voxel_prediction import build_voxel_from_intervals

    _, target, meta = build_voxel_from_intervals(
        frame, ['feature'], voxel_size=(25.0, 25.0, 5.0), pad_to=2)
    assert tuple(meta['inference_support_buffer_m']) == (100.0, 100.0, 25.0)
    assert np.array_equal(meta['inference_support_mask'], meta['valid_mask'])
    formal = np.asarray(meta['classification_eval_mask'], dtype=bool)
    unknown = np.asarray(meta['target_unknown_mask'], dtype=bool)
    assert not np.any(formal & unknown)
    assert np.all(unknown <= np.asarray(meta['inference_support_mask'], dtype=bool))
