import numpy as np
import pandas as pd

from ACAWLR.datasets import apply_split_config, split_data, split_data_stratified
from ACAWLR.spatial_training import spatial_train_validation_test
from ACAWLR.spatial_training import boundary_hard_negatives, training_pos_weight


def _frame(area_count=1):
    return pd.DataFrame([
        {'mining_area': area, 'hole_id': f'H{hole}', 'sample': sample}
        for area in range(area_count) for hole in range(8)
        for sample in range(3)
    ])


def _check_disjoint_and_complete(frame, splits):
    keys = [set(zip(part['mining_area'], part['hole_id'])) for part in splits]
    assert all(not keys[left] & keys[right]
               for left in range(3) for right in range(left + 1, 3))
    assert sorted(pd.concat(splits)['sample'].value_counts().tolist()) == sorted(
        frame['sample'].value_counts().tolist())
    assert sum(len(part) for part in splits) == len(frame)


def test_split_data_handles_zero_test_and_validation_without_reverse_slicing():
    frame = pd.DataFrame({'sample': list(range(8))})
    train, val, test = split_data(frame, test_ratio=0.25, valid_ratio=0.0)
    assert (len(train), len(val), len(test)) == (6, 0, 2)
    train, val, test = split_data(frame, test_ratio=0.0, valid_ratio=0.1)
    assert len(train) > 0 and len(val) > 0 and len(test) == 0


def test_stratified_split_groups_holes_within_each_area():
    frame = _frame(area_count=2)
    splits = split_data_stratified(frame, seed=42)
    _check_disjoint_and_complete(frame, splits)
    repeated = split_data_stratified(frame, seed=42)
    assert all(first.equals(second) for first, second in zip(splits, repeated))


def test_default_yaml_fallback_keeps_holes_together():
    frame = _frame()
    config = {'split': {'method': 'from_yaml', 'seed': 42}, 'manual': {}}
    _check_disjoint_and_complete(frame, apply_split_config(frame, config))


def test_spatial_split_assigns_whole_holes_without_random_voxel_rows():
    frame = _frame()
    frame['x'] = frame['hole_id'].str[1:].astype(float) * 100.0
    frame['y'] = frame['mining_area'].astype(float) * 1000.0
    train, validation, test = spatial_train_validation_test(
        frame, test_ratio=.25, valid_ratio=.25)
    _check_disjoint_and_complete(frame, [train, validation, test])


def test_spatial_fold_weight_and_boundary_negative_use_training_observations():
    frame = _frame()
    frame['x'] = frame['hole_id'].str[1:].astype(float) * 100.0
    frame['y'] = frame['mining_area'].astype(float) * 1000.0
    from ACAWLR.spatial_training import spatial_hole_folds
    folds = list(spatial_hole_folds(frame, n_splits=4))
    assert len(folds) == 4
    for train_idx, test_idx, context in folds:
        train_holes = set(frame.iloc[train_idx]['hole_id'])
        test_holes = set(frame.iloc[test_idx]['hole_id'])
        assert not train_holes & test_holes
        assert context['policy'] == 'recursive_physical_xy_blocks_whole_holes'

    target = np.zeros((1, 1, 4), dtype=float)
    target[0, 0, 1] = 1.0
    observed = np.ones_like(target, dtype=bool)
    reliable_negative = observed.copy()
    ring = boundary_hard_negatives(
        target, observed, spacing=(10., 10., 5.),
        radius_m=(15., 15., 10.), reliable_negative=reliable_negative)
    assert ring[0, 0, 0] and not ring[0, 0, 1]
    weight, audit = training_pos_weight(
        target.reshape(-1), observed.reshape(-1))
    assert weight == 3.0
    assert audit['uses_validation_or_test'] is False
    assert audit['uses_patch_frequencies'] is False


def test_by_mining_area_moves_derived_validation_out_of_training():
    frame = _frame(area_count=2)
    config = {
        'split': {'method': 'by_mining_area', 'valid_ratio': 0.25, 'seed': 42},
        'by_mining_area': {'test_areas': [1]},
    }
    splits = apply_split_config(frame, config)
    _check_disjoint_and_complete(frame, splits)
    assert len(splits[1]) > 0 and set(splits[2]['mining_area']) == {1}
