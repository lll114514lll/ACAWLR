import pandas as pd
import pytest

from ACAWLR.data_utils import merge_consecutive_mineralized
from ACAWLR.datasets import (
    make_hole_key_series,
    normalize_split_info,
    split_frames_by_hole_key,
)
from ACAWLR.drillhole_gnnwr import aggregate_drillhole_features
from ACAWLR.export_to_excel import _compute_per_hole_stats
from ACAWLR.run_example import split_dataset_by_hole


def _duplicate_holes():
    rows = []
    for area in (1, 2):
        for i, hole in enumerate(('H1', 'H2', 'H3', 'H4')):
            rows.append({
                'mining_area': area,
                'hole_id': hole,
                'x': area * 1000.0 + i,
                'y': area * 100.0,
                'z': -5.0,
                'depth_from': 0.0,
                'depth_to': 10.0,
                'seg_thickness': 10.0,
                'grain_size': '细砂岩',
                'target': float(i == 0),
                'mineralized': 10.0 if i == 0 else 0.0,
                'redox_index': -1.0,
            })
    return pd.DataFrame(rows)


def test_composite_keys_distinguish_same_hole_id_across_areas():
    df = _duplicate_holes()
    keys = make_hole_key_series(df)
    assert len(set(keys)) == 8
    assert (1, 'H1') in set(keys)
    assert (2, 'H1') in set(keys)


def test_schema_v2_allows_same_bare_id_in_different_splits():
    df = _duplicate_holes()
    split = {
        'schema_version': 2,
        'train_holes': {(1, 'H1')},
        'val_holes': {(1, 'H2')},
        'test_holes': {(2, 'H1')},
    }
    train, val, test, normalized = split_frames_by_hole_key(df, split)
    assert set(make_hole_key_series(train)) == {(1, 'H1')}
    assert set(make_hole_key_series(val)) == {(1, 'H2')}
    assert set(make_hole_key_series(test)) == {(2, 'H1')}
    assert normalized['schema_version'] == 2


def test_ambiguous_legacy_split_is_rejected():
    df = _duplicate_holes()
    with pytest.raises(ValueError, match='无法无歧义升级'):
        normalize_split_info(df, {
            'train_holes': {'H1'},
            'val_holes': set(),
            'test_holes': set(),
        })


def test_split_dataset_by_hole_is_disjoint_complete_and_reproducible():
    df = _duplicate_holes()
    first = split_dataset_by_hole(df, seed=42)
    second = split_dataset_by_hole(df, seed=42)
    assert first['schema_version'] == 2
    assert first['train_holes'] == second['train_holes']
    assert first['val_holes'] == second['val_holes']
    assert first['test_holes'] == second['test_holes']
    assert not (first['train_holes'] & first['val_holes'])
    assert not (first['train_holes'] & first['test_holes'])
    assert not (first['val_holes'] & first['test_holes'])
    assert len(first['train_df']) + len(first['val_df']) + len(first['test_df']) == len(df)


def test_area_two_split_does_not_depend_on_area_one_hole_count():
    df = _duplicate_holes()
    baseline = split_dataset_by_hole(df, seed=42)
    extra = df[df['mining_area'] == 1].iloc[[0]].copy()
    extra['hole_id'] = 'H5'
    extended = split_dataset_by_hole(pd.concat([df, extra], ignore_index=True), seed=42)
    for name in ('train_holes', 'val_holes', 'test_holes'):
        assert {key for key in baseline[name] if key[0] == 2} == {
            key for key in extended[name] if key[0] == 2}


def test_drillhole_aggregation_keeps_cross_area_holes_separate():
    df = _duplicate_holes()
    dh_df, _, _, feature_names = aggregate_drillhole_features(
        df, feature_columns=['redox_index'], spatial_columns=['x', 'y', 'z'])
    h1 = dh_df[dh_df['hole_id'] == 'H1']
    assert len(h1) == 2
    assert set(h1['mining_area']) == {1, 2}
    assert 'mining_area' not in feature_names
    assert h1['x'].nunique() == 2


def test_merge_consecutive_mineralized_never_crosses_area_boundary():
    df = pd.DataFrame([
        {'mining_area': 1, 'hole_id': 'H', 'depth_from': 0.0,
         'depth_to': 10.0, 'mineralized': 10.0},
        {'mining_area': 2, 'hole_id': 'H', 'depth_from': 10.0,
         'depth_to': 20.0, 'mineralized': 10.0},
    ])
    merged = merge_consecutive_mineralized(df, verbose=False)
    assert len(merged) == 2


def test_excel_hole_stats_keep_cross_area_holes_separate():
    df = _duplicate_holes()
    stats = _compute_per_hole_stats(df)
    h1 = stats[stats['hole_id'] == 'H1']
    assert len(h1) == 2
    assert set(h1['mining_area']) == {1, 2}
    assert h1['total_thickness_m'].tolist() == [10.0, 10.0]
