import numpy as np
import pandas as pd

import torch

from ACAWLR.data_utils import _compress_lithology, encode_redox_color
from ACAWLR.drillhole_gnnwr import (
    DrillholeGNNWR,
    _is_label_derived_feature,
    aggregate_drillhole_features,
)
from ACAWLR.thickness_conservation import (
    LITH_GRAIN_MAP,
    _grain_matches,
    classify_lithology_grain,
)
from ACAWLR.voxel_prediction import build_voxel_from_intervals


def test_lithology_classification_is_mutually_exclusive():
    expected = {
        '粉砂岩': 'siltstone',
        '灰色粉砂岩': 'siltstone',
        '粉砂岩类': 'siltstone',
        '细砂岩': 'sandstone',
        '灰色细砂岩': 'sandstone',
        '砂岩类': 'sandstone',
        '泥岩': 'mudstone',
        '泥岩类': 'mudstone',
        '碳质泥岩': 'mudstone',
        '炭质泥岩': 'mudstone',
        '灰黑色碳质泥岩': 'mudstone',
        '炭': None,
        '未知': None,
        None: None,
    }

    for value, lith_class in expected.items():
        assert classify_lithology_grain(value) == lith_class
        matches = [
            key for key, grain_set in LITH_GRAIN_MAP.items()
            if _grain_matches(value, grain_set)
        ]
        assert matches == ([] if lith_class is None else [lith_class])


def test_drillhole_classification_excludes_all_label_derived_features():
    forbidden = {
        'has_ore', 'target', 'target_max', 'target_sum',
        'total_mineralized', 'max_mineralized', 'mineralized_ratio',
        'mineralized_count', 'mineralized_mean', 'mineralized_max',
        'ore_thickness', 'ore_ratio', 'ore_interval_count',
        'known_ore_probability', 'aspnn_prospect',
    }
    assert all(_is_label_derived_feature(name) for name in forbidden)
    assert not _is_label_derived_feature('thick_sandstone')
    assert not _is_label_derived_feature('redox_mean')

    rows = []
    for hole_id, mineralized in [('H0', 0.0), ('H1', 2.0)]:
        rows.append({
            'hole_id': hole_id, 'x': 1.0, 'y': 2.0, 'z': 3.0,
            'grain_size': '细砂岩', 'seg_thickness': 2.0,
            'mineralized': mineralized,
            'target': float(mineralized > 0),
            'target_max': float(mineralized > 0),
            'target_sum': float(mineralized > 0),
            'mineralized_count': float(mineralized > 0),
            'mineralized_mean': mineralized,
            'mineralized_max': mineralized,
            'ore_thickness': mineralized,
            'ore_ratio': mineralized / 2.0,
            'ore_interval_count': float(mineralized > 0),
            'known_ore_probability': float(mineralized > 0),
            'aspnn_prospect': float(mineralized > 0),
            'redox_index': -1.0,
        })
    df = pd.DataFrame(rows)

    aggregated, target, ore_thickness, feature_names = aggregate_drillhole_features(
        df,
        feature_columns=[
            'target', 'target_max', 'target_sum', 'mineralized_count',
            'mineralized_mean', 'mineralized_max', 'ore_thickness',
            'ore_ratio', 'ore_interval_count', 'known_ore_probability',
            'redox_index',
        ],
        spatial_columns=['x', 'y', 'z'],
        aspnn_cols=['aspnn_prospect'],
    )

    assert target.tolist() == [0, 1]
    assert ore_thickness.tolist() == [0.0, 2.0]
    assert {'total_mineralized', 'max_mineralized', 'mineralized_ratio'}.issubset(
        aggregated.columns)
    assert not forbidden.intersection(feature_names)
    assert not any(_is_label_derived_feature(name) for name in feature_names)
    assert 'redox_mean' in feature_names
    assert 'thick_sandstone' in feature_names


    for n_features in (1, 8, 16, 31, 32, 64):
        model = DrillholeGNNWR(n_features=n_features, spatial_dim=3)
        x = torch.randn(4, n_features)
        spatial = torch.randn(4, 3)
        logits = model(x, spatial, return_logits=True)
        assert logits.shape == (4, 1)
        assert torch.isfinite(logits).all()
        assert model.feature_encoder(x).shape == (4, n_features)


def test_carbonaceous_mudstone_compresses_to_mudstone_but_keeps_redox_signal():
    assert _compress_lithology('碳质泥岩') == '泥岩类'
    assert _compress_lithology('炭质泥岩') == '泥岩类'
    assert _compress_lithology('炭') == '炭'

    encoded = encode_redox_color(pd.DataFrame({
        'color': ['灰色', '灰色', '黑色'],
        'rock_type': ['碳质泥岩', '炭质泥岩', '炭'],
        'grain_size': ['碳质泥岩', '炭质泥岩', '炭'],
    }))
    assert encoded['redox_reduced'].tolist() == [1.0, 1.0, 1.0]
    assert encoded['redox_oxidized'].tolist() == [0.0, 0.0, 0.0]


def test_drillhole_aggregation_does_not_count_siltstone_as_sandstone():
    df = pd.DataFrame([
        {'hole_id': 'H1', 'x': 0.0, 'y': 0.0, 'z': 0.0,
         'grain_size': '粉砂岩', 'seg_thickness': 2.0,
         'mineralized': 0.0, 'target': 0.0},
        {'hole_id': 'H1', 'x': 0.0, 'y': 0.0, 'z': -2.0,
         'grain_size': '细砂岩', 'seg_thickness': 3.0,
         'mineralized': 0.0, 'target': 0.0},
        {'hole_id': 'H1', 'x': 0.0, 'y': 0.0, 'z': -5.0,
         'grain_size': '泥岩', 'seg_thickness': 4.0,
         'mineralized': 0.0, 'target': 0.0},
        {'hole_id': 'H1', 'x': 0.0, 'y': 0.0, 'z': -9.0,
         'grain_size': '碳质泥岩', 'seg_thickness': 5.0,
         'mineralized': 0.0, 'target': 0.0},
        {'hole_id': 'H1', 'x': 0.0, 'y': 0.0, 'z': -14.0,
         'grain_size': '炭', 'seg_thickness': 1.0,
         'mineralized': 0.0, 'target': 0.0},
    ])

    aggregated, _, _, _ = aggregate_drillhole_features(
        df, feature_columns=[], spatial_columns=['x', 'y', 'z'])
    row = aggregated.iloc[0]

    assert row['thick_siltstone'] == 2.0
    assert row['thick_sandstone'] == 3.0
    assert row['thick_mudstone'] == 9.0
    assert (
        row['thick_siltstone'] + row['thick_sandstone'] + row['thick_mudstone']
        == row['total_thickness'] - 1.0
    )


def test_interval_voxel_puts_siltstone_only_in_siltstone_channel():
    df = pd.DataFrame([
        {'hole_id': 'H1', 'x': 0.0, 'y': 0.0,
         'depth_from': 0.0, 'depth_to': 10.0,
         'elevation': 100.0, 'z_center_absolute': 95.0,
         'z_top_absolute': 100.0, 'z_bottom_absolute': 90.0,
         'reference_elevation': 100.0,
         'grain_size': '粉砂岩', 'target': 0.0},
    ])

    geo, _, meta = build_voxel_from_intervals(
        df,
        feature_columns=[],
        target_column='target',
        voxel_size=(10.0, 10.0, 5.0),
        xy_bandwidth=10.0,
        z_bandwidth=5.0,
        pad_to=1,
        x_range=(-5.0, 5.0),
        y_range=(-5.0, 5.0),
    )

    idx = meta['name_to_idx']
    assert np.max(geo[idx['thick_siltstone']]) > 0.0
    assert np.max(geo[idx['thick_sandstone']]) == 0.0
    assert np.max(geo[idx['thick_mudstone']]) == 0.0
    evidence = meta['lith_evidence_mask']
    assert evidence.dtype == bool
    assert evidence.sum() > 0
    assert evidence.sum() < np.count_nonzero(geo[idx['thick_siltstone']] > 0)


def test_interval_voxel_assigns_carbonaceous_mudstone_to_mudstone_target():
    df = pd.DataFrame([
        {'hole_id': 'H1', 'x': 0.0, 'y': 0.0,
         'depth_from': 0.0, 'depth_to': 10.0,
         'elevation': 100.0, 'z_center_absolute': 95.0,
         'z_top_absolute': 100.0, 'z_bottom_absolute': 90.0,
         'reference_elevation': 100.0,
         'grain_size': '碳质泥岩', 'target': 0.0},
    ])

    geo, _, meta = build_voxel_from_intervals(
        df,
        feature_columns=[],
        target_column='target',
        voxel_size=(10.0, 10.0, 5.0),
        xy_bandwidth=10.0,
        z_bandwidth=5.0,
        pad_to=1,
        x_range=(-5.0, 5.0),
        y_range=(-5.0, 5.0),
    )

    idx = meta['name_to_idx']
    assert np.max(geo[idx['thick_mudstone']]) > 0.0
    assert np.max(geo[idx['thick_siltstone']]) == 0.0
    assert np.max(geo[idx['thick_sandstone']]) == 0.0

    conservation = meta['conservation_meta']
    assert conservation['hole_lith_thickness']['mudstone']['H1'] == 10.0
    assert conservation['hole_lith_thickness']['siltstone'].get('H1', 0.0) == 0.0
    assert conservation['hole_lith_thickness']['sandstone'].get('H1', 0.0) == 0.0
    assert np.allclose(conservation['p_target_grids']['mudstone'], 1.0)
