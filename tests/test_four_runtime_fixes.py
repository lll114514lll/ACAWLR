import warnings

import numpy as np
import pandas as pd
import pytest

from ACAWLR.drillhole_gnnwr import aggregate_drillhole_features
from ACAWLR.voxel_prediction import _targets_at_voxel_indices


def _segments():
    rows = []
    for hole, x in [('H1', 0.0), ('H2', 100.0)]:
        for depth in (0.0, 10.0):
            rows.append({
                'mining_area': 2, 'hole_id': hole, 'x': x, 'y': 0.0, 'z': 0.0,
                'depth_from': depth, 'depth_to': depth + 10.0,
                'seg_thickness': 10.0, 'grain_size': '砂岩', 'target': int(hole == 'H1'),
                'aspnn_wpca_0': str(depth + 1.0),
                'aspnn_nearest_distance': depth + 5.0,
                'aspnn_support_count': 3,
                'aspnn_prior_available': True,
                'aspnn_prospect': 0.9,
                'aspnn_prior_fit_group_hash': 'abc123',
                'aspnn_prior_model_fingerprint': 'model-x',
                'aspnn_prior_fallback_reason': 'none',
            })
    return pd.DataFrame(rows)


def test_drillhole_aspnn_contract_excludes_prior_and_provenance():
    df = _segments()
    dh, _, _, names = aggregate_drillhole_features(
        df, ['aspnn_wpca_0'], ['x', 'y', 'z'],
        aspnn_cols=[c for c in df if c.startswith('aspnn_')])

    assert 'aspnn_wpca_0_mean' in names
    assert 'aspnn_wpca_0_max' in names
    assert dh.loc[dh.hole_id == 'H1', 'aspnn_wpca_0_mean'].iloc[0] == pytest.approx(6.0)
    assert not any('prior_available' in c or 'prospect' in c or 'hash' in c
                   or 'fingerprint' in c or 'fallback' in c for c in names)


def test_drillhole_aspnn_invalid_numeric_value_names_field():
    df = _segments()
    df.loc[0, 'aspnn_wpca_0'] = 'not-a-number'
    with pytest.raises(ValueError, match='aspnn_wpca_0.*not-a-number'):
        aggregate_drillhole_features(
            df, [], ['x', 'y', 'z'], aspnn_cols=['aspnn_wpca_0'])


def test_targets_at_voxel_indices_preserves_zyx_order():
    target = np.array([
        [[0, 1, 0], [1, 0, 1]],
        [[1, 0, 1], [0, 1, 0]],
    ], dtype=np.int8)
    indices = np.array([[1, 0, 2], [0, 1, 1], [1, 1, 0]])
    actual = _targets_at_voxel_indices(target, indices, target.shape, 3)
    expected = np.array([target[1, 0, 2], target[0, 1, 1], target[1, 1, 0]])
    np.testing.assert_array_equal(actual, expected)


def test_targets_at_voxel_indices_safe_shape_fallback():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        actual = _targets_at_voxel_indices(
            np.zeros((2, 2)), np.array([[0, 0, 0]]), (2, 2, 2), 1)
    assert actual is None
    assert caught and 'shape' in str(caught[0].message)
