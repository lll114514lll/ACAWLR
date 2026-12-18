import numpy as np
import pytest

from ACAWLR.standalone.resource_threshold_sensitivity import nearest_target_threshold


def test_inverse_includes_all_tied_scores():
    scores = np.array([.8, .9, .8, .7])
    metal = np.array([3., 2., 4., 8.])
    result = nearest_target_threshold(scores, metal, 7.)
    assert result['threshold'] == .8
    assert result['body_voxels'] == 3
    assert result['metal_t'] == 9.
    assert metal[scores >= result['threshold']].sum() == result['metal_t']


def test_out_of_range_target_is_explicit_and_inputs_are_unchanged():
    scores = np.array([.9, .8])
    metal = np.array([2., 3.])
    result = nearest_target_threshold(scores, metal, 100.)
    assert result['metal_t'] == 5.
    assert result['target_within_total_metal'] is False
    np.testing.assert_array_equal(scores, [.9, .8])
    np.testing.assert_array_equal(metal, [2., 3.])


def test_bad_inputs_fail_closed():
    with pytest.raises(ValueError):
        nearest_target_threshold([], [], 5.)
    with pytest.raises(ValueError):
        nearest_target_threshold([.9], [-1.], 5.)
    with pytest.raises(ValueError):
        nearest_target_threshold([.9], [1.], np.nan)
