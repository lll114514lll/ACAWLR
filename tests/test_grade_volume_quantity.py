import numpy as np
import pytest

from ACAWLR.voxel_prediction_support import compute_grade_volume_quantity


def _meta(shape, spacing=(10.0, 10.0, 5.0)):
    return {
        'spacing': spacing,
        'valid_mask': np.ones(shape, dtype=bool),
    }


def test_full_voxel_grade_volume_quantity():
    result = compute_grade_volume_quantity(
        np.ones((1, 1, 1)), np.full((1, 1, 1), 2.0), _meta((1, 1, 1)))
    assert result['effective_orebody_volume_m3'] == pytest.approx(500.0)
    assert result['conditional_grade_volume_pct_m3'] == pytest.approx(1000.0)
    assert result['weighted_conditional_grade_pct'] == pytest.approx(2.0)
    assert result['quantity_unit'] == '%·m³'


def test_half_voxel_and_sub_voxel_thickness_are_conservative():
    fraction = np.array([[[0.2]], [[0.6]]], dtype=float)
    result = compute_grade_volume_quantity(
        fraction, np.full_like(fraction, 10.0), _meta(fraction.shape))
    assert result['effective_orebody_volume_m3'] == pytest.approx(400.0)
    assert result['conditional_grade_volume_pct_m3'] == pytest.approx(4000.0)
    assert result['weighted_conditional_grade_pct'] == pytest.approx(10.0)


def test_masks_nan_and_unsupported_grade_are_excluded():
    occupancy = np.ones((1, 1, 4), dtype=float)
    grade = np.array([[[1.0, np.nan, 3.0, 4.0]]])
    support = np.array([[[True, True, False, True]]])
    meta = _meta(occupancy.shape)
    meta['padding_mask'] = np.array([[[False, True, False, False]]])
    result = compute_grade_volume_quantity(
        occupancy, grade, meta, support_mask=support)
    assert result['grade_supported_voxel_count'] == 2
    assert result['effective_orebody_volume_m3'] == pytest.approx(1000.0)
    assert result['conditional_grade_volume_pct_m3'] == pytest.approx(2500.0)
    assert result['weighted_conditional_grade_pct'] == pytest.approx(2.5)


def test_shape_and_fraction_contracts_fail_closed():
    with pytest.raises(ValueError, match='shape'):
        compute_grade_volume_quantity(
            np.ones((1, 1, 2)), np.ones((1, 1, 1)), _meta((1, 1, 2)))
    with pytest.raises(ValueError, match='\[0, 1\]'):
        compute_grade_volume_quantity(
            np.array([[[1.1]]]), np.ones((1, 1, 1)), _meta((1, 1, 1)))


def test_zero_occupancy_reports_no_supported_quantity():
    result = compute_grade_volume_quantity(
        np.zeros((1, 1, 1)), np.ones((1, 1, 1)), _meta((1, 1, 1)))
    assert not result['supported']
    assert np.isnan(result['weighted_conditional_grade_pct'])
