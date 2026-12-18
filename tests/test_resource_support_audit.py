import numpy as np
import pytest

from ACAWLR.standalone.audit_resource_support import partition


def test_partition_reconciles_metal_and_reports_extrapolation():
    body = np.array([True, True, True, False])
    support = np.array([True, False, False, True])
    result = partition(body, support, np.array([.02, .04, .06, 99.]), 12500., 2.1)
    assert result['inside_voxels'] == 1
    assert result['outside_voxels'] == 2
    assert result['inside_metal_t'] == pytest.approx(5.25)
    assert result['outside_metal_t'] == pytest.approx(26.25)
    assert result['outside_voxel_fraction'] == pytest.approx(2 / 3)


def test_missing_grade_stays_unavailable_not_zero_metal():
    result = partition(np.ones(2, bool), np.array([True, False]), np.array([np.nan, .02]), 12500., 2.1)
    assert result['inside_metal_t'] is None
    assert result['inside_grade_covered_voxels'] == 0
    assert result['outside_metal_t'] == pytest.approx(5.25)
    with pytest.raises(ValueError, match='share a grid'):
        partition(np.ones(2, bool), np.ones(3, bool), np.ones(2), 1., 2.1)
