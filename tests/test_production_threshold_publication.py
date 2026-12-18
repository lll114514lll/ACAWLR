import numpy as np
import pytest

from ACAWLR.standalone.publish_production_thresholds import calculate_thresholds
from ACAWLR.tests.test_production_resource_recompute import inputs
from ACAWLR.voxel_prediction_config import AREA_VOXEL_CONFIG, PRODUCTION_THRESHOLD, REPORT_FROZEN_THRESHOLD


def test_area1_selection_is_separate_from_independent_threshold():
    assert AREA_VOXEL_CONFIG[1]['resource_policy'] == {'domain': 'production_geometry', 'threshold': .820}
    assert AREA_VOXEL_CONFIG[1]['production_display_threshold'] == .60
    assert PRODUCTION_THRESHOLD == REPORT_FROZEN_THRESHOLD == .60


def test_area2_resource_threshold_is_not_classification_decision_threshold():
    area = AREA_VOXEL_CONFIG[2]
    assert area['resource_policy'] == {'domain': 'production_geometry', 'threshold': .820}
    assert area['production_display_threshold'] == .60
    assert area['decision_threshold'] == .53


def test_selection_masks_and_projection_totals_are_consistent():
    volume, geometry, excluded, _ = inputs()
    volume['voxel_meta']['valid_mask'][:, :, :2] = True
    volume['voxel_meta']['padding_mask'][:, :, -1] = True
    original = volume['probability_raw'].copy()
    rows, masks, projections = calculate_thresholds(volume, geometry, excluded, 2.1, (.82, .8))
    assert not (masks['production_p820'] & ~masks['production_p800']).any()
    for row in rows:
        body = masks[row['scenario']]
        assert not (body & excluded).any()
        assert not body[:, :, -1].any()
        assert not (body & ~geometry).any()
        assert row['inside_drillhole_support_voxels'] + row['outside_drillhole_support_voxels'] == row['body_voxels']
        assert projections.loc[projections.scenario.eq(row['scenario']), 'covered_metal_t'].sum() == pytest.approx(row['contained_metal_t'])
        assert row['contained_metal_t'] == pytest.approx(body.sum() * 12500 * 2.1 * .02 / 100)
    np.testing.assert_array_equal(volume['probability_raw'], original)


def test_missing_grade_is_reported_not_assigned_zero():
    volume, geometry, excluded, _ = inputs()
    volume['grade_prediction_valid_mask'] = np.full(volume['probability_raw'].shape, np.nan)
    rows, _, projections = calculate_thresholds(volume, geometry, excluded, 2.1, (.82, .8))
    assert all(np.isnan(row['contained_metal_t']) for row in rows)
    assert all(row['grade_missing_voxels'] == row['body_voxels'] for row in rows)
    assert projections.covered_metal_t.isna().all()
