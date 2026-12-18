import numpy as np
import pytest

from ACAWLR.mineralized_volume import thin_body_segments, constrain_logged_segments, integrate_segments


def test_thin_interval_does_not_count_blank_cell_volume():
    segments = thin_body_segments([(1, 1., 2.)], [2.5], 5., [True])
    rows = integrate_segments(segments, [.9], [.01], [.82, .6], 2500.)
    assert len(rows) == 2
    assert rows[0]['volume_m3'] == pytest.approx(2500.)
    assert rows[0]['metal_t'] == pytest.approx(.525)


def test_body_overlap_counted_once_and_identity_unresolved():
    segments = thin_body_segments([(1, 0., 3.), (2, 2., 4.)], [2.5], 5., [True])
    assert sum(row['top'] - row['bottom'] for row in segments) == pytest.approx(4.)
    assert sum(row['top'] - row['bottom'] for row in segments if row['orebody_id'] == 0) == pytest.approx(1.)
    assert next(row for row in segments if row['orebody_id'] == 0)['candidate_orebody_ids'] == '1;2'


def test_same_cell_negative_and_blank_are_not_counted_as_ore():
    segments = thin_body_segments([(1, 0., 5.)], [2.5], 5., [True])
    records = [{'bottom': 0., 'top': 2., 'mineralized': 1., 'status': 'valid'},
               {'bottom': 2., 'top': 4., 'mineralized': 0., 'status': 'valid'}]
    constrained, audits = constrain_logged_segments(segments, records)
    assert sum((row['top'] - row['bottom']) * row['fill'] for row in constrained) == pytest.approx(1.)
    assert audits[0]['accounted_thickness_m'] == pytest.approx(1.)
    assert constrained[-1]['evidence'] == 'unlogged_or_unknown_at_hole_column_not_counted'


def test_log_thickness_not_reapplied_to_each_voxel_or_threshold():
    segments = thin_body_segments([(1, 0., 10.)], [2.5, 7.5], 5., [True, True])
    constrained, audits = constrain_logged_segments(segments, [
        {'bottom': 0., 'top': 10., 'mineralized': 2., 'status': 'valid'}])
    rows = integrate_segments(constrained, [.9, .7], [.01, .01], [.82, .6], 1.)
    assert sum(row['volume_m3'] for row in rows if row['threshold'] == .82) == pytest.approx(1.)
    assert sum(row['volume_m3'] for row in rows if row['threshold'] == .6) == pytest.approx(2.)
    assert audits[0]['cap_factor'] == pytest.approx(.2)


def test_invalid_record_is_quarantined_not_clipped_to_full_mineralization():
    segments = thin_body_segments([(1, 0., 5.)], [2.5], 5., [True])
    constrained, _ = constrain_logged_segments(segments, [
        {'bottom': 0., 'top': 5., 'mineralized': 5.1, 'status': 'invalid_mineralized_exceeds_record'}])
    assert all(row['fill'] == 0 for row in constrained)


def test_thresholds_monotone_with_fixed_fractional_volume():
    segments = thin_body_segments([(1, 0., 10.)], [2.5, 7.5], 5., [True, True])
    rows = integrate_segments(segments, [.9, .7], [.01, .02], [.82, .6], 1.)
    assert sum(row['metal_t'] for row in rows if row['threshold'] == .6) > sum(
        row['metal_t'] for row in rows if row['threshold'] == .82)


def test_excluded_or_unmodeled_vertical_space_not_counted():
    segments = thin_body_segments([(1, 0., 10.)], [2.5, 7.5], 5., [True, False])
    assert sum(row['top'] - row['bottom'] for row in segments) == pytest.approx(5.)


def test_missing_grade_fails_instead_of_reporting_partial_total():
    segments = thin_body_segments([(1, 0., 5.)], [2.5], 5., [True])
    with pytest.raises(ValueError, match='grade'):
        integrate_segments(segments, [.9], [np.nan], [.6], 1.)


def test_logging_overlap_conflict_does_not_override_negative_portion():
    segments = thin_body_segments([(1, 0., 5.)], [2.5], 5., [True])
    constrained, _ = constrain_logged_segments(segments, [
        {'bottom': 0., 'top': 5., 'mineralized': 5., 'status': 'valid'},
        {'bottom': 2., 'top': 3., 'mineralized': 0., 'status': 'valid'}])
    assert sum((row['top'] - row['bottom']) * row['fill'] for row in constrained) == pytest.approx(4.)


@pytest.mark.parametrize('height', [float('nan'), 0., -1.])
def test_invalid_grid_height_rejected(height):
    with pytest.raises(ValueError):
        thin_body_segments([(1, 0., 1.)], [2.5], height, [True])
