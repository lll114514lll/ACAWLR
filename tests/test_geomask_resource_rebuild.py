import numpy as np
import pandas as pd
import pytest

from ACAWLR.standalone.rebuild_geomask_resources import align_grade_table
from ACAWLR.visual.resource_summary import calculate_resource_summary
from ACAWLR.geo_modeling.source_surface_mask import rasterize_closed_source_parts, complete_source_fallback


def meta():
    return dict(x_coords=np.array([25., 75.]), y_coords=np.array([25., 75.]),
                z_coords=np.array([2.5, 7.5]), spacing=np.array([50., 50., 5.]))


def test_existing_grade_is_not_extrapolated_into_new_geology():
    grid = meta()
    frame = pd.DataFrame(dict(x=[25.], y=[25.], z=[2.5], predicted_conditional_grade_pct=[.01]))
    grade = align_grade_table(frame, grid)
    probability = np.full((2, 2, 2), .7)
    mask = np.zeros_like(probability, bool)
    mask[0, 0, :2] = True
    result, _ = calculate_resource_summary(probability, grid, mask, grade, density_t_m3=2.1)
    assert result['grade_coverage_fraction'] == .5
    assert result['quantity_status'] == 'partial_grade_coverage'
    assert result['contained_metal_t'] == pytest.approx(12500*2.1*.01/100)
    assert result['mean_grade_pct'] == pytest.approx(.01)
    assert np.isnan(grade[0, 0, 1])


def test_grade_roundoff_maps_to_same_cell_but_shifted_grid_is_rejected():
    frame = pd.DataFrame(dict(x=[25.+1e-8], y=[25.], z=[2.5], predicted_conditional_grade_pct=[.02]))
    assert align_grade_table(frame, meta())[0, 0, 0] == .02
    frame['x'] = 26.
    with pytest.raises(ValueError, match='do not match'):
        align_grade_table(frame, meta())


def test_duplicate_grade_coordinates_fail_instead_of_silent_overwrite():
    frame = pd.DataFrame(dict(x=[25., 25.], y=[25., 25.], z=[2.5, 2.5],
                              predicted_conditional_grade_pct=[.01, .02]))
    with pytest.raises(ValueError, match='duplicate'):
        align_grade_table(frame, meta())


def thin_source_part():
    top = np.array([[0., 0., 1.3], [3., 0., 1.3], [0., 3., 1.3]])
    bottom = top.copy()
    bottom[:, 2] = 1.1
    return dict(status='ok', vertices=np.vstack((top, bottom)), top_vertex_count=3,
                top_faces=np.array([[0, 1, 2]]))


def test_source_overlap_keeps_subcell_layer_and_rejects_outside_triangle():
    grid = dict(x_coords=np.arange(4)+.5, y_coords=np.arange(4)+.5,
                z_coords=np.array([.5, 1.5, 2.5]), spacing=(1., 1., 1.))
    mask = rasterize_closed_source_parts([thin_source_part()], grid)
    assert mask[1, 0, 0]
    assert not mask[0].any() and not mask[2].any()
    assert not mask[:, 2:, 2:].any()


def test_source_fallback_only_complete_skipped_objects_and_no_padding(monkeypatch):
    grid = dict(x_coords=np.arange(4)+.5, y_coords=np.arange(4)+.5,
                z_coords=np.array([.5, 1.5, 2.5]), spacing=(1., 1., 1.))
    grid['inference_domain_mask'] = np.ones((3, 4, 4), bool)
    grid['inference_domain_mask'][:, :, -1] = False
    policy = dict(z_buffer_m=1., xy_extension_m=1.)
    mesh = dict(status='ok', boundary_status='complete', n_holes=3, parts=[thin_source_part()])
    monkeypatch.setattr('ACAWLR.geo_modeling.source_surface_mask.build_closed_orebody_mesh', lambda *a: mesh)
    outcomes = [dict(object_key='A1:O4', status='skipped', reason='insufficient_points')]
    exact, buffered, records = complete_source_fallback({}, 1, outcomes, grid, policy)
    assert exact.any() and np.all(buffered[exact])
    assert not buffered[:, :, -1].any()
    assert records[0]['status'] == 'complete_source_surface'
    mesh['status'] = 'partial'
    assert not complete_source_fallback({}, 1, outcomes, grid, policy)[1].any()
    mesh['status'] = 'ok'
    outcomes[0]['status'] = 'computed'
    assert not complete_source_fallback({}, 1, outcomes, grid, policy)[1].any()
