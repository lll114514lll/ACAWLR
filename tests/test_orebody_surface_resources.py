import numpy as np
import pandas as pd
import pytest

from ACAWLR.orebody_resources import grade_excel_sampler, integrate_layer_part
from ACAWLR.surface_triangulation import triangulate_ring


def part():
    top = np.array([[0., 0., 12.], [10., 0., 12.], [0., 10., 12.]])
    bottom = top.copy()
    bottom[:, 2] = 10.
    return {'vertices': np.vstack([top, bottom]), 'top_vertex_count': 3,
            'top_faces': np.array([[0, 1, 2]])}


def test_thin_surface_volume_not_bounding_box_or_display_voxel():
    result = integrate_layer_part(part(), np.full(3, .02))
    assert result['footprint_area_m2'] == 50.
    assert result['volume_m3'] == 100.
    assert result['mean_thickness_m'] == 2.
    assert result['grade_volume_pct_m3'] == pytest.approx(2.)
    assert result['mean_grade_pct'] == pytest.approx(.02)


def test_joint_thickness_grade_integral_is_not_product_of_means():
    data = part()
    data['vertices'][0, 2] = 16.
    result = integrate_layer_part(data, np.array([.06, .02, .02]))
    heights = np.array([6., 2., 2.])
    grades = heights / 100.
    expected = 50. * (grades.sum() * heights.sum() + np.dot(grades, heights)) / 12.
    assert result['grade_volume_pct_m3'] == pytest.approx(expected)
    assert result['grade_volume_pct_m3'] != pytest.approx(result['volume_m3'] * grades.mean())


def test_missing_grade_not_spread_over_whole_body():
    result = integrate_layer_part(part(), np.array([.02, np.nan, .03]))
    assert result['volume_m3'] == 100.
    assert result['grade_covered_volume_m3'] == 0.
    assert np.isnan(result['grade_volume_pct_m3'])


def test_crossed_surfaces_and_overlapping_fan_rejected():
    data = part()
    data['vertices'][0, 2] = 9.
    with pytest.raises(ValueError, match='crossed'):
        integrate_layer_part(data)
    data = part()
    data['polygon_ring'] = data['vertices'][:3, :2]
    data['top_faces'] = np.array([[0, 1, 2], [0, 2, 1]])
    with pytest.raises(ValueError, match='overlap'):
        integrate_layer_part(data)


def test_grade_sampler_no_remote_extrapolation():
    table = pd.DataFrame([{'x': column, 'y': row, 'z': depth,
                           'predicted_conditional_grade_pct': .02}
                          for column in (0., 10.) for row in (0., 10.) for depth in (0., 5.)])
    sample = grade_excel_sampler(table)
    assert sample(np.array([[5., 5., 2.]]))[0] == pytest.approx(.02)
    assert np.isnan(sample(np.array([[500., 5., 2.]]))[0])


@pytest.mark.parametrize('reverse', [False, True])
def test_concave_polygon_does_not_fill_gaps_or_overlap_triangles(reverse):
    ring = np.array([[0., 0.], [3., 0.], [3., 1.], [1., 1.], [1., 3.], [0., 3.]])
    if reverse:
        ring = ring[::-1]
    points, faces = triangulate_ring(ring, [[.5, .5], [.5, 1.], [2., 2.]])
    top = np.column_stack([points, np.full(len(points), 10.)])
    bottom = np.column_stack([points, np.full(len(points), 8.)])
    data = {'vertices': np.vstack([top, bottom]), 'top_faces': faces,
            'top_vertex_count': len(points), 'polygon_ring': ring}
    result = integrate_layer_part(data)
    assert result['footprint_area_m2'] == pytest.approx(5.)
    assert result['volume_m3'] == pytest.approx(10.)
    assert not ((points[:, 0] == 2.) & (points[:, 1] == 2.)).any()


def test_self_crossing_ring_is_not_closed_as_a_fictitious_body():
    with pytest.raises(ValueError, match='self-intersecting'):
        triangulate_ring([[0., 0.], [3., 3.], [0., 3.], [3., 0.]])


def test_internal_edge_refinement_preserves_polygon_and_control_points():
    ring = np.array([[0., 0.], [10., 0.], [10., 10.], [0., 10.]])
    points, faces = triangulate_ring(ring, [[1., 1.]], max_edge_m=10.1)
    triangles = points[faces]
    lengths = np.linalg.norm(np.roll(triangles, -1, axis=1) - triangles, axis=2)
    assert lengths.max() <= 10.1
    assert ((points[:, 0] == 1.) & (points[:, 1] == 1.)).any()
    area = np.abs(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])).sum() / 2.
    assert area == pytest.approx(100.)
