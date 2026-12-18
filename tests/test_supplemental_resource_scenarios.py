import numpy as np
import pandas as pd
import pytest
from shapely.geometry import GeometryCollection, LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union

from ACAWLR.supplemental_resource_scenarios import (
    body_controls, extend_boundary, integrate_geometry, load_layer_predictions, make_field, polygon_parts,
    verify_calculation,
)


def constant_field(points):
    return np.tile([100., 97., .01], (len(points), 1))


@pytest.mark.parametrize('geometry', [Point(0, 0), LineString([(0, 0), (1, 1)]),
                                     MultiPoint([(0, 0), (1, 1)]), GeometryCollection()])
def test_polygon_parts_ignores_non_area_geometries(geometry):
    assert polygon_parts(geometry) == []


def test_integration_ignores_nested_boundary_contact_geometries():
    polygon = box(0, 0, 10, 10)
    geometry = GeometryCollection([polygon, GeometryCollection([
        LineString([(10, 10), (20, 10)]), Point(20, 20)])])
    assert polygon_parts(geometry) == [polygon]
    summary, _, _ = integrate_geometry(geometry, constant_field, 3.)
    assert summary['footprint_area_m2'] == pytest.approx(100.)
    assert summary['volume_m3'] == pytest.approx(300.)
    assert summary['contained_metal_t'] == pytest.approx(300 * 2.1 * .01 / 100)


def test_union_holes_and_percent_units():
    geometry = unary_union([box(0, 0, 10, 10), box(5, 0, 15, 10)])
    geometry = geometry.difference(box(6, 3, 9, 7))
    summary, _, _ = integrate_geometry(geometry, constant_field, 3.)
    assert summary['footprint_area_m2'] == pytest.approx(138.)
    assert summary['volume_m3'] == pytest.approx(414.)
    assert summary['mean_grade_pct'] == pytest.approx(.01)
    assert summary['contained_metal_t'] == pytest.approx(414 * 2.1 * .01 / 100)


def test_extension_exact_clipping_connectivity_and_no_far_island():
    seed = box(0, 0, 10, 10)
    samples = pd.DataFrame({'x': [15., 35., -5.], 'y': [5., 5., 5.],
                            'layer_probability': [.8, .9, .1]})
    result = extend_boundary(seed, samples, {'x': 10., 'y': 10.}, 30.)
    assert result.area == pytest.approx(200.)
    assert result.difference(seed.buffer(30)).area < 1e-8
    assert not result.intersects(box(31, 1, 39, 9))
    assert extend_boundary(seed, samples, {'x': 10., 'y': 10.}, 0).equals(seed)


def test_cell_buffer_intersection_not_full_cell_area():
    samples = pd.DataFrame({'x': [15.], 'y': [5.], 'layer_probability': [.9]})
    result = extend_boundary(box(0, 0, 10, 10), samples, {'x': 10., 'y': 10.}, 2.)
    assert result.area == pytest.approx(120.)


def test_two_hole_top_anchor_constant_mean_thickness_and_own_grade():
    controls = pd.DataFrame({'x': [0., 10.], 'y': [0., 0.],
        'top_z_m': [100., 120.], 'bottom_z_m': [97.9, 115.5],
        'thickness_m': [2.1, 4.5], 'grade_pct': [.0138, .0058]})
    reference = pd.DataFrame({'x': [0., 10., 0.], 'y': [0., 0., 10.],
                               'top_z_m': [50., 51., 52.]})
    field, parameters = make_field(controls, reference)
    values = field(controls[['x', 'y']].to_numpy())
    np.testing.assert_allclose(values[:, 0], controls.top_z_m)
    np.testing.assert_allclose(values[:, 0] - values[:, 1], 3.3)
    np.testing.assert_allclose(values[:, 2], controls.grade_pct)
    assert parameters['reference_coefficients'][1:] == pytest.approx([.1, .2])


def test_excel_chain_independently_recomputes(tmp_path):
    summary, vertices, triangles = integrate_geometry(box(700000, 4660000, 700010, 4660010), constant_field)
    path = tmp_path / 'chain.xlsx'
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame([dict(summary, scenario='test')]).to_excel(writer, sheet_name='scenarios', index=False)
        vertices.assign(scenario='test').to_excel(writer, sheet_name='vertices', index=False)
        triangles.assign(scenario='test').to_excel(writer, sheet_name='triangles', index=False)
    assert verify_calculation(path)['scenarios'] == 1


def test_reject_ambiguous_own_hole():
    frame = pd.DataFrame({'area_id': [1, 1], 'orebody_id': [4, 4], 'qc_status': ['valid'] * 2,
        'hole_id_norm': ['same'] * 2, 'x': [0., 0.], 'y': [0., 0.],
        'top_z_m': [10., 12.], 'bottom_z_m': [9., 11.], 'grade_pct': [.01, .02], 'thickness_m': [1., 1.]})
    with pytest.raises(ValueError, match='ambiguous'):
        body_controls(frame, 1, 4)


def test_prediction_sampling_does_not_use_other_layer_or_padding(tmp_path):
    records = []
    for coord_z in (5., 15., 25., 35.):
        for coord_y in (5., 15.):
            for coord_x in (5., 15.):
                records.append(dict(x=coord_x, y=coord_y, z=coord_z,
                    probability_raw=.99 if coord_z == 35 else .2,
                    inference_domain_mask=coord_x == 5, padding_mask=coord_y == 15))
    path = tmp_path / 'predictions.xlsx'
    pd.DataFrame(records).to_excel(path, index=False)

    def low_layer(points):
        return np.tile([12., 8., .01], (len(points), 1))

    result, spacing = load_layer_predictions(path, low_layer, margin_m=0)
    assert len(result) == 1
    assert result.layer_probability.iloc[0] == pytest.approx(.2)
    assert spacing == {'x': 10., 'y': 10., 'z': 10.}
