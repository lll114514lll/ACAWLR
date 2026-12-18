import numpy as np
import pandas as pd

from ACAWLR.grade_data import inspect_grade_workbook
from ACAWLR.audit_workbook import audit_workbook
from ACAWLR.orebody_grade import (
    GradeModelConfig,
    build_closed_orebody_mesh,
    build_orebody_grade_product,
    export_orebody_grade_product,
    grade_mesh_vertex_values,
    leave_one_hole_out_grade_cv,
)


def _grade_data(n=4):
    holes = [f'h{i}' for i in range(n)]
    points = np.array([[0., 0.], [10., 0.], [10., 10.], [0., 10.]])[:n]
    intersections = pd.DataFrame({
        'area_id': 1,
        'orebody_id': 2,
        'hole_id_norm': holes,
        'x': points[:, 0], 'y': points[:, 1],
        'top_z_m': 20., 'bottom_z_m': 10.,
        'grade_pct': np.linspace(.01, .04, n),
        'qc_status': 'valid',
        'source_row': np.arange(n) + 2,
    })
    polygons = [{
        'area_id': 1, 'orebody_id': 2, 'block_id': 1,
        'subblock_id': '1', 'grade_pct': .02,
        'vertices': np.array([[0., 0.], [10., 0.], [10., 10.], [0., 10.]]),
    }]
    from matplotlib.path import Path
    polygons[0]['path'] = Path(np.vstack([polygons[0]['vertices'], polygons[0]['vertices'][0]]), closed=True)
    return {'intersections': intersections, 'polygons': polygons,
            'polygon_qc': pd.DataFrame()}




def test_empty_grade_product_exports_validation_and_vertex_schema(tmp_path):
    product = {
        'observed_orebody_key': 'A1:O2', 'area_id': 1, 'orebody_id': 2,
        'status': 'unsupported_insufficient_holes', 'schema_version': 1,
        'mesh': {'vertices': np.empty((0, 3))}, 'grade_field': None,
        'validation': {'metrics': {}}, 'config': GradeModelConfig().__dict__,
    }
    vertices = grade_mesh_vertex_values(product)
    assert vertices.empty
    assert 'supported' in vertices.columns
    export_orebody_grade_product(product, tmp_path)
    assert (tmp_path / 'A1_O2_grade_validation.csv').exists()


def test_grade_cv_is_grouped_by_hole_and_returns_support_metrics():
    result = leave_one_hole_out_grade_cv(_grade_data()['intersections'])
    assert result['supported']
    assert result['metrics']['n_holes'] == 4
    assert result['metrics']['coverage'] == 1.0
    assert result['predictions']['hole_id_norm'].nunique() == 4


def test_closed_orebody_mesh_has_side_faces_and_valid_indices():
    result = build_closed_orebody_mesh(_grade_data(), 1, 2)
    assert result['status'] == 'ok'
    assert len(result['side_faces']) > 0
    assert result['faces'].min() >= 0
    assert result['faces'].max() < len(result['vertices'])
    assert len(result['faces']) == len(result['top_faces']) + len(result['bottom_faces']) + len(result['side_faces'])


def test_orebody_grade_product_never_uses_another_orebody():
    data = _grade_data(4)
    other = data['intersections'].copy()
    other['orebody_id'] = 99
    other['grade_pct'] = 1.0
    data['intersections'] = pd.concat([data['intersections'], other], ignore_index=True)
    result = build_orebody_grade_product(
        data, 1, 2, config=GradeModelConfig(n_neighbors=3),
        grid_spacing=(5., 5., 5.))
    assert result['status'] == 'ok'
    assert np.nanmax(result['grade_field']['grade_estimate']) < 0.1
    assert result['observed_orebody_key'] == 'A1:O2'


def test_workbook_without_grade_triplets_fails_contract(tmp_path):
    block = pd.DataFrame([{
        'block': 1, 'position_x': 700000., 'position_y': 4665000.,
        'grade': .01, 'mine': 1,
    }])
    malformed = pd.DataFrame({'hole_id': ['H1']})
    workbook = tmp_path / 'missing_triplets.xlsx'
    with pd.ExcelWriter(workbook, engine='openpyxl') as writer:
        block.to_excel(writer, sheet_name='Sheet2', index=False)
        block.to_excel(writer, sheet_name='Sheet3', index=False)
        malformed.to_excel(writer, sheet_name='Sheet10', index=False)
        malformed.to_excel(writer, sheet_name='Sheet11', index=False)
    inventory = inspect_grade_workbook(workbook)
    assert not inventory['contract_valid']
    assert '__at_least_one_grade_triplet__' in inventory['sheets'][1]['missing_columns']


    source = pd.DataFrame([{
        'hole_id': 'H1', 'x': 700000., 'y': 4665000., 'elevation': 500.,
        'depth_from': 0., 'depth_to': 10., 'rock_type': '砂岩',
        'mineralized': 0.,
    }])
    block = pd.DataFrame([{
        'block': 1, 'position_x': 700000., 'position_y': 4665000.,
        'grade': .01, 'mine': 1,
    }])
    drill = pd.DataFrame([{
        'hole_id': 'H1', 'thickness_1': 2., 'grade_1': .01, 'z_1': 490.,
    }])
    workbook = tmp_path / 'legacy.xlsx'
    with pd.ExcelWriter(workbook, engine='openpyxl') as writer:
        source.to_excel(writer, sheet_name='Sheet1', index=False)
        block.to_excel(writer, sheet_name='Sheet2', index=False)
        block.to_excel(writer, sheet_name='Sheet3', index=False)
        drill.to_excel(writer, sheet_name='Sheet10', index=False)
        drill.to_excel(writer, sheet_name='Sheet11', index=False)
    result = audit_workbook(workbook, output_dir=tmp_path / 'audit', plot=False)
    assert result['selected_product']['status'] == 'unsupported_missing_mining_area'


def test_actual_workbook_lists_sheet2_sheet10_and_sheet11():
    from ACAWLR.data_utils import DRILLHOLE_PATH
    from pathlib import Path
    if not Path(DRILLHOLE_PATH).exists():
        return
    inventory = inspect_grade_workbook(DRILLHOLE_PATH)
    assert inventory['contract_valid']
    pairs = inventory['required_pairs']
    assert pairs['1'] == {'block': 'Sheet2', 'drillhole': 'Sheet10'}
    assert pairs['2'] == {'block': 'Sheet3', 'drillhole': 'Sheet11'}
    by_sheet = {item['sheet']: item for item in inventory['sheets']}
    assert by_sheet['Sheet2']['rows'] == 125
    assert by_sheet['Sheet10']['rows'] == 40
    assert by_sheet['Sheet11']['rows'] == 40


def test_grade_field_exposes_block_xy_mask_and_masks_outside_block():
    result = build_orebody_grade_product(
        _grade_data(), 1, 2, grid_spacing=(5., 5., 5.))
    field = result['grade_field']
    assert field['block_mask_source'] == 'authoritative_block_polygon'
    assert field['block_xy_mask'].shape == (len(field['y_coords']), len(field['x_coords']))
    assert np.all(field['supported_mask'] <= field['mask'])
    assert np.all(field['mask'] <= field['block_xy_mask'][None, :, :])


def test_closed_mesh_fails_closed_when_block_is_beyond_hole_support():
    data = _grade_data(4)
    data['polygons'][0]['vertices'] = np.array([
        [1000., 1000.], [1010., 1000.], [1010., 1010.], [1000., 1010.]])
    result = build_closed_orebody_mesh(data, 1, 2)
    assert result['status'] == 'unsupported_no_valid_polygon_mesh'
    assert any(part['status'] == 'unsupported_boundary_outside_hole_support'
               for part in result['parts'])


def test_closed_mesh_rejects_fan_edges_above_explicit_limit():
    result = build_closed_orebody_mesh(
        _grade_data(), 1, 2, max_triangle_edge_m=9.0)
    assert result['status'] == 'unsupported_no_valid_polygon_mesh'
    assert any(part['status'] == 'unsupported_triangle_edge_exceeds_limit'
               for part in result['parts'])


def test_partial_boundary_is_not_reported_as_complete():
    data = _grade_data(4)
    data['polygon_qc'] = pd.DataFrame([{
        'area_id': 1, 'orebody_id': 2, 'status': 'partial_boundary'}])
    result = build_closed_orebody_mesh(data, 1, 2)
    assert result['status'] == 'partial'
    assert result['boundary_status'] == 'partial_authoritative_boundary'
