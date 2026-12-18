import json

import numpy as np
import pandas as pd
import pytest

from ACAWLR.resource_version_snapshot import (
    compare_results, create_snapshot, recompute_tables, requested_status,
    sha256, snapshot_requests, verify_snapshot,
)


def tables():
    vertices = pd.DataFrame([
        {'orebody_key': 'A2:O2', 'part': 0, 'vertex': index, 'x': point[0], 'y': point[1],
         'top_z_m': 12., 'bottom_z_m': 10., 'source_grade_pct': .02}
        for index, point in enumerate(((0., 0.), (10., 0.), (0., 10.)))])
    triangles = pd.DataFrame([{
        'orebody_key': 'A2:O2', 'part': 0, 'triangle': 0,
        'vertex0': 0, 'vertex1': 1, 'vertex2': 2,
        'area_m2': 50., 'volume_m3': 100., 'grade_volume_pct_m3': 2.,
        'contained_metal_t': .042}])
    intersections = pd.DataFrame([
        {'area_id': 2, 'orebody_id': 2, 'hole_id_norm': f'hole{index}',
         'x': point[0], 'y': point[1], 'top_z_m': 12., 'bottom_z_m': 10.,
         'grade_pct': .02, 'qc_status': 'valid'}
        for index, point in enumerate(((0., 0.), (10., 0.), (0., 10.)))])
    return vertices, triangles, intersections


def test_recompute_from_geometry_and_own_source_grade_not_requested_value():
    actual = recompute_tables(*tables(), 2.1)
    assert actual.volume_m3.iloc[0] == pytest.approx(100.)
    assert actual.ore_tonnage_t.iloc[0] == pytest.approx(210.)
    assert actual.source_contained_metal_t.iloc[0] == pytest.approx(.042)


def test_requested_versions_do_not_replace_calculated_values():
    rows = pd.DataFrame({'area': [1, 2, 2, 2],
                         'source_contained_metal_t': [756.50048, 113.3825036379543,
                                                      58.247164709910805, np.nan]})
    legacy_targets = {1: {'value': 3369.2, 'decimals': 1, 'unit': 'unspecified_by_user'},
                      2: {'value': 171.63, 'decimals': 2, 'unit': 't'}}
    status = requested_status(rows, legacy_targets)
    assert status[0]['status'] == 'requested_version_not_found'
    assert status[0]['verified_source_metal_t'] == 756.50048
    assert status[0]['requested_unit'] == 'unspecified_by_user'
    assert status[1]['status'] == 'verified'
    assert status[1]['supported_bodies'] == 2
    assert status[1]['verified_source_metal_t'] == pytest.approx(171.6296683478651)
    assert not status[1]['requested_value_used_in_calculation']


def test_user_accepted_targets_verified_without_changing_calculation():
    rows = pd.DataFrame({'area': [1, 2],
                         'source_contained_metal_t': [756.5004803889903, 171.6296683478651]})
    status = requested_status(rows)
    assert all(item['status'] == 'verified' for item in status)
    assert [item['reported_source_metal_t'] for item in status] == ['756.50', '171.63']
    assert status[0]['verified_source_metal_t'] == rows.source_contained_metal_t.iloc[0]


def test_legacy_snapshot_retains_its_own_targets():
    manifest = {'selected_results': [
        {'area': 1, 'requested_value': 3369.2, 'requested_unit': 'unspecified_by_user'},
        {'area': 2, 'requested_value': 171.63, 'requested_unit': 't'}]}
    targets = snapshot_requests(manifest)
    assert targets[1] == {'value': 3369.2, 'decimals': 1, 'unit': 'unspecified_by_user'}
    assert targets[2]['decimals'] == 2


def test_source_grade_tampering_rejected():
    vertices, triangles, intersections = tables()
    intersections['grade_pct'] = .2
    with pytest.raises(ValueError, match='own source IDW'):
        recompute_tables(vertices, triangles, intersections, 2.1)


def test_triangle_quantity_tampering_rejected():
    vertices, triangles, intersections = tables()
    triangles['contained_metal_t'] = 171.63
    with pytest.raises(ValueError, match='triangle term mismatch'):
        recompute_tables(vertices, triangles, intersections, 2.1)


def test_compare_results_preserves_body_identity_and_missing_support():
    actual = recompute_tables(*tables(), 2.1)
    expected = actual.copy()
    expected.loc[0, 'orebody_key'] = 'A1:O2'
    with pytest.raises(ValueError, match='identities'):
        compare_results(actual, expected)
    expected = actual.copy()
    expected.loc[0, 'source_contained_metal_t'] = np.nan
    with pytest.raises(ValueError, match='source_contained_metal_t'):
        compare_results(actual, expected)


def test_snapshot_integrity_and_recomputation(tmp_path):
    vertices, triangles, intersections = tables()
    actual = recompute_tables(vertices, triangles, intersections, 2.1)
    book = tmp_path / 'calculation_chain.xlsx'
    with pd.ExcelWriter(book) as writer:
        for name, frame in (('per_body', actual), ('vertices', vertices),
                            ('triangles', triangles), ('source_intersections', intersections)):
            frame.to_excel(writer, sheet_name=name, index=False)
    manifest = {'density_t_m3': 2.1, 'selected_results': requested_status(actual),
                'sha256': {'calculation_chain.xlsx': sha256(book)}}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    assert verify_snapshot(tmp_path)['calculation_verified']
    book.write_bytes(book.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='integrity'):
        verify_snapshot(tmp_path)


def test_existing_snapshot_not_overwritten(tmp_path):
    with pytest.raises(FileExistsError, match='will not overwrite'):
        create_snapshot(tmp_path, tmp_path / 'missing.xlsx', tmp_path)


def test_local_offsets_survive_projected_coordinate_excel_roundtrip(tmp_path):
    vertices, triangles, intersections = tables()
    vertices['x_offset_m'] = vertices.x
    vertices['y_offset_m'] = vertices.y
    vertices['x_origin_m'] = 708000.123456789
    vertices['y_origin_m'] = 4671000.123456789
    vertices['x'] += vertices.x_origin_m
    vertices['y'] += vertices.y_origin_m
    intersections['x'] += 708000.123456789
    intersections['y'] += 4671000.123456789
    path = tmp_path / 'large_coordinates.xlsx'
    vertices.to_excel(path, index=False)
    restored = pd.read_excel(path)
    assert recompute_tables(restored, triangles, intersections, 2.1).volume_m3.iloc[0] == 100.
    restored.loc[0, 'x_offset_m'] = 5.
    with pytest.raises(ValueError, match='coordinate reconstruction mismatch'):
        recompute_tables(restored, triangles, intersections, 2.1)
