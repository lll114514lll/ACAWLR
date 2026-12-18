import numpy as np
import pandas as pd

from ACAWLR.orebody_continuity import (
    associate_observed_orebodies_to_components,
    build_observed_orebody_layer_meshes,
    build_orebody_interval_crosswalk,
    diagnose_observed_orebody_support,
    flatten_observed_layer_meshes,
    load_geological_constraints,
    observed_orebody_key,
    rasterize_observed_orebody_intersections,
    summarize_orebody_crosswalk,
)


def _two_overlapping_observed_orebodies():
    rows = []
    for orebody, z_top in ((1, 100.0), (2, 70.0)):
        for suffix, (x, y, dz) in enumerate(
                ((0.0, 0.0, 0.0), (10.0, 0.0, 1.0),
                 (0.0, 10.0, -1.0)), start=1):
            rows.append({
                'area_id': 1, 'orebody_id': orebody,
                'hole_id_norm': f'o{orebody}h{suffix}', 'x': x, 'y': y,
                'top_z_m': z_top + dz, 'bottom_z_m': z_top - 10.0 + dz,
                'qc_status': 'valid',
            })
    polygons = [
        {'area_id': 1, 'orebody_id': orebody, 'block_id': orebody,
         'vertices': np.array([[-1., -1.], [12., -1.], [-1., 12.]])}
        for orebody in (1, 2)]
    return pd.DataFrame(rows), polygons


def test_overlapping_xy_orebody_ids_never_share_layer_mesh():
    intersections, polygons = _two_overlapping_observed_orebodies()
    support = diagnose_observed_orebody_support(intersections, polygons)
    assert set(support.observed_orebody_key) == {'A1:O1', 'A1:O2'}
    assert set(support.status) == {'supported'}
    meshes = build_observed_orebody_layer_meshes(intersections, polygons)
    ok = [record for record in meshes if record['status'] == 'ok']
    assert {record['observed_orebody_key'] for record in ok} == {'A1:O1', 'A1:O2'}
    for record in ok:
        assert all(str(hole).startswith(
            'o1' if record['orebody_id'] == 1 else 'o2')
                   for hole in record['source_hole_id'])
        assert record['model_prediction_continuity'] is False


def test_observed_mesh_tables_keep_namespace_and_source_holes():
    intersections, polygons = _two_overlapping_observed_orebodies()
    meshes = build_observed_orebody_layer_meshes(intersections, polygons)
    summary, vertices, faces = flatten_observed_layer_meshes(meshes)
    assert set(summary.entity_namespace) == {'observed_orebody'}
    assert vertices.source_hole_id_norm.notna().all()
    assert set(faces.surface) == {'top', 'bottom'}


def test_observed_to_predicted_relation_reports_fragmentation_and_overmerge():
    intersections, _ = _two_overlapping_observed_orebodies()
    meta = {'shape': (4, 2, 2), 'origin': (-1., -1., 50.),
            'spacing': (10., 10., 10.)}
    observed = rasterize_observed_orebody_intersections(intersections, meta)
    components = np.zeros(meta['shape'], dtype=np.int32)
    components[observed['labels'] == observed['key_to_code']['A1:O1']] = 1
    components[observed['labels'] == observed['key_to_code']['A1:O2']] = 1
    relation = associate_observed_orebodies_to_components(
        observed, components, meta, area_id=1)
    assert set(relation.association_status) == {'possible_overmerge'}
    assert relation.changes_probability.eq(False).all()


def test_default_geological_constraints_fail_closed():
    from pathlib import Path
    config_path = Path(__file__).parents[1] / 'config' / 'geological_constraints.yaml'
    result = load_geological_constraints(config_path)
    assert result['enabled'] is False
    assert result['areas'] == {}


def test_observed_orebody_keys_are_area_qualified():
    assert observed_orebody_key(1, 1) == 'A1:O1'
    assert observed_orebody_key(2, 1) == 'A2:O1'


def test_crosswalk_matches_absolute_interval_overlap_without_duplication():
    intervals = pd.DataFrame([{
        'source_interval_id': 7, 'mining_area': 1, 'hole_id': 'H1',
        'depth_from': 100.0, 'depth_to': 110.0,
        'z_top_absolute': 400.0, 'z_bottom_absolute': 390.0,
        'orebody_event_id': '1|h1|ORE0001', 'target': 1.0,
    }])
    intersections = pd.DataFrame([{
        'area_id': 1, 'hole_id_norm': 'h1', 'orebody_id': 2,
        'top_z_m': 399.0, 'bottom_z_m': 391.0,
        'source_sheet': 'Sheet10', 'source_row': 4,
    }])
    result = build_orebody_interval_crosswalk(intervals, intersections)
    assert len(result) == 1
    row = result.iloc[0]
    assert row.observed_orebody_key == 'A1:O2'
    assert row.match_status == 'unique_overlap_match'
    assert row.overlap_m == 8.0
    assert intervals.shape[0] == 1


def test_layer_mesh_requires_at_least_three_holes():
    intersections = pd.DataFrame([{
        'area_id': 1, 'orebody_id': 1, 'hole_id_norm': 'h1',
        'x': 0.0, 'y': 0.0, 'top_z_m': 100.0, 'bottom_z_m': 90.0,
    }])
    try:
        build_observed_orebody_layer_meshes(intersections, [], min_holes=1)
    except ValueError as exc:
        assert 'min_holes' in str(exc)
    else:
        raise AssertionError('safe mesh construction must fail closed')


def test_layer_mesh_is_independent_interpretation_for_three_holes():
    intersections = pd.DataFrame([
        {'area_id': 1, 'orebody_id': 1, 'hole_id_norm': 'h1', 'x': 0.0, 'y': 0.0,
         'top_z_m': 100.0, 'bottom_z_m': 90.0},
        {'area_id': 1, 'orebody_id': 1, 'hole_id_norm': 'h2', 'x': 10.0, 'y': 0.0,
         'top_z_m': 101.0, 'bottom_z_m': 91.0},
        {'area_id': 1, 'orebody_id': 1, 'hole_id_norm': 'h3', 'x': 0.0, 'y': 10.0,
         'top_z_m': 99.0, 'bottom_z_m': 89.0},
    ])
    polygons = [{'area_id': 1, 'orebody_id': 1, 'block_id': 4,
                 'vertices': np.array([[-1., -1.], [12., -1.], [-1., 12.]])}]
    result = build_observed_orebody_layer_meshes(
        intersections, polygons, max_nearest_hole_distance_m=20.0)
    assert result[0]['status'] == 'ok'
    assert result[0]['model_prediction_continuity'] is False
    assert result[0]['faces'].shape[0] == 2
