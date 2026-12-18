import json

import numpy as np
import pytest

from ACAWLR.geo_modeling.voxel_grid import write_voxel_excel
from ACAWLR.standalone.recompute_production_resources import aligned_masks, calculate_scenarios, recompute


def inputs():
    shape = (2, 3, 4)
    meta = {'shape': shape, 'area_id': 1, 'spacing': np.array([50., 50., 5.]),
            'x_coords': np.arange(4) * 50., 'y_coords': np.arange(3) * 50.,
            'z_coords': np.arange(2) * 5., 'inference_domain_mask': np.ones(shape, bool),
            'padding_mask': np.zeros(shape, bool), 'valid_mask': np.zeros(shape, bool)}
    probability = np.linspace(.1, .95, np.prod(shape)).reshape(shape)
    volume = {'probability_raw': probability, 'voxel_meta': meta,
              'predicted_conditional_grade_pct': np.full(shape, .02),
              'grade_prediction_valid_mask': np.ones(shape, bool),
              'grade_valid_mask': np.zeros(shape, bool),
              'grade_prediction_extrapolated_mask': np.ones(shape, bool)}
    excluded = np.zeros(shape, bool)
    excluded[:, 1, 2] = True
    geometry = np.ones(shape, bool) & ~excluded
    policy = {'domain': 'geology_band', 'lateral_expansion_cells': 2, 'target_space_fraction': .012}
    return volume, geometry, excluded, policy


def test_primary_is_exact_geometry_p60_and_integral_not_probability_weighted():
    volume, geometry, excluded, policy = inputs()
    rows, masks, projections = calculate_scenarios(volume, geometry, excluded, geometry, policy, 2.1)
    expected = geometry & (volume['probability_raw'] >= .6)
    assert np.array_equal(masks['production_p60'], expected)
    primary = rows[1]
    assert primary['orebody_volume_m3'] == expected.sum() * 12500
    assert primary['ore_tonnage_t'] == expected.sum() * 12500 * 2.1
    assert primary['contained_metal_t'] == pytest.approx(expected.sum() * 12500 * 2.1 * .02 / 100)
    assert projections.loc[projections.scenario.eq('production_p60'), 'covered_metal_t'].sum() == pytest.approx(primary['contained_metal_t'])
    assert all(not (mask & excluded).any() for mask in masks.values())
    assert rows[0]['orebody_volume_m3'] >= primary['orebody_volume_m3'] >= rows[2]['orebody_volume_m3']


def test_invalid_grade_not_counted_and_unknown_support_not_inference_clip():
    volume, geometry, excluded, policy = inputs()
    volume['grade_prediction_valid_mask'][:] = False
    volume['predicted_conditional_grade_pct'][:] = 100.
    rows, masks, projections = calculate_scenarios(volume, geometry, excluded, geometry, policy, 2.1)
    assert masks['production_p60'].any()
    assert rows[1]['grade_coverage_fraction'] == 0
    assert np.isnan(rows[1]['contained_metal_t'])
    assert rows[1]['body_grade_missing_voxels'] == rows[1]['body_voxels']
    assert projections.covered_metal_t.isna().all()


def test_partial_grade_reports_only_covered_metal_and_excludes_nonfinite_grade():
    volume, geometry, excluded, policy = inputs()
    volume['predicted_conditional_grade_pct'][1, 0, 2] = np.inf
    volume['grade_prediction_valid_mask'][1, 0, 3] = False
    rows, masks, _ = calculate_scenarios(volume, geometry, excluded, geometry, policy, 2.1)
    primary = rows[1]
    assert primary['body_grade_missing_voxels'] == 2
    assert 0 < primary['grade_coverage_fraction'] < 1
    assert primary['quantity_status'] == 'partial_grade_coverage'
    assert primary['contained_metal_t'] == pytest.approx((masks['production_p60'].sum() - 2) * 12500 * 2.1 * .02 / 100)


def test_padding_and_barren_veto_survive_expansion():
    volume, geometry, excluded, policy = inputs()
    volume['voxel_meta']['padding_mask'][:, :, -1] = True
    _, masks, _ = calculate_scenarios(volume, geometry, excluded, np.ones_like(geometry), policy, 2.1)
    assert all(not mask[:, :, -1].any() for mask in masks.values())
    assert all(not (mask & excluded).any() for mask in masks.values())
    with pytest.raises(ValueError, match='overlaps excluded'):
        calculate_scenarios(volume, np.ones_like(geometry), excluded, geometry, policy, 2.1)


def test_resource_command_preserves_inputs_and_exports(tmp_path):
    volume, geometry, excluded, policy = inputs()
    run = tmp_path / 'run'
    production = run / 'production'
    independent = run / 'independent/area1'
    production.mkdir(parents=True)
    independent.mkdir(parents=True)
    meta = volume['voxel_meta']
    write_voxel_excel(production / 'voxel_predictions.xlsx', volume['probability_raw'], meta, 1,
                      dict(volume, supported=True))
    coordinates = {key: meta[key] for key in ('x_coords', 'y_coords', 'z_coords')}
    np.savez_compressed(production / 'production_interpretation_domains.npz', geometry=geometry,
                        excluded=excluded, positive=np.zeros_like(geometry), **coordinates)
    np.savez_compressed(production / 'gempy_stratiform_geo_mask.npz', geo_mask=geometry, **coordinates)
    (run / 'configuration.json').write_text(json.dumps({'area1': {'resource_policy': policy}}))
    (run / 'run_status.json').write_text(json.dumps({'status': 'complete', 'smoke_only': False}))
    (independent / 'voxel_metrics_heldout.json').write_text(json.dumps({'test': {'n': 5}}))
    before = {path: path.read_bytes() for path in run.rglob('*') if path.is_file()}
    output = tmp_path / 'resources'
    report = recompute(run, output)
    assert report['input_hashes_unchanged']
    assert report['training_performed'] is False
    assert report['independent_test'] == {'n': 5}
    assert all(path.read_bytes() == value for path, value in before.items())
    assert (output / 'resource_projection_p60.png').exists()
    assert (output / 'resource_results.xlsx').exists()
    with pytest.raises(FileExistsError):
        recompute(run, output)
    shifted = dict(meta, x_coords=meta['x_coords'] + 1)
    with pytest.raises(ValueError, match='x_coords mismatch'):
        aligned_masks(production / 'production_interpretation_domains.npz', shifted, ('geometry',))
