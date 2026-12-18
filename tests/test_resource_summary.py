import json

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

from ACAWLR.visual.resource_summary import apply_resource_density, calculate_resource_summary, plot_resource_summary
from ACAWLR.visual.sample_population import plot_support_prediction_counts
from ACAWLR.visual.prospect_mapper import plot_depth_slices


def data():
    probability = np.full((2, 2, 3), .1)
    probability[0, 0, :2] = .8
    meta = {'spacing': (10., 20., 5.), 'x_coords': np.array([5., 15., 25.]),
            'y_coords': np.array([10., 30.]), 'z_coords': np.array([2.5, 7.5]),
            'inference_domain_mask': np.ones(probability.shape, dtype=bool)}
    return probability, meta, np.ones_like(probability, dtype=bool)


def test_resource_volume_extents_grade_and_density():
    probability, meta, geology = data()
    row, body = calculate_resource_summary(probability, meta, geology,
                                           np.full_like(probability, .02), density_t_m3=2.5)
    assert body.sum() == 2
    assert row['orebody_volume_m3'] == 2000
    assert row['ore_tonnage_t'] == 5000
    assert row['contained_metal_t'] == pytest.approx(1.)
    assert row['space_fraction'] == pytest.approx(2/12)
    assert row['xy_fraction'] == pytest.approx(2/6)
    assert row['x_min'] == 0 and row['x_max'] == 20
    assert row['y_span_m'] == 20 and row['z_span_m'] == 5


def test_missing_density_does_not_publish_fabricated_reserves(tmp_path):
    probability, meta, geology = data()
    row, _ = calculate_resource_summary(probability, meta, geology)
    assert np.isnan(row['ore_tonnage_t'])
    assert np.isnan(row['contained_metal_t'])
    assert row['ore_tonnage_per_unit_density'] == 2000
    assert row['quantity_status'] == 'density_missing'
    plot_resource_summary([row], tmp_path / 'summary.png')
    assert (tmp_path / 'summary.png').exists()


def test_thickness_fill_grade_is_volume_weighted_and_reconciles_metal():
    probability, meta, geology = data()
    grade = np.full_like(probability, .02)
    grade[0, 0, 1] = .04
    fill = np.ones(probability.shape[1:])
    fill[0, 1] = .25
    row, _ = calculate_resource_summary(probability, meta, geology, grade,
                                        density_t_m3=2.1, fill_fraction=fill)
    assert row['mean_grade_pct'] == pytest.approx(.024)
    assert row['contained_metal_t'] == pytest.approx(row['ore_tonnage_t']*.024/100)
    assert len(row['mask_provenance']['body_mask_sha256']) == 64


def test_partial_grade_not_applied_to_ungraded_volume():
    probability, meta, geology = data()
    grade = np.full_like(probability, np.nan)
    grade[0, 0, 0] = .02
    row, _ = calculate_resource_summary(probability, meta, geology, grade, density_t_m3=2.5)
    assert row['grade_coverage_fraction'] == .5
    assert row['contained_metal_t'] == pytest.approx(.5)
    assert row['quantity_status'] == 'partial_grade_coverage'


def test_user_density_is_tonnes_per_cubic_metre_not_kilograms():
    probability, meta, geology = data()
    row, _ = calculate_resource_summary(probability, meta, geology, np.full_like(probability, .02))
    updated = apply_resource_density(row, 2100. / 1000.)
    assert updated['ore_tonnage_t'] == 4200.
    assert updated['contained_metal_t'] == pytest.approx(.84)
    assert updated['quantity_status'] == 'complete_model_estimate'
    assert np.isnan(row['ore_tonnage_t'])


def test_density_does_not_create_metal_without_grade():
    probability, meta, geology = data()
    row, _ = calculate_resource_summary(probability, meta, geology)
    updated = apply_resource_density(row, 2.1)
    assert updated['ore_tonnage_t'] == 4200.
    assert np.isnan(updated['contained_metal_t'])
    assert updated['quantity_status'] == 'grade_unavailable'
    with pytest.raises(ValueError, match='density'):
        apply_resource_density(row, -2.1)


def test_pipeline_uses_supplied_density_without_changing_training_configuration():
    from ACAWLR.voxel_prediction_pipeline import VoxelPredictionPipeline
    pipeline = VoxelPredictionPipeline(['feature'], device='cpu')
    assert pipeline.ore_density_t_m3 == 2.1
    assert pipeline.n_epochs == 50
    assert pipeline.early_stop == 40
    with pytest.raises(ValueError, match='ore_density_t_m3'):
        VoxelPredictionPipeline(['feature'], ore_density_t_m3=np.inf, device='cpu')


def test_unknown_support_never_counted_as_true_negative(tmp_path):
    probability, _, _ = data()
    observed = np.zeros_like(probability, dtype=bool)
    observed[0, 0, :2] = True
    target = np.zeros_like(probability)
    target[0, 0, 0] = 1.
    audit = plot_support_prediction_counts(target, probability, observed,
                                           np.ones_like(observed), tmp_path)
    assert audit['support_voxels'] == 12
    assert audit['observed_voxels'] == 2
    assert audit['unknown_support_voxels'] == 10
    assert not audit['unknown_used_as_negative']
    assert audit['raw_observed_voxels'] == 2
    assert audit['excluded_observed_voxels'] == 0


def test_population_audits_excluded_observations_without_relabelling(tmp_path):
    probability, _, _ = data()
    target = np.zeros_like(probability)
    observed = np.zeros_like(probability, dtype=bool)
    observed[0, 0, :] = True
    support = np.ones_like(observed)
    support[0, 0, 0] = False
    probability[0, 0, 1] = np.nan
    target[0, 0, 2] = np.nan
    audit = plot_support_prediction_counts(target, probability, observed, support, tmp_path)
    assert audit['raw_observed_voxels'] == 3
    assert audit['observed_voxels'] == 0
    assert audit['excluded_observed_voxels'] == 3
    assert audit['observed_outside_support_voxels'] == 1
    assert audit['observed_nonfinite_probability_voxels'] == 1
    assert audit['observed_nonfinite_target_voxels'] == 1
    assert audit['unknown_support_voxels'] == audit['support_voxels']
    assert not audit['unknown_used_as_negative']


def test_resource_domain_occupancy_does_not_replace_full_inference_denominator():
    probability, meta, geology = data()
    geology[1] = False
    row, _ = calculate_resource_summary(probability, meta, geology,
                                         np.full_like(probability, .02), density_t_m3=2.5)
    assert row['resource_domain_voxels'] == 6
    assert row['resource_domain_volume_m3'] == 6000
    assert row['resource_domain_fraction'] == pytest.approx(2 / 6)
    assert row['space_fraction'] == pytest.approx(2 / 12)


def test_shrinking_domain_cannot_increase_fixed_field_metal():
    probability, meta, geology = data()
    grade = np.full_like(probability, .02)
    full, _ = calculate_resource_summary(probability, meta, geology, grade, density_t_m3=2.5)
    geology[0, 0, 0] = False
    smaller, _ = calculate_resource_summary(probability, meta, geology, grade, density_t_m3=2.5)
    assert smaller['orebody_volume_m3'] < full['orebody_volume_m3']
    assert smaller['contained_metal_t'] < full['contained_metal_t']


def test_depth_colorbar_has_dedicated_nonoverlapping_bottom_axis(tmp_path):
    probability, meta, _ = data()
    plot_depth_slices(meta['x_coords'], meta['y_coords'], meta['z_coords'], probability,
                      input_order='DHW', voxel_meta=meta, threshold=.5, save_dir=str(tmp_path))
    audit = json.loads((tmp_path / 'depth_slices_audit.json').read_text('utf-8'))
    assert audit['colorbar_layout'] == 'dedicated_bottom_axis_outside_panels'
    bounds = audit['colorbar_bounds_figure_fraction']
    assert bounds[1] + bounds[3] < .16
