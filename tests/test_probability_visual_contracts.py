import importlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

prospect_mapper_module = importlib.import_module(
    'ACAWLR.visual.prospect_mapper')
voxel_diagnostics_module = importlib.import_module(
    'ACAWLR.voxel_diagnostics')

from ACAWLR.visual.grade_viz import (
    build_shared_grade_norm,
    plot_observed_grade_intersections_3d,
    plot_orebody_grade_3d,
)
from ACAWLR.visual.prospect_mapper import (
    plot_2d_prospect_slice,
    plot_component_id_map,
    plot_mineralized_voxel_3d,
    plot_orebody_isosurface,
)
from ACAWLR.voxel_prediction_visualization import (
    _orebody_mask_audit,
    _build_exploratory_projection_domains,
    _expanded_exploratory_geometry_mask,
    _formal_orebody_geometry_mask,
)


def test_orebody_mask_audit_reports_support_and_vertical_structure():
    probability = np.full((3, 2, 2), 0.8, dtype=np.float32)
    probability[2] = 0.1
    inference = np.ones_like(probability, dtype=bool)
    inference[:, 1, 1] = False
    support = np.zeros_like(inference)
    support[0, 0, 0] = True
    distance = np.full_like(probability, 300.0)
    distance[0, 0, 0] = 50.0
    meta = {'inference_domain_mask': inference, 'valid_mask': support,
            'distance_to_nearest_hole_m': distance}
    geometry = _formal_orebody_geometry_mask(meta, probability)
    audit = _orebody_mask_audit(probability, geometry, meta, (0.6,))
    assert audit['geometry_voxels'] == 9
    assert audit['candidate_by_threshold']['0.6'] == {
        'voxels': 6, 'nonempty_layers': 2, 'within_valid_mask': 1,
        'outside_valid_mask': 5, 'within_3d_hole_distance_250m': 1,
        'within_3d_hole_distance_500m': 6}
from ACAWLR.voxel_diagnostics import (
    build_exploratory_envelope_components,
    valid_projection,
)
from ACAWLR.visual.metrics_viz import (
    plot_roc_pr_curve,
    plot_threshold_analysis,
)


def _synthetic_grade_inputs():
    probability = np.linspace(0, 1, 48, dtype=np.float32).reshape(3, 4, 4)
    valid = np.ones_like(probability, dtype=bool)
    valid[:, 0, 0] = False
    grade = np.linspace(0.001, 0.05, 48, dtype=np.float32).reshape(3, 4, 4)
    meta = {
        'valid_mask': valid,
        'x_coords': np.arange(4, dtype=float),
        'y_coords': np.arange(4, dtype=float),
        'z_coords': np.arange(3, dtype=float),
        'origin': (0.0, 0.0, 0.0),
        'spacing': (1.0, 1.0, 1.0),
    }
    grade_result = {
        'conditional_grade_pct': grade,
        'expected_grade_pct': probability * grade,
        'grade_std_pct': grade * 0.1,
    }
    return probability, grade_result, meta


def _classified_holes():
    return pd.DataFrame([
        {'x': 0.0, 'y': 0.5, 'hole_class': '工业'},
        {'x': 1.0, 'y': 1.5, 'hole_class': '矿化'},
        {'x': 2.0, 'y': 2.5, 'hole_class': '异常'},
        {'x': 3.0, 'y': 3.0, 'hole_class': '无矿化'},
    ])


def test_metric_plots_accept_full_metric_arrays_and_frozen_threshold(tmp_path):
    y_true = np.array([0, 1, 0, 1], dtype=np.int8)
    y_pred = np.array([0.1, 0.8, 0.3, 0.7], dtype=np.float32)
    plot_roc_pr_curve(
        y_true[:2], y_pred[:2], save_dir=str(tmp_path), prefix='voxel_',
        metric_y_true=y_true, metric_y_pred=y_pred)
    plot_threshold_analysis(
        y_true, y_pred, save_dir=str(tmp_path), prefix='voxel_',
        frozen_threshold=0.65)
    assert (tmp_path / 'voxel_roc_pr_curve.png').exists()
    assert (tmp_path / 'voxel_threshold_analysis.png').exists()


    grid = np.arange(4, dtype=float)
    probability = np.array([
        [0.0, 0.2, 0.6, 0.8],
        [0.0, 0.3, 0.7, 0.9],
        [0.0, 0.4, 0.5, 0.7],
        [0.0, 0.1, 0.2, 0.3],
    ], dtype=np.float32)
    valid = np.ones_like(probability, dtype=bool)
    valid[:, 0] = False
    path = tmp_path / 'prospect.png'
    plot_2d_prospect_slice(
        grid, grid, probability, valid_mask_2d=valid,
        show_colorbar=True, save_path=str(path))
    assert path.exists() and path.stat().st_size > 0


def test_2d_probability_map_draws_all_sheet9_classes(tmp_path):
    grid = np.arange(4, dtype=float)
    probability = np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4)
    path = tmp_path / 'classified.png'
    plot_2d_prospect_slice(
        grid, grid, probability, train_points=_classified_holes(),
        show_colorbar=True, save_path=str(path))
    assert path.exists() and path.stat().st_size > 0


def test_grade_3d_orebody_and_observed_share_layout_contract():
    probability, grade_result, meta = _synthetic_grade_inputs()
    mask = probability >= 0.6
    support = np.zeros_like(probability, dtype=bool)
    support[:, 1, 1] = True
    envelopes = {'components': {0.60: {'mask': mask}}}
    norm = build_shared_grade_norm(grade_result, envelopes, None)
    predicted = plot_orebody_grade_3d(
        probability, meta, body_mask=mask,
        grade_result=grade_result, grade_support_mask=support, norm=norm)
    measured = plot_observed_grade_intersections_3d(
        None, meta, norm)
    assert predicted is not None
    p_layout = predicted._acawlr_grade_layout
    m_layout = measured._acawlr_grade_layout
    assert p_layout['norm'] == m_layout['norm']
    assert abs(p_layout['z_axis_pixels'] - p_layout['colorbar_pixels']) < 1.0
    assert abs(m_layout['z_axis_pixels'] - m_layout['colorbar_pixels']) < 1.0
    # The orebody is one closed mesh; no probability-envelope contours or legends.
    assert len(predicted.axes[0].collections) >= 1
    assert not predicted.legends
    plt.close(predicted)
    plt.close(measured)


def test_grade_3d_builds_automatic_nonnegative_norm():
    probability, grade_result, meta = _synthetic_grade_inputs()
    body_mask = probability >= 0.6
    support = np.zeros_like(probability, dtype=bool)
    support[:, 1, 1] = True
    figure = plot_orebody_grade_3d(
        probability, meta, body_mask=body_mask,
        grade_result=grade_result, grade_support_mask=support)
    assert figure is not None
    norm = figure._acawlr_grade_layout['norm']
    assert norm[0] >= 0.0
    assert norm[1] > norm[0]
    plt.close(figure)


def test_2d_probability_map_rejects_bad_mask(tmp_path):
    grid = np.arange(3, dtype=float)
    probability = np.zeros((3, 3), dtype=np.float32)
    try:
        plot_2d_prospect_slice(
            grid, grid, probability, valid_mask_2d=np.ones((2, 2), dtype=bool),
            save_path=str(tmp_path / 'bad.png'))
    except ValueError as exc:
        assert 'valid_mask_2d shape' in str(exc)
    else:
        raise AssertionError('bad display mask should fail closed')


def test_component_id_map_handles_zero_components(tmp_path):
    grid_x = np.arange(3, dtype=float)
    grid_y = np.arange(3, dtype=float)
    component_id = np.zeros((3, 3), dtype=np.int32)
    valid_mask = np.ones((3, 3), dtype=bool)
    valid_mask[0, 0] = False
    path = tmp_path / 'zero_components.png'
    fig = plot_component_id_map(
        grid_x, grid_y, component_id, valid_mask,
        title='Zero components diagnostic',
        save_path=str(path))
    assert path.exists() and path.stat().st_size > 0
    plt.close(fig)
def test_component_id_map_renders_positive_components(tmp_path):
    grid_x = np.arange(4, dtype=float)
    grid_y = np.arange(4, dtype=float)
    component_id = np.array([
        [0, 1, 1, 0],
        [0, 1, 2, 2],
        [0, 0, 2, 2],
        [0, 0, 0, 3],
    ], dtype=np.int32)
    valid_mask = np.ones((4, 4), dtype=bool)
    valid_mask[0, 0] = False
    path = tmp_path / 'three_components.png'
    fig = plot_component_id_map(
        grid_x, grid_y, component_id, valid_mask,
        title='Three components',
        save_path=str(path))
    assert path.exists() and path.stat().st_size > 0
    plt.close(fig)


def test_isosurface_reports_only_levels_in_raw_range(tmp_path):
    volume = np.linspace(0.0, 0.7, 64, dtype=np.float32).reshape(4, 4, 4)
    meta = {
        'x_coords': np.arange(4, dtype=float),
        'y_coords': np.arange(4, dtype=float),
        'z_coords': np.arange(4, dtype=float),
        'z_axis_mode': 'absolute_elevation',
        'spacing': (1.0, 1.0, 1.0),
    }
    details = plot_orebody_isosurface(
        volume, voxel_meta=meta, levels=(0.2, 0.8),
        production_threshold=0.2,
        component_config={'min_component_voxels': 1},
        save_path=str(tmp_path / 'isosurface.png'), return_details=True)
    assert details['status'] == 'generated'
    assert details['rendered_levels'] == [0.2]
    assert (tmp_path / 'isosurface.png').exists()


def test_exploratory_isosurfaces_use_probability_levels(tmp_path):
    volume = np.linspace(0.0, 1.0, 8 * 8 * 8,
                         dtype=np.float32).reshape(8, 8, 8)
    meta = {
        'x_coords': np.arange(8, dtype=float),
        'y_coords': np.arange(8, dtype=float),
        'z_coords': np.arange(8, dtype=float),
        'spacing': (1.0, 1.0, 1.0),
    }
    details = plot_orebody_isosurface(
        volume, voxel_meta=meta, levels=(0.6, 0.7, 0.8),
        geometry_mask=np.ones_like(volume, dtype=bool), envelope_mode=True,
        component_config={
            'min_component_voxels': 1,
            'gaussian_sigma_voxels': 0.0,
        }, save_path=str(tmp_path / 'probability_levels.png'),
        return_details=True)

    assert details['status'] == 'generated'
    assert details['rendered_levels'] == [0.6, 0.7, 0.8]
    assert details['level_semantics'] == 'probability_isosurface'
    assert details['marching_cubes_level_by_threshold'] == {
        '0.6': 0.6, '0.7': 0.7, '0.8': 0.8,
    }


def test_isosurface_empty_mask_is_skipped_without_file(tmp_path):
    volume = np.ones((4, 4, 4), dtype=np.float32) * 0.8
    meta = {
        'x_coords': np.arange(4, dtype=float),
        'y_coords': np.arange(4, dtype=float),
        'z_coords': np.arange(4, dtype=float),
        'spacing': (1.0, 1.0, 1.0),
    }
    path = tmp_path / 'empty.png'
    details = plot_orebody_isosurface(
        volume, voxel_meta=meta, geometry_mask=np.zeros_like(volume, dtype=bool),
        production_threshold=0.6, save_path=str(path), return_details=True)
    assert details['status'] == 'skipped'
    assert details['reason'] == 'no_retained_production_components'
    assert not path.exists()


def test_isosurface_ignores_legacy_valid_mask_for_geometry(tmp_path):
    volume = np.ones((4, 4, 4), dtype=np.float32) * 0.8
    meta = {
        'x_coords': np.arange(4, dtype=float),
        'y_coords': np.arange(4, dtype=float),
        'z_coords': np.arange(4, dtype=float),
        'spacing': (1.0, 1.0, 1.0),
    }
    details = plot_orebody_isosurface(
        volume, voxel_meta=meta, valid_mask=np.zeros_like(volume, dtype=bool),
        production_threshold=0.6,
        component_config={'min_component_voxels': 1},
        save_path=str(tmp_path / 'unclipped.png'), return_details=True)
    assert details['status'] == 'generated'
    assert details['valid_mask_ignored']


def test_formal_geometry_mask_ignores_observed_labels():
    probability = np.full((2, 3, 4), 0.8, dtype=np.float32)
    meta = {
        'target_raw': np.zeros_like(probability, dtype=np.uint8),
        'classification_observation_mask': np.zeros_like(probability, dtype=bool),
    }
    mask, details = _formal_orebody_geometry_mask(
        meta, probability, return_details=True)
    assert mask.all()
    assert details['uses_targets'] is False
    assert details['uses_observed_support'] is False
    assert 'target_raw' not in details['mask_components']
    assert 'classification_observation_mask' not in details['mask_components']


def test_exploratory_shell_does_not_use_valid_mask_as_geometry_clip():
    probability = np.full((12, 12, 12), 0.9, dtype=np.float32)
    support = np.zeros_like(probability, dtype=bool)
    support[3:8, 3:8, 3:8] = True
    meta = {
        'inference_domain_mask': np.ones_like(support),
        'valid_mask': support,
        'target_raw': np.ones_like(probability),
    }
    geometry, details = _formal_orebody_geometry_mask(
        meta, probability, return_details=True)
    shells = build_exploratory_envelope_components(
        probability, (1, 1, 1), thresholds=(0.6, 0.8),
        geometry_mask=geometry, min_component_voxels=100,
        gaussian_sigma_voxels=0.5)

    assert details['mask_voxels'] == probability.size
    assert shells[0.6]['n_retained_components'] == 1
    assert shells[0.8]['n_retained_components'] == 1
    assert shells[0.6]['candidate_mask'].all()
    assert shells[0.8]['candidate_mask'].all()
    assert shells[0.6]['field_source'] == 'normalized_smoothed_probability'


def test_exploratory_geometry_and_projection_share_30_percent_orebody():
    probability = np.full((3, 15, 15), 0.8, dtype=np.float32)
    formal = np.zeros_like(probability, dtype=bool)
    formal[:, 7, 7] = True
    domain = np.ones_like(formal)
    domain[:, :, 0] = False
    render, projected, details = _expanded_exploratory_geometry_mask(
        probability, formal, domain, (10, 10, 5),
        min_component_voxels=1)

    assert details['coverage_target_met'] is True
    assert details['coverage_achieved_fraction_xy'] >= 0.30
    assert details['buffer_radius_m'] == 0
    assert np.array_equal(projected.any(axis=0), render.any(axis=0))
    assert np.array_equal(render, domain)
    assert not render[:, :, 0].any()
    projection = valid_projection(probability, projected, 'valid_max')
    assert np.array_equal(np.isfinite(projection), projected.any(axis=0))
    assert np.isfinite(projection).sum() / domain.any(axis=0).sum() >= 0.30


def test_exploratory_geometry_does_not_invent_30_percent_without_predictions():
    probability = np.zeros((3, 15, 15), dtype=np.float32)
    probability[:, 7, 7] = 0.9
    formal = np.zeros_like(probability, dtype=bool)
    formal[:, 7, 7] = True
    render, projected, details = _expanded_exploratory_geometry_mask(
        probability, formal, np.ones_like(formal), (10, 10, 5),
        min_component_voxels=1)

    assert details['coverage_target_met'] is True
    assert details['buffer_radius_m'] == 0
    assert projected.any(axis=0).sum() == formal.shape[1] * formal.shape[2]
    assert projected[0, 0, 0]
    assert render[1, 7, 7]


def test_exploratory_high_probability_shell_stays_inside_lower_shell():
    probability = np.full((12, 12, 12), 0.2, dtype=np.float32)
    probability[2:10, 2:10, 2:10] = 0.65
    probability[3:9, 3:9, 3:9] = 0.75
    probability[4:8, 4:8, 4:8] = 0.9
    shells = build_exploratory_envelope_components(
        probability, (1, 1, 1), thresholds=(0.6, 0.7, 0.8),
        min_component_voxels=1, gaussian_sigma_voxels=0.5)

    for lower, higher in ((0.6, 0.7), (0.7, 0.8)):
        assert shells[higher]['closed_mask'].any()
        assert not (shells[higher]['closed_mask'] &
                    ~shells[lower]['closed_mask']).any()
        assert np.all(shells[higher]['smoothed_field'] <=
                      shells[lower]['smoothed_field'] + 1e-6)


def test_exploratory_projection_domain_variants_use_explicit_masks():
    probability = np.ones((2, 3, 4), dtype=np.float32)
    support = np.zeros_like(probability, dtype=bool)
    support[:, 1, 1] = True
    inference = np.ones_like(support)
    distance = np.full(probability.shape, 600.0, dtype=np.float32)
    distance[:, 1, 2] = 400.0
    meta = {
        'valid_mask': support,
        'inference_domain_mask': inference,
        'distance_to_nearest_hole_m': distance,
        'distance_to_nearest_hole_available': True,
    }

    domains, details = _build_exploratory_projection_domains(meta, probability)

    assert domains['real_domain'].sum() == 2
    assert domains['inference_within_500m'].sum() == 2
    assert domains['inference_domain'].sum() == 24
    assert details['support_subset_inference']
    assert details['domains']['inference_domain']['added_vs_real_voxels'] == 22
    assert details['mask_version'] == 'projection_mask_v2'
    assert details['distance_curve'][3]['voxels'] == 2
    assert details['domains']['inference_within_500m']['xy_cells'] == 1
    assert details['distance_limit_m'] == 500.0


def test_exploratory_500m_domain_is_empty_if_distance_is_unavailable():
    probability = np.ones((2, 2, 2), dtype=np.float32)
    meta = {
        'valid_mask': np.ones_like(probability, dtype=bool),
        'inference_domain_mask': np.ones_like(probability, dtype=bool),
        'distance_to_nearest_hole_m': np.zeros_like(probability),
        'distance_to_nearest_hole_available': False,
    }

    domains, details = _build_exploratory_projection_domains(meta, probability)

    assert not domains['inference_within_500m'].any()
    assert details['distance_available'] is False


def test_exploratory_empty_three_dimensional_and_projection_still_save(monkeypatch):
    saved = []
    monkeypatch.setattr(plt.Figure, 'savefig',
                        lambda self, path, **kwargs: saved.append(str(path)))
    probability = np.zeros((3, 5, 5), dtype=np.float32)
    formal = np.ones_like(probability, dtype=bool)
    render, projected, coverage = _expanded_exploratory_geometry_mask(
        probability, formal, formal, (1, 1, 1))
    meta = {
        'x_coords': np.arange(5), 'y_coords': np.arange(5),
        'z_coords': np.arange(3), 'spacing': (1, 1, 1),
    }
    image = plot_orebody_isosurface(
        probability, voxel_meta=meta, geometry_mask=render,
        levels=(0.6, 0.7, 0.8), envelope_mode=True, render_empty=True,
        save_path='empty_orebody.png', return_details=True)
    projection = valid_projection(probability, projected, 'valid_max')
    figure = plot_2d_prospect_slice(
        meta['x_coords'], meta['y_coords'], projection,
        valid_mask_2d=np.isfinite(projection), save_path='empty_projection.png')

    assert coverage['coverage_target_met']
    assert image['status'] == 'generated'
    assert image['reason'] == 'no_candidate_probability'
    assert image['skipped_level_reasons'] == {
        '0.6': 'no_candidate_probability',
        '0.7': 'no_candidate_probability',
        '0.8': 'no_candidate_probability',
    }
    assert image['rendered_levels'] == []
    assert np.isfinite(projection).all()
    assert saved == ['empty_orebody.png', 'empty_projection.png']
    plt.close(figure)


def test_exploratory_surface_uses_closed_smoothed_domain(monkeypatch, tmp_path):
    captured = []
    probability = np.full((4, 4, 4), 0.2, dtype=np.float32)
    probability[1:3, 1:3, 1:3] = 0.9
    closed = np.zeros_like(probability, dtype=bool)
    closed[1:3, 1:3, 1:3] = True
    smoothed = np.full_like(probability, 0.05)
    smoothed[1:3, 1:3, 1:3] = 0.85
    payload = {
        level: {
            'closed_mask': closed,
            'smoothed_field': smoothed,
            'component_table': pd.DataFrame(),
            'n_candidate_components': 1,
            'n_retained_components': 1,
            'connectivity': 26,
            'close_iterations': 1,
            'gaussian_sigma_voxels': (0.5, 0.5, 0.5),
            'field_source': 'normalized_smoothed_probability',
            'mask_source': 'exploratory_domain_and_finite_probability',
            'uses_targets': False,
            'uses_observed_support': False,
        }
        for level in (0.6, 0.7, 0.8)
    }

    def fake_components(*args, **kwargs):
        return payload

    def fake_marching_cubes(surface, level):
        captured.append(np.asarray(surface).copy())
        vertices = np.array([[1., 1., 1.], [1., 1., 2.], [1., 2., 1.]])
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        return vertices, faces, np.empty_like(vertices), np.empty(3)

    monkeypatch.setattr(
        voxel_diagnostics_module, 'build_exploratory_envelope_components',
        fake_components)
    import skimage.measure
    monkeypatch.setattr(skimage.measure, 'marching_cubes', fake_marching_cubes)

    details = prospect_mapper_module.plot_orebody_isosurface(
        probability,
        voxel_meta={
            'x_coords': np.arange(4, dtype=float),
            'y_coords': np.arange(4, dtype=float),
            'z_coords': np.arange(4, dtype=float),
            'spacing': (1.0, 1.0, 1.0),
        },
        geometry_mask=np.ones_like(probability, dtype=bool),
        levels=(0.6, 0.7, 0.8), envelope_mode=True,
        component_config={'min_component_voxels': 1},
        save_path=str(tmp_path / 'closed_smoothed.png'),
        return_details=True)

    expected = np.pad(np.where(closed, smoothed, 0.0), 1, constant_values=0.0)
    assert len(captured) == 3
    assert np.array_equal(captured[0], expected)
    assert details['render_field_source'] == (
        'closed_domain_normalized_smoothed_probability')
    assert details['render_mask_voxels_by_level']['0.6'] == int(closed.sum())


def test_binary_red_white_ignores_threshold_and_displays_all_positive_voxels(
        tmp_path, monkeypatch):
    captured = {}
    from mpl_toolkits.mplot3d.axes3d import Axes3D

    original_voxels = Axes3D.voxels

    def capture_voxels(self, filled, *args, **kwargs):
        captured['filled'] = np.asarray(filled).copy()
        return original_voxels(self, filled, *args, **kwargs)

    monkeypatch.setattr(Axes3D, 'voxels', capture_voxels)
    volume = np.array([[[1, 0], [0, 1]]], dtype=np.uint8)
    path = tmp_path / 'binary_red_white.png'
    plot_mineralized_voxel_3d(
        volume, threshold=0.99, step=1, save_path=str(path))
    assert path.exists()
    assert np.array_equal(captured['filled'], volume.astype(bool).transpose(2, 1, 0))


def test_display_smoothing_preserves_raw_input_and_reduces_checkerboard(tmp_path):
    grid_x = np.arange(8, dtype=float)
    grid_y = np.arange(8, dtype=float)
    raw = np.where((np.indices((8, 8)).sum(axis=0) % 2) == 0, 0.2, 0.8)
    original = raw.copy()
    plot_2d_prospect_slice(
        grid_x, grid_y, raw,
        save_path=str(tmp_path / 'smoothed.png'), smooth_sigma=0.75)
    assert np.array_equal(raw, original)
    assert (tmp_path / 'smoothed.png').exists()


    volume = np.zeros((3, 4, 4), dtype=np.float32)
    meta = {
        'x_coords': np.arange(4, dtype=float),
        'y_coords': np.arange(4, dtype=float),
        'z_coords': np.arange(4, dtype=float),
    }
    with pytest.raises(ValueError, match='z_coords length'):
        plot_orebody_isosurface(
            volume, voxel_meta=meta,
            save_path=str(tmp_path / 'bad.png'), return_details=True)


def test_governed_envelope_tapers_by_hole_distance_and_drops_small_bodies(tmp_path):
    from ACAWLR.voxel_diagnostics import build_governed_envelope_field
    probability = np.full((10, 20, 20), 0.1, dtype=np.float32)
    probability[3:7, 4:12, 4:12] = 0.95      # large body near holes
    probability[4:6, 16:18, 16:18] = 0.95    # small isolated body
    distance = np.zeros_like(probability)
    distance[:, :, 14:] = 1000.0             # far from any hole
    governed = build_governed_envelope_field(
        probability, (25.0, 25.0, 5.0), distance,
        support_radius_m=250.0, taper_m=100.0, sigma_xy_m=25.0,
        sigma_z_m=5.0, seed_level=0.7, min_component_voxels=20,
        min_xy_extent_m=100.0)
    field = governed['render_field']
    assert governed['uses_targets'] is False
    assert governed['n_retained_components'] == 1
    assert (field[:, :, 14:] == 0).all()
    assert field[4:6, 6:10, 6:10].max() >= 0.8
    assert governed['kept_mask'][:, :, :14].any()

    meta = {
        'x_coords': np.arange(20) * 25.0, 'y_coords': np.arange(20) * 25.0,
        'z_coords': np.arange(10) * 5.0, 'spacing': (25.0, 25.0, 5.0),
        'distance_to_nearest_hole_m': distance,
    }
    details = plot_orebody_isosurface(
        probability, voxel_meta=meta, levels=(0.6, 0.7, 0.8),
        geometry_mask=np.ones_like(probability, dtype=bool), envelope_mode=True,
        component_config={'min_component_voxels': 1, 'governance': {
            'sigma_xy_m': 25.0, 'min_component_voxels': 20}},
        save_path=str(tmp_path / 'governed.png'), return_details=True)
    assert details['status'] == 'generated'
    assert details['render_field_source'] == (
        'hole_distance_tapered_metre_smoothed_governed_probability')
    assert details['governed_n_retained_components'] == 1
