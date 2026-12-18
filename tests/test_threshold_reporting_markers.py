import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ACAWLR.hole_classification import attach_hole_classes, build_classified_holes
from ACAWLR.visual.hole_markers import draw_classified_holes_2d, prepare_classified_holes
from ACAWLR.visual.threshold_reporting import (
    select_report_threshold, threshold_comparison, threshold_scan, voxel_sample_audit)


@pytest.mark.parametrize('result', [
    {}, {'validation_threshold': .7, 'validation_support': {'ok': True}},
    {'threshold_info': {'calibration_allowed': False, 'validation_value': .7,
                        'validation_source': 'validation_f1', 'selection_score': .8}},
    {'threshold_info': {'calibration_allowed': True, 'validation_value': .7,
                        'validation_source': 'production_fallback', 'selection_score': .8}},
    {'threshold_info': {'calibration_allowed': True, 'validation_value': float('nan'),
                        'validation_source': 'validation_f1', 'selection_score': .8}},
    {'threshold_info': {'calibration_allowed': True, 'validation_value': .7,
                        'validation_source': 'validation_f1', 'selection_score': None}},
])
def test_no_automatic_training_sample_threshold_fallback(result):
    assert select_report_threshold(result, .3) == (.3, 'production_threshold')


def test_valid_validation_calibration_is_respected():
    result = {'threshold_info': {'calibration_allowed': True, 'validation_value': .47,
                                'validation_source': 'validation_f1', 'selection_score': .6}}
    assert select_report_threshold(result, .3) == (.47, 'validation_f1')


def test_user_configured_report_threshold_overrides_diagnostic_calibration():
    assert select_report_threshold({}, .3, .6) == (.6, 'configured_report_frozen')
    with pytest.raises(ValueError):
        select_report_threshold({}, .3, float('nan'))


def test_confusion_and_distribution_count_same_samples_and_show_report_threshold(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from ACAWLR.visual.metrics_viz import plot_confusion_matrix, plot_prediction_distribution

    targets = np.array([0, 1, 0, 1])
    probabilities = np.array([.2, .8, .7, .5])
    figures = []
    monkeypatch.setattr(Figure, 'savefig', lambda figure, *args, **kwargs: figures.append(figure))
    matrix = plot_confusion_matrix(targets, probabilities, threshold=.6,
        prefix='voxel_', save_dir=str(tmp_path), sample_split='train')
    np.testing.assert_array_equal(matrix, [[1, 1], [1, 1]])
    plot_prediction_distribution(targets, probabilities, frozen_threshold=.6,
        prefix='voxel_', save_dir=str(tmp_path), sample_split='train')
    histogram = figures[1].axes[0]
    assert sum(patch.get_height() for container in histogram.containers
               for patch in container.patches) == matrix.sum() == 4
    frozen_line = next(line for line in histogram.lines if '冻结阈值' in line.get_label())
    np.testing.assert_allclose(frozen_line.get_xdata(), [.6, .6])
    for figure in figures:
        assert 'n=4' in figure.axes[0].get_title()
        assert 'split=train' in figure.axes[0].get_title()


@pytest.mark.parametrize('targets, probabilities', [([0, 1], [.8]), ([0, np.nan], [.1, .9]),
                                                   ([0, 2], [.1, .9]), ([0, 1], [.1, 1.2])])
def test_binary_plots_reject_ambiguous_sample_counts(targets, probabilities):
    from ACAWLR.visual.threshold_reporting import binary_plot_samples

    with pytest.raises(ValueError):
        binary_plot_samples(targets, probabilities)


def test_voxel_sample_audit_does_not_count_unobserved_zeros_as_negatives():
    targets = np.array([1, 0, 0, 0, 0]).reshape(1, 1, 5)
    probabilities = np.full(targets.shape, .7)
    observed = np.array([1, 1, 1, 0, 0], dtype=bool).reshape(targets.shape)
    support = np.array([1, 1, 0, 1, 1], dtype=bool).reshape(targets.shape)
    meta = dict(classification_observation_mask=observed, valid_mask=support,
                observation_hole_index=np.array([0, 0, 1, -1, -1]).reshape(targets.shape))
    audit = voxel_sample_audit(targets, probabilities, meta, observed & support)
    assert audit['total_grid_voxels'] == 5
    assert audit['evaluation_voxels'] == 2
    assert audit['evaluation_positive_voxels'] == audit['evaluation_negative_voxels'] == 1
    assert audit['observed_outside_support'] == audit['excluded_observed_voxels'] == 1
    assert audit['unobserved_voxels_not_assumed_negative'] == 2


def test_excel_roundtrip_retains_explicit_evaluation_and_support_masks(tmp_path):
    from ACAWLR.geo_modeling.voxel_grid import write_voxel_excel, load_area_volume_from_excel
    from ACAWLR.voxel_prediction_support import build_classification_evaluation_mask

    probability = np.full((2, 2, 2), .7)
    observed = np.zeros(probability.shape, dtype=bool)
    observed[0, 0, 0] = True
    observed[1, 1, 1] = True
    support = np.ones_like(observed)
    support[1, 1, 1] = False
    meta = dict(x_coords=np.arange(2), y_coords=np.arange(2), z_coords=np.arange(2),
                valid_mask=np.ones_like(observed), inference_support_mask=support,
                classification_eval_mask=observed, target_raw_any_overlap=observed.astype(int))
    path = tmp_path / 'voxel.xlsx'
    write_voxel_excel(path, probability, meta, 1)
    volume = load_area_volume_from_excel(1, path)
    mask, _ = build_classification_evaluation_mask(
        volume['target_raw_any_overlap'], volume['voxel_meta'], split_name='train')
    np.testing.assert_array_equal(mask, observed & support)
    audit = voxel_sample_audit(volume['target_raw_any_overlap'], volume['probability_raw'],
                               volume['voxel_meta'], mask)
    assert audit['evaluation_voxels'] == 1
    assert audit['observed_voxels'] == 2


def test_depth_slices_select_populated_depths_not_empty_grid_extremes(tmp_path, monkeypatch):
    import json
    from matplotlib.figure import Figure
    from ACAWLR.visual.prospect_mapper import plot_depth_slices

    probability = np.full((20, 3, 3), np.nan)
    probability[7:12, :, :] = .8
    captured = []
    monkeypatch.setattr(Figure, 'savefig', lambda figure, *args, **kwargs: captured.append(figure))
    plot_depth_slices(np.arange(3), np.arange(3), np.arange(20), probability,
                      input_order='DHW', threshold=.6, save_dir=str(tmp_path))
    audit = json.loads((tmp_path / 'depth_slices_audit.json').read_text(encoding='utf-8'))
    assert len(audit['selected']) == 4
    assert all(7 <= row['index'] < 12 and row['threshold_voxels'] == 9 for row in audit['selected'])
    assert audit['threshold_voxel_count'] == 45
    assert all(not np.ma.getmaskarray(axis.collections[0].get_array()).all()
               for axis in captured[0].axes[:4])


def test_depth_slices_never_promote_low_probability_when_no_threshold_voxels(tmp_path):
    import json
    from ACAWLR.visual.prospect_mapper import plot_depth_slices

    probability = np.full((4, 3, 3), .4)
    original = probability.copy()
    plot_depth_slices(np.arange(3), np.arange(3), np.arange(4), probability,
                      input_order='DHW', threshold=.6, save_dir=str(tmp_path))
    audit = json.loads((tmp_path / 'depth_slices_audit.json').read_text(encoding='utf-8'))
    assert audit['no_threshold_voxels']
    assert audit['threshold_voxel_count'] == 0
    np.testing.assert_array_equal(probability, original)


def test_slice_selection_avoids_single_voxel_depth_tails():
    from ACAWLR.visual.prospect_mapper import _select_depth_slice_indices

    weights = np.array([1, 1, 100, 100, 100, 100, 1, 1])
    selected = _select_depth_slice_indices(len(weights), n_slices=4,
        occupied_indices=np.arange(len(weights)), area_weights=weights,
        max_area_idx=3, has_area=True)
    assert len(set(selected)) == 4
    assert all(2 <= index <= 5 for index in selected)
    assert selected[2] == 3


def test_scan_is_diagnostic_and_reports_false_negative_tradeoff():
    targets = np.array([0, 0, 0, 1, 1])
    probabilities = np.array([.1, .35, .4, .38, .8])
    before = probabilities.copy()
    comparison = threshold_comparison(targets, probabilities, .3)
    assert comparison['report']['threshold'] == .3
    assert comparison['sample_best_f1']['f1'] >= comparison['report']['f1']
    assert comparison['diagnostic_only']
    assert not comparison['changes_production_threshold']
    np.testing.assert_array_equal(probabilities, before)
    assert len(threshold_scan(targets, probabilities)) == 99


def test_scanner_and_best_threshold_use_same_tie_policy():
    from ACAWLR.visual.metrics_viz import compute_best_threshold

    targets, probabilities = np.zeros(3), np.array([.1, .2, .3])
    threshold, score = compute_best_threshold(targets, probabilities)
    comparison = threshold_comparison(targets, probabilities, .3)
    assert threshold == comparison['sample_best_f1']['threshold']
    assert score == comparison['sample_best_f1']['f1'] == 0


def test_class_join_is_area_qualified_and_preserves_coordinates():
    points = pd.DataFrame({'hole_id': [' ZK1 ', 'zk1', 'missing'], 'mining_area': [1, 2, 2],
                           'x': [10., 20., 30.], 'y': [40., 50., 60.]})
    classes = pd.DataFrame({'hole_id': ['zk1', 'ZK1'], 'mining_area': [1, 2],
                            'hole_class': ['矿化', '异常'], 'x': [999, 999], 'y': [999, 999]})
    original = points.copy(deep=True)
    joined = attach_hole_classes(points, classes)
    assert joined['hole_class'].tolist() == ['矿化', '异常', '未分类']
    pd.testing.assert_frame_equal(joined[points.columns], original)
    pd.testing.assert_frame_equal(points, original)


def test_same_hole_name_in_distinct_areas_is_not_dropped():
    points = pd.DataFrame({'hole_id': ['zk1', 'zk1'], 'mining_area': [1, 2],
                           'x': [10., 20.], 'y': [40., 50.]})
    classes = pd.DataFrame({'钻孔名': ['zk1'], 'hole_class': ['无矿化']})
    assert len(build_classified_holes(points, classes)) == 2


def test_all_classes_render_even_without_finite_prediction():
    points = pd.DataFrame({'x': [0, 1, 2, 3], 'y': [1, 1, 1, 1],
                           'hole_class': ['矿化', '异常', '无矿化', None],
                           'probability': [np.nan] * 4})
    figure, axis = plt.subplots()
    try:
        handles = draw_classified_holes_2d(axis, points)
        assert sum(len(collection.get_offsets()) for collection in axis.collections) == 4
        assert len(handles) == 4
        assert prepare_classified_holes(points)['hole_class'].iloc[-1] == '未分类'
    finally:
        plt.close(figure)


def test_uranium_spatial_panels_include_classes_and_outlying_holes(tmp_path, monkeypatch):
    from ACAWLR.visual import uranium_viz

    grid = np.linspace(.1, .9, 25).reshape(5, 5)
    coords = np.arange(5, dtype=float) * 50
    points = pd.DataFrame({'x': [-100., 300., 100.], 'y': [100., 300., 100.],
                           'hole_class': ['矿化', '异常', '无矿化']})
    draw_original = uranium_viz.draw_classified_holes_2d
    spatial_axes = []

    def capture(axis, *args, **kwargs):
        handles = draw_original(axis, *args, **kwargs)
        spatial_axes.append(axis)
        return handles

    monkeypatch.setattr(uranium_viz, 'draw_classified_holes_2d', capture)
    audit = uranium_viz.write_uranium_comparison(
        1, grid, coords, coords, {'grid': grid, 'grid_x': coords, 'grid_y': coords},
        tmp_path, {'method': 'masked_Z_max'}, borehole_table=points)
    assert len(spatial_axes) == 4
    for axis in spatial_axes:
        assert axis.get_xlim()[0] < -100
        assert axis.get_ylim()[1] > 300
    assert not audit['borehole_markers']['changes_model_values']
    np.testing.assert_array_equal(grid, np.linspace(.1, .9, 25).reshape(5, 5))
