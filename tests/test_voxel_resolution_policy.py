import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ACAWLR.cli_utils import configure_windows_utf8
from ACAWLR.visual.orebody_3d_viz import (
    _add_equal_colorbar,
    plot_orebody_pointcloud_box,
)
from ACAWLR.voxel_prediction import (
    AREA_MINERALIZATION_DECISION_THRESHOLDS,
    AREA_VOXEL_CONFIG,
    CHANNEL_ORDER_VERSION,
    MINERALIZATION_DECISION_THRESHOLD,
    VoxelPredictionPipeline,
    _estimate_voxel_geometry,
)


def _interval_df(area=1):
    return pd.DataFrame({
        'mining_area': [area, area], 'hole_id': ['A', 'B'],
        'x': [0.0, 1000.0], 'y': [0.0, 500.0],
        'z_top_absolute': [100.0, 110.0],
        'z_bottom_absolute': [0.0, 10.0],
        'depth_from': [0.0, 0.0], 'depth_to': [100.0, 100.0],
        'target': [0.0, 1.0], 'f': [1.0, 2.0],
    })


def test_area_1_and_area_2_use_area_specific_resolution_contract():
    pipeline = VoxelPredictionPipeline(
        ['f'], use_interval_voxel=True, n_levels=1)
    area1 = pipeline._resolve_voxel_decision(
        _interval_df(1), 1, x_range=(0, 1000), y_range=(0, 500), pad_to=2)
    assert area1['requested_voxel_size_m'] == (50.0, 50.0, 5.0)
    assert area1['effective_voxel_size_m'] == (50.0, 50.0, 5.0)
    assert area1['status'] == 'accepted_exact'
    assert area1['policy'] == 'strict'
    assert area1['label_dilation_radius_m'] == (50.0, 50.0, 5.0)
    assert area1['decision_threshold'] == pytest.approx(0.39)
    assert area1['decision_threshold_source'] == 'area_config_fixed'

    area2 = pipeline._resolve_voxel_decision(
        _interval_df(2), 2, x_range=(0, 1000), y_range=(0, 500), pad_to=2)
    assert area2['requested_voxel_size_m'] == (25.0, 25.0, 5.0)
    assert area2['effective_voxel_size_m'] == (25.0, 25.0, 5.0)
    assert area2['status'] == 'accepted_exact'
    assert area2['policy'] == 'strict'
    assert area2['bandwidth_m'] == (75.0, 15.0)
    assert area2['label_dilation_radius_m'] == (50.0, 50.0, 5.0)
    assert area2['decision_threshold'] == pytest.approx(0.53)
    assert area2['production_threshold'] == pytest.approx(0.30)
    assert area2['production_threshold_source'] == 'uniform_production_threshold'
    assert area2['decision_threshold_source'] == 'area_config_fixed'
    assert AREA_MINERALIZATION_DECISION_THRESHOLDS[1] == pytest.approx(0.39)
    assert AREA_MINERALIZATION_DECISION_THRESHOLDS[2] == pytest.approx(0.53)
    assert AREA_MINERALIZATION_DECISION_THRESHOLDS['__ALL__'] == pytest.approx(
        MINERALIZATION_DECISION_THRESHOLD)
    assert area2['effective_estimate']['padded_voxels'] <= 2_000_000
    assert area2['effective_estimate']['padded_shape_zyx'][0] <= 256
    assert area2['effective_estimate']['padded_shape_zyx'][1] <= 256
    assert area2['effective_estimate']['padded_shape_zyx'][2] <= 256


def test_area_1_vertical_dilation_is_not_legacy_30m_kernel():
    pipeline = VoxelPredictionPipeline(
        ['f'], use_interval_voxel=True, n_levels=1)
    decision = pipeline._resolve_voxel_decision(
        _interval_df(1), 1, x_range=(0, 1000), y_range=(0, 500), pad_to=2)
    # 5 m / 5 m = 1 voxel each side, while preserving the same physical radius.
    assert decision['label_dilation_radius_m'][2] == 5.0
    assert int(np.ceil(decision['label_dilation_radius_m'][2] /
                       decision['effective_voxel_size_m'][2])) == 1


def test_area_2_xy_spacing_diagnostics_support_25m_grid():
    # Representative eight-hole layout from area 2: median NN is ~175 m.
    points = np.array([
        [708324.940, 4671605.564], [708264.330, 4671701.718],
        [708333.420, 4671504.999], [708285.628, 4672080.720],
        [708493.587, 4671611.939], [708112.946, 4671603.711],
        [708685.387, 4671689.113], [707923.545, 4671594.031],
    ])
    frame = pd.DataFrame({
        'mining_area': 2, 'hole_id': [f'H{i}' for i in range(len(points))],
        'x': points[:, 0], 'y': points[:, 1],
        'depth_from': 0.0, 'depth_to': 5.0,
        'target': [0, 1, 0, 1, 0, 1, 0, 1], 'f': 0.0,
    })
    pipeline = VoxelPredictionPipeline(
        ['f'], use_interval_voxel=True, n_levels=1)
    diagnostics = pipeline._resolution_diagnostics(
        frame, (25.0, 25.0, 5.0), (75.0, 15.0))
    nearest = diagnostics['nearest_hole_distance_m']['p50']
    assert 170.0 < nearest < 180.0
    assert diagnostics['voxel_xy_to_nn_median'] == pytest.approx(25.0 / nearest)
    assert diagnostics['bandwidth_xy_to_nn_median'] == pytest.approx(75.0 / nearest)
    assert diagnostics['voxel_xy_to_nn_median'] < 0.20
    assert 0.40 < diagnostics['bandwidth_xy_to_nn_median'] < 0.50
    assert diagnostics['bandwidth_sigma_zyx'] == pytest.approx((3.0, 3.0, 3.0))


def test_area_2_plot_bounds_remain_explicit():
    from ACAWLR import run_example
    bounds = run_example.AREA_PLOT_BOUNDS[2]
    assert bounds['x_range'] == (707000, 709000)
    assert bounds['y_range'] == (4671000, 4672500)




def test_area_z_range_can_use_full_area_deepest_reference():
    pipeline = VoxelPredictionPipeline(
        ['f'], use_interval_voxel=True, n_levels=1)
    train = _interval_df(1).iloc[[1]].copy()
    full_area = _interval_df(1).copy()
    full_area.loc[0, 'z_bottom_absolute'] = -50.0
    decision = pipeline._resolve_voxel_decision(
        train, 1, x_range=(0, 1000), y_range=(0, 500), pad_to=2,
        vertical_reference_df=full_area)
    assert decision['z_range'][0] == -50.0


def test_decision_threshold_is_validated_for_custom_area_config():
    config = {1: dict(AREA_VOXEL_CONFIG[1], decision_threshold=1.1)}
    pipeline = VoxelPredictionPipeline(
        ['f'], use_interval_voxel=True, area_voxel_config=config)
    with pytest.raises(ValueError, match='decision_threshold'):
        pipeline._resolve_voxel_decision(
            _interval_df(1), 1, x_range=(0, 1000), y_range=(0, 500), pad_to=2)


    import torch

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pred_head = torch.nn.Conv3d(1, 1, 1)
            self.proportion_head = torch.nn.Conv3d(1, 3, 1)

    model = TinyModel()
    frozen = VoxelPredictionPipeline._freeze_lithology_prior_head(model)
    assert frozen
    assert all(not parameter.requires_grad
               for parameter in model.proportion_head.parameters())
    assert all(parameter.requires_grad
               for parameter in model.pred_head.parameters())
    config = {1: dict(AREA_VOXEL_CONFIG[1], max_padded_voxels=100)}
    pipeline = VoxelPredictionPipeline(
        ['f'], use_interval_voxel=True, area_voxel_config=config)
    decision = pipeline._resolve_voxel_decision(
        _interval_df(1), 1, x_range=(0, 1000), y_range=(0, 500), pad_to=2)
    assert decision['status'] == 'rejected'
    assert decision['effective_voxel_size_m'] == decision['requested_voxel_size_m']
    assert not decision['adjusted']


def test_area_1_plot_bounds_are_clipped_at_requested_upper_edges():
    from ACAWLR import run_example
    bounds = run_example.AREA_PLOT_BOUNDS[1]
    assert bounds['x_range'] == (698000, 704500)
    assert bounds['y_range'] == (4664400, 4666250)


def test_adaptive_records_requested_and_effective():
    config = {3: dict(AREA_VOXEL_CONFIG[3], max_padded_voxels=500)}
    pipeline = VoxelPredictionPipeline(
        ['f'], use_interval_voxel=True, area_voxel_config=config)
    decision = pipeline._resolve_voxel_decision(
        _interval_df(3), 3, x_range=(0, 5000), y_range=(0, 5000), pad_to=2)
    assert decision['policy'] == 'adaptive'
    assert decision['status'] == 'accepted_adapted'
    assert decision['adjusted']
    assert decision['effective_estimate']['padded_voxels'] <= 500


def test_geometry_estimate_includes_halo_and_padding():
    estimate = _estimate_voxel_geometry(
        (0, 100), (0, 100), (0, 30), (50, 50, 15), pad_to=4)
    assert estimate['raw_shape_zyx'] == (4, 4, 4)
    assert estimate['padded_shape_zyx'] == (4, 4, 4)


def test_explicit_legacy_voxel_override_is_effective():
    pipeline = VoxelPredictionPipeline(
        ['f'], voxel_xy=80, voxel_z=12, use_interval_voxel=True)
    decision = pipeline._resolve_voxel_decision(
        _interval_df(1), 1, x_range=(0, 1000), y_range=(0, 500), pad_to=2)
    assert decision['requested_voxel_size_m'] == (80.0, 80.0, 12.0)


def test_fingerprint_changes_with_physical_config():
    base = VoxelPredictionPipeline(['f'], use_interval_voxel=True)
    first = base._resolve_voxel_decision(_interval_df(1), 1, pad_to=2)
    config = {key: dict(value) for key, value in AREA_VOXEL_CONFIG.items()}
    config[1]['bandwidth_m'] = (210.0, 30.0)
    changed = VoxelPredictionPipeline(
        ['f'], use_interval_voxel=True,
        area_voxel_config=config)._resolve_voxel_decision(
            _interval_df(1), 1, pad_to=2)
    assert first['voxel_fingerprint'] != changed['voxel_fingerprint']


def test_channel_schema_constant_matches_current_builder_contract():
    assert CHANNEL_ORDER_VERSION == 'core-derived-safe-thickness-lith-thick-v2'


class _FakeStream:
    def __init__(self):
        self.calls = []

    def reconfigure(self, **kwargs):
        self.calls.append(kwargs)


def test_windows_utf8_configures_both_streams():
    out, err = _FakeStream(), _FakeStream()
    assert configure_windows_utf8('win32', out, err)
    assert out.calls == [{'encoding': 'utf-8', 'errors': 'replace'}]
    assert err.calls == [{'encoding': 'utf-8', 'errors': 'replace'}]
    assert not configure_windows_utf8('linux', out, err)


def test_3d_colorbar_uses_rectilinear_axis():
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    mappable = ax.scatter([0, 1], [0, 1], [0, 1], c=[0.2, 0.8])
    _add_equal_colorbar(fig, mappable, ax)
    axes3d = [item for item in fig.axes if getattr(item, 'name', '') == '3d']
    assert len(axes3d) == 1
    assert any(getattr(item, 'name', '') == 'rectilinear' for item in fig.axes)
    plt.close(fig)


def test_pointcloud_box_handles_degenerate_axis_without_position_warning(tmp_path):
    points = np.array([[1.0, float(i), float(i)] for i in range(6)])
    values = np.linspace(0.8, 1.0, 6)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig = plot_orebody_pointcloud_box(
            sample_points=points, sample_values=values,
            save_path=str(tmp_path / 'box.png'))
    assert fig is not None
    assert not any("'right' is not a valid value" in str(w.message) for w in caught)
    assert not any('identical low and high' in str(w.message) for w in caught)
    plt.close(fig)
