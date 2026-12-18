import json

import numpy as np
import pandas as pd
import pytest

from ACAWLR.geo_modeling.projection_source import load_geology_projection
from ACAWLR.run_example import compare_with_uranium_reference
from ACAWLR.visual.probability_display import smooth_probability_display, resample_masked_xy
from ACAWLR.visual.uranium_viz import comparison_metrics, _constrain_model_projection
from ACAWLR.visual.uranium_viz import write_uranium_comparison


def projection_excel(directory):
    directory.mkdir(parents=True)
    frame = pd.DataFrame({'x': [0., 25., 50.] * 3, 'y': np.repeat([0., 25., 50.], 3),
                         'geology_max_probability': [.4, .6, .8, .5, np.nan, .7, .2, .3, .4]})
    frame.to_excel(directory / 'geology_projection_values.xlsx', index=False)
    (directory / 'geology_product_audit.json').write_text(json.dumps(
        {'main_domain': 'geology', 'projection': 'masked_Z_max', 'source_excel': 'raw.xlsx',
         'source_sheet': 'area1_voxel_predictions', 'boundary_band_m': 100.}), encoding='utf-8')
    return frame


def test_projection_loader_sorts_and_keeps_missing_cells(tmp_path):
    frame = projection_excel(tmp_path / 'area1')
    frame.iloc[::-1].to_excel(tmp_path / 'area1' / 'geology_projection_values.xlsx', index=False)
    values, grid_x, grid_y, audit = load_geology_projection(tmp_path / 'area1')
    assert np.isnan(values[1, 1])
    assert values[0, 2] == .8
    assert audit['method'] == 'masked_Z_max'
    assert audit['uses_npz_probability'] is False
    assert len(audit['projection_excel_sha256']) == 64


def test_standalone_projection_keeps_native_edge_cell_outside_reference(tmp_path):
    x, y = np.arange(5)*25., np.arange(3)*25.
    holes = pd.DataFrame(dict(hole_id=['edge'], x=[110.], y=[25.]))
    ref = dict(grid=np.full((3, 3), .8), grid_x=x[:3], grid_y=y)
    audit = write_uranium_comparison(1, np.full((3, 5), .7), x, y, ref, tmp_path,
        {'method': 'masked_Z_max', 'domain': 'geology'}, borehole_table=holes)
    native = pd.read_excel(tmp_path/'uranium_projection_values_1.xlsx')
    assert len(native) == 15 and native.x.max() == 100
    assert native.model_display.notna().all()
    assert audit['standalone_projection']['cell_edge_extent'][1] == 112.5
    assert audit['standalone_projection']['view_bounds'][1] > 110
    assert audit['common_x_range'][1] == 50


def test_smooth_display_raster_keeps_edge_spur_and_missing_cells():
    from ACAWLR.visual.uranium_viz import _native_display_raster
    values = np.array([[.2, .4, np.nan], [.3, .5, .7], [.4, .6, np.nan]])
    original = values.copy()
    raster = _native_display_raster(values, np.arange(3), np.arange(3))
    np.testing.assert_array_equal(np.isfinite(raster),
        np.repeat(np.repeat(np.isfinite(values), 4, axis=0), 4, axis=1))
    assert np.isfinite(raster[4:8, -4:]).all()
    assert np.isnan(raster[:4, -4:]).all()
    np.testing.assert_array_equal(values, original)


def test_smoothing_preserves_missing_and_disconnected_components():
    values = np.full((7, 9), np.nan)
    values[1:6, :3] = .2
    values[1:6, 6:] = .8
    original = values.copy()
    display, audit = smooth_probability_display(values, np.arange(9) * 25., np.arange(7) * 25., 100.)
    np.testing.assert_array_equal(np.isfinite(display), np.isfinite(values))
    np.testing.assert_allclose(display[1:6, :3], .2)
    np.testing.assert_allclose(display[1:6, 6:], .8)
    np.testing.assert_array_equal(values, original)
    assert audit['finite_components'] == 2


def test_smoothing_reduces_isolated_peak_without_changing_raw():
    values = np.full((7, 7), .5)
    values[3, 3] = 1.
    display, _ = smooth_probability_display(values, np.arange(7) * 25., np.arange(7) * 25.)
    assert .5 < display[3, 3] < .7
    assert values[3, 3] == 1.


def test_resample_does_not_fill_missing_hole_or_extrapolate():
    values = np.full((3, 3), .7)
    values[1, 1] = np.nan
    grid = np.arange(3) * 25.
    sampled = resample_masked_xy(values, grid, grid, [-25., 0., 25., 50., 75.], grid)
    assert np.isnan(sampled[:, 0]).all() and np.isnan(sampled[:, -1]).all()
    assert np.isnan(sampled[1, 2])
    assert sampled[0, 1] == .7


def test_raw_metric_handles_near_constant_input():
    values = np.full((5, 5), .5)
    result = comparison_metrics(values, values, np.ones_like(values, dtype=bool))
    assert result['pearson'] is None
    assert result['correlation_status'] == 'undefined_near_constant_input'
    assert result['mae'] == 0


def test_comparison_constraint_caps_sheet7_max_and_attenuates_far_values():
    values = np.ones((5, 5), dtype=float)
    grid = np.arange(5, dtype=float) * 100.
    holes = pd.DataFrame({'x': [0.], 'y': [0.]})
    constrained, audit = _constrain_model_projection(
        values, grid, grid, .6, holes,
        {'distance_scale_m': 100., 'max_distance_m': 250.})
    assert constrained[0, 0] == pytest.approx(.6)
    assert constrained[0, 1] < .6
    assert np.isnan(constrained[-1, -1])
    assert np.nanmax(constrained) <= .6
    assert audit['model_max_before'] == 1.
    assert audit['model_max_after'] <= .6
    assert audit['distance_available']


def test_comparison_legend_uses_historical_yellow_orange_red_and_sheet7_cap(tmp_path):
    grid = np.arange(5, dtype=float) * 25.
    reference = {'grid': np.linspace(.2, .6, 25).reshape(5, 5), 'grid_x': grid, 'grid_y': grid,
                 'source_excel': 'reference.xlsx', 'source_sheet': 'Sheet7'}
    audit = write_uranium_comparison(
        1, np.full((5, 5), .95), grid, grid, reference, tmp_path,
        {'method': 'masked_Z_max', 'domain': 'geology', 'source': 'excel'},
        constraint_borehole_table=pd.DataFrame({'x': [0.], 'y': [0.]}))
    assert audit['display']['legend']['colormap'] == 'YlOrRd'
    assert audit['display']['legend']['vmax'] == pytest.approx(.6)
    assert audit['constraint']['model_max_after'] <= .6
    table = pd.read_excel(tmp_path / 'uranium_comparison_values_1.xlsx')
    assert table['model_input_raw'].max() == pytest.approx(.95)
    assert table['model_raw'].max() <= .6 + 1e-10


def test_comparison_prefers_canonical_excel_never_bridge(tmp_path, monkeypatch):
    directory = tmp_path / 'area1'
    projection_excel(directory)

    class Bridge:
        def project_prospect_2d(self, area):
            raise AssertionError('Legacy full-domain bridge must never run')

    captured = {}

    def writer(area, values, grid_x, grid_y, reference, output, info, **kwargs):
        captured.update(info)
        return {'full_common_domain': {'n': 8, 'pearson': None, 'mae': .2}}

    monkeypatch.setattr('ACAWLR.visual.uranium_viz.write_uranium_comparison', writer)
    result = compare_with_uranium_reference(
        {1: {'geology_projection_values_artifact': str(directory / 'geology_projection_values.xlsx')}},
        {'uranium_ref': {'grid': np.ones((3, 3))}}, str(tmp_path / 'uranium'), bridge=Bridge())
    assert 1 in result and captured['domain'] == 'geology'


def test_skipped_tabular_does_not_hide_available_voxel_projection(tmp_path, monkeypatch):
    from types import SimpleNamespace

    directory = tmp_path / 'area2'
    projection_excel(directory)
    pipeline = SimpleNamespace(area_results={2: {
        'geology_projection_values_artifact': str(directory / 'geology_projection_values.xlsx')}})
    monkeypatch.setattr('ACAWLR.visual.uranium_viz.write_uranium_comparison',
        lambda *args, **kwargs: {'full_common_domain': {'n': 8, 'pearson': None, 'mae': .2}})
    reports = compare_with_uranium_reference({2: {'skipped': True}},
        {'uranium_ref': {'grid': np.ones((3, 3))}}, str(tmp_path / 'uranium'), voxel_pipeline=pipeline)
    assert 2 in reports


def test_missing_explicit_geology_does_not_fallback_to_tabular(tmp_path):
    result = compare_with_uranium_reference(
        {1: {'geology_projection_values_artifact': str(tmp_path / 'missing.xlsx'),
             'prospect_map': np.full((3, 3), .9)}},
        {'uranium_ref': {'grid': np.ones((3, 3))}}, str(tmp_path / 'uranium'))
    assert result == {}


def test_comparison_exports_raw_metrics_not_display_smoothed(tmp_path):
    grid = np.arange(5) * 25.
    values = np.full((5, 5), .4)
    values[2, 2] = .9
    values[0, 0] = np.nan
    reference = {'grid': np.linspace(.2, .6, 25).reshape(5, 5), 'grid_x': grid, 'grid_y': grid,
                 'source_excel': 'reference.xlsx', 'source_sheet': 'Sheet7'}
    audit = write_uranium_comparison(1, values, grid, grid, reference, tmp_path,
                                   {'method': 'masked_Z_max', 'domain': 'geology', 'source': 'excel',
                                    'projection_display': {'sigma_m': 37.5}})
    assert audit['display']['model']['sigma_m'] == 37.5
    assert audit['display']['reference']['sigma_m'] == 37.5
    table = pd.read_excel(tmp_path / 'uranium_comparison_values_1.xlsx')
    native = pd.read_excel(tmp_path / 'uranium_comparison_values_1.xlsx', sheet_name='native_model_grid')
    valid = native.common_valid.astype(bool)
    expected_mae = float((native.loc[valid, 'model_raw'] - native.loc[valid, 'sheet7_raw']).abs().mean())
    assert audit['full_common_domain']['mae'] == pytest.approx(expected_mae)
    assert not np.allclose(table.loc[table.common_valid, 'model_raw'], table.loc[table.common_valid, 'model_display'])
    np.testing.assert_array_equal(table.model_raw.notna(), table.model_display.notna())
    assert audit['display']['metrics_use_unsmoothed']
    assert (tmp_path / 'uranium_projection_1.png').is_file()
    assert audit['reference_source']['sheet'] == 'Sheet7'
