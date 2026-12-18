import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from ACAWLR.geo_modeling.projection_source import load_production_projection
from ACAWLR.visual.uranium_viz import _native_domain_on_queries, write_uranium_comparison


def production_fixture(tmp_path, monkeypatch):
    probability = np.full((2, 3, 5), .7)
    probability[1, 1, 4] = .95
    probability[:, 0, 0] = np.nan
    support = np.ones_like(probability, dtype=bool)
    support[:, 0, 1] = False
    geometry = np.ones_like(support)
    geometry[:, 0, 2] = False
    excluded = np.zeros_like(support)
    excluded[:, 0, 3] = True
    padding = np.zeros_like(support)
    padding[:, 0, 4] = True
    inference = np.ones_like(support)
    inference[:, 2, 0] = False
    metadata = dict(x_coords=np.arange(5)*50., y_coords=np.arange(3)*50.,
                    z_coords=np.arange(2)*5., inference_support_mask=support,
                    inference_domain_mask=inference, padding_mask=padding)
    volume = dict(probability_raw=probability, voxel_meta=metadata)
    (tmp_path/'voxel_predictions.xlsx').write_bytes(b'prediction input placeholder')
    np.savez(tmp_path/'production_interpretation_domains.npz',
             geometry=geometry, excluded=excluded,
             **{key: metadata[key] for key in ('x_coords', 'y_coords', 'z_coords')})
    monkeypatch.setattr('ACAWLR.geo_modeling.voxel_grid.load_area_volume_from_excel',
                        lambda *args, **kwargs: volume)
    return volume


def test_production_loader_keeps_interwell_predictions_within_geometry(tmp_path, monkeypatch):
    volume = production_fixture(tmp_path, monkeypatch)
    original = volume['probability_raw'].copy()
    values, grid_x, grid_y, audit = load_production_projection(tmp_path)
    assert values[0, 1] == .7
    assert np.isnan(values[0, [0, 2, 3, 4]]).all()
    assert np.isnan(values[2, 0])
    assert values[1, 4] == .95
    assert np.isfinite(values).sum() == 10
    assert audit['production_domain_voxels'] == 20
    assert audit['local_support_domain_voxels'] == 18
    assert audit['interwell_prediction_voxels'] == 2
    assert audit['boundary_policy'] == 'production_geometry_prediction_domain'
    assert not audit['clips_to_local_drillhole_support']
    assert not audit['probability_threshold_applied']
    assert not audit['extrapolation_or_hull_fill']
    assert len(audit['source_excel_sha256']) == 64
    np.testing.assert_array_equal(original, volume['probability_raw'])


def test_production_loader_rejects_shifted_coordinates(tmp_path, monkeypatch):
    volume = production_fixture(tmp_path, monkeypatch)
    volume['voxel_meta']['x_coords'] = volume['voxel_meta']['x_coords'] + 1
    with pytest.raises(ValueError, match='x_coords'):
        load_production_projection(tmp_path)


def test_production_loader_does_not_require_local_drillhole_support(tmp_path, monkeypatch):
    volume = production_fixture(tmp_path, monkeypatch)
    del volume['voxel_meta']['inference_support_mask']
    values, _, _, audit = load_production_projection(tmp_path)
    assert np.isfinite(values).sum() == 10
    assert audit['local_support_domain_voxels'] == 0


def test_production_loader_connects_interwell_gap_without_changing_predictions(tmp_path, monkeypatch):
    from scipy.ndimage import label

    volume = production_fixture(tmp_path, monkeypatch)
    support = volume['voxel_meta']['inference_support_mask']
    support[:] = False
    support[:, :, 0] = True
    support[:, :, -1] = True
    values, _, _, audit = load_production_projection(tmp_path)
    assert label(support.any(axis=0))[1] == 2
    assert np.isfinite(values[1, :]).all()
    assert label(np.isfinite(values))[1] == 1
    assert values[1, 2] == volume['probability_raw'][:, 1, 2].max()
    assert audit['interwell_prediction_voxels'] > 0


def test_native_membership_keeps_rightmost_half_cell_without_extrapolation():
    domain = np.array([[False, True, True], [True, True, True]])
    sampled = _native_domain_on_queries(domain, [0., 50., 100.], [0., 50.],
                                        [-26., 0., 120., 125.], [0., 50.])
    assert sampled[0, 2]
    assert not sampled[:, 0].any()
    assert not sampled[:, -1].any()
    assert not sampled[0, 1]


def test_production_rendering_boundary_markers_labels_and_colorbars(tmp_path, monkeypatch):
    grid_x, grid_y = np.arange(7)*50., np.arange(3)*50.
    values = np.full((3, 7), .7)
    values[0, 0] = np.nan
    values[:, -1] = np.nan
    holes = pd.DataFrame(dict(hole_id=['right_supported', 'barren_in_blank', 'barren_far_away'],
                             x=[270., 0., 5000.], y=[50., 0., 1000.],
                             hole_class=['矿化', '无矿化', '无矿化']))
    reference = dict(grid=np.full((3, 7), .8), grid_x=grid_x, grid_y=grid_y)
    source = dict(method='masked_Z_max', domain='geology',
                  boundary_policy='production_geometry_prediction_domain')
    saved_figures = []
    original_save = Figure.savefig

    def check_layout(figure, *args, **kwargs):
        figure.canvas.draw()
        maps = [axis for axis in figure.axes if axis.images]
        bars = [axis for axis in figure.axes if axis.get_ylabel() in
                ('Probability / score', 'Difference', 'Probability (0 to 0.800)')]
        assert len(maps) == len(bars)
        for axis, color_axis in zip(maps, bars):
            frame, bar = axis.get_position(), color_axis.get_position()
            assert bar.y0 == pytest.approx(frame.y0, abs=1e-7)
            assert bar.height == pytest.approx(frame.height, abs=1e-7)
            assert (bar.x0-frame.x1)*figure.get_figwidth() == pytest.approx(.045)
            assert axis.get_xlabel() == 'X' and axis.get_ylabel() == 'Y'
            assert axis.get_xlim()[1] < 400
            assert not axis.texts
            locations = np.concatenate([collection.get_offsets() for collection in axis.collections])
            np.testing.assert_allclose(locations, [[270., 50.], [0., 0.], [5000., 1000.]])
        saved_figures.append(len(maps))
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', check_layout)
    audit = write_uranium_comparison(1, values, grid_x, grid_y, reference, tmp_path,
                                    source, borehole_table=holes)
    assert saved_figures == [3, 1]
    assert audit['standalone_projection']['view_bounds'][1] > 270.
    assert audit['display']['reference_display_clipped_to_production_support']
    assert not audit['display']['hole_name_annotations']
    assert not audit['borehole_markers']['barren_markers_omitted']
    assert audit['borehole_markers']['classes']['无矿化'] == 2
    table = pd.read_excel(tmp_path/'uranium_comparison_values_1.xlsx')
    assert table.loc[table.model_raw.isna(), 'sheet7_raw'].isna().all()
    native = pd.read_excel(tmp_path/'uranium_projection_values_1.xlsx')
    assert native.loc[native.x.eq(300.), 'model_raw'].isna().all()
    assert native.loc[native.x.eq(250.) & native.y.eq(50.), 'model_raw'].notna().all()
