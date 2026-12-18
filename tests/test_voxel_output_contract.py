import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.axes3d import Axes3D

from ACAWLR.voxel_output_contract import output_domains, output_metadata, volume_by_domain
from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel, voxel_frame, write_voxel_excel
from ACAWLR.visual.prospect_mapper import plot_depth_slices, plot_mineralized_voxel_3d
from ACAWLR.geo_modeling.figures import probability_isosurface_mesh
from ACAWLR.geo_modeling.rebuild_current_outputs import write_figure_manifest


def inputs():
    probability = np.array([[[0.6, 0.7], [0.8, 0.4]],
                            [[0.9, 0.65], [0.2, 0.1]]], dtype=float)
    support = np.zeros_like(probability, dtype=bool)
    support[0, 0, 0] = True
    padding = np.zeros_like(support)
    padding[1] = True
    meta = {'valid_mask': support, 'padding_mask': padding,
            'x_coords': np.array([698000., 698050.]),
            'y_coords': np.array([4664400., 4664450.]),
            'z_coords': np.array([100., 105.]), 'spacing': (50., 50., 5.)}
    return probability, meta


def test_inclusive_levels_and_domain_partition():
    probability, meta = inputs()
    domains = output_domains(probability, meta)
    assert domains['prediction'].sum() == 4
    assert domains['support'].sum() == 1
    assert domains['extrapolation'].sum() == 3
    assert not (domains['support'] & domains['extrapolation']).any()
    table = volume_by_domain(probability, meta, 'area1')
    predicted = table[table.domain.eq('prediction')]
    assert predicted.threshold.tolist() == [.5, .7, .9]
    assert predicted.orebody_voxels.tolist() == [3, 2, 0]
    assert predicted.orebody_volume_m3.tolist() == [37500., 25000., 0.]
    projection_meta = output_metadata(probability, meta)
    assert projection_meta['valid_mask'].sum() == 4
    assert projection_meta['support_mask'].sum() == 1
    assert meta['valid_mask'].sum() == 1


def test_excel_roundtrip_keeps_support_and_padding(tmp_path):
    probability, meta = inputs()
    path = tmp_path / 'voxels.xlsx'
    write_voxel_excel(path, probability, meta, 1)
    result = load_area_volume_from_excel(1, path)
    np.testing.assert_allclose(result['probability_raw'], probability)
    np.testing.assert_array_equal(result['voxel_meta']['padding_mask'], meta['padding_mask'])
    assert output_domains(result['probability_raw'], result['voxel_meta'])['prediction'].sum() == 4


def test_excel_refuses_duplicate_coordinates(tmp_path):
    probability, meta = inputs()
    frame = voxel_frame(probability, meta)
    path = tmp_path / 'duplicate.xlsx'
    pd.concat([frame, frame.iloc[:1]]).to_excel(path, sheet_name='area1_voxel_predictions', index=False)
    with pytest.raises(ValueError, match='duplicate'):
        load_area_volume_from_excel(1, path)


def test_excel_missing_support_is_not_promoted_to_observed_support(tmp_path):
    probability, meta = inputs()
    path = tmp_path / 'missing_support.xlsx'
    frame = voxel_frame(probability, meta).drop(columns='valid_mask')
    frame.to_excel(path, sheet_name='area1_voxel_predictions', index=False)
    result = load_area_volume_from_excel(1, path)
    assert not result['valid_mask'].any()


def test_voxel_plot_uses_meters_bins_and_inclusive_threshold(tmp_path, monkeypatch):
    probability, meta = inputs()
    captured = {}
    original = Axes3D.voxels

    def capture(self, *args, **kwargs):
        captured['coordinates'] = args[:3]
        captured['filled'] = args[3]
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Axes3D, 'voxels', capture)
    monkeypatch.setattr(Figure, 'savefig', lambda figure, *args, **kwargs: captured.update(figure=figure))
    plot_mineralized_voxel_3d(probability, threshold=.6, step=1,
                              voxel_meta=meta, save_path=str(tmp_path / 'plot.png'))
    assert captured['filled'].sum() == 3
    assert captured['coordinates'][0].min() == 697975.
    assert captured['coordinates'][2].min() == 97.5
    np.testing.assert_array_equal(captured['filled'],
        ((probability >= .6) & ~meta['padding_mask']).transpose(2, 1, 0))
    assert captured['figure'].axes[-1].get_ylabel() == 'Probability'


def test_depth_slices_mask_background_and_add_probability_colorbar(tmp_path, monkeypatch):
    probability, meta = inputs()
    captured = {}
    monkeypatch.setattr(Figure, 'savefig', lambda figure, *args, **kwargs: captured.update(figure=figure))
    plot_depth_slices(meta['x_coords'], meta['y_coords'], meta['z_coords'],
                      probability, input_order='DHW', voxel_meta=meta,
                      threshold=.6, save_dir=str(tmp_path))
    figure = captured['figure']
    assert len(figure.axes) == 5
    mappable = figure.axes[0].collections[0]
    assert mappable.norm.vmin == 0 and mappable.norm.vmax == 1
    assert np.ma.getmaskarray(mappable.get_array()).sum() == 1


def test_probability_mesh_center_matches_world_voxel_center():
    probability = np.zeros((3, 3, 3), dtype=np.float32)
    probability[1, 1, 1] = 1.
    meta = {'x_coords': np.array([1000., 1050., 1100.]),
            'y_coords': np.array([2000., 2050., 2100.]),
            'z_coords': np.array([100., 105., 110.]), 'spacing': (50., 50., 5.)}
    vertices, faces = probability_isosurface_mesh(probability, meta, level=.5)
    assert len(faces) > 0
    np.testing.assert_allclose((vertices.min(axis=0) + vertices.max(axis=0)) / 2.,
                               [1050., 2050., 105.])


def test_figure_manifest_preserves_domain_and_excel_provenance(tmp_path):
    report = {'figures': {'depth_slices.png': 'depth_slices.png',
                         'prospect_2d_support_only.png': 'support.png',
                         '\u5256\u9762\u7ed3\u679c\u9690\u5f0f\u5efa\u6a21\u56fe.png': 'truth.png'},
              'source_excel': 'voxel_results.xlsx', 'voxel_sheet': 'area1_voxel_predictions',
              'model_role': 'existing_last_epoch_diagnostic_no_retraining'}
    write_figure_manifest(tmp_path, report)
    table = pd.read_csv(tmp_path / 'figure_manifest.csv')
    assert table.domain.tolist() == ['prediction', 'support', 'true_gempy_layer']
    assert table.source_excel.eq('voxel_results.xlsx').all()
    assert table.iloc[0].display_levels == '0.50'
