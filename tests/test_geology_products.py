import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from ACAWLR.voxel_output_contract import (
    DISPLAY_LEVELS, interpretation_domains, interpretation_audit, masked_max_projection,
)
from ACAWLR.geo_modeling import geology_products as products
from ACAWLR.geo_modeling import rebuild_current_outputs as rebuild
from ACAWLR.geo_modeling.figure_cleanup import archive_superseded_figures


def inputs():
    probability = np.array([[[.6, .7, .8], [.9, .2, .4]],
                            [[.9, np.nan, .5], [.8, .7, .8]]])
    core = np.zeros(probability.shape, dtype=bool)
    core[0, 0] = True
    support = np.zeros_like(core)
    support[0, 1, 0] = True
    padding = np.zeros_like(core)
    padding[1] = True
    meta = {'spacing': (50., 50., 5.), 'valid_mask': support, 'padding_mask': padding,
            'x_coords': np.array([698000., 698050., 698100.]),
            'y_coords': np.array([4664400., 4664450.]),
            'z_coords': np.array([100., 105.])}
    return probability, meta, core


def test_max_projection_exact_threshold_footprints_and_nan():
    probability, meta, core = inputs()
    domain = interpretation_domains(probability, meta, core)['geology']
    projection = masked_max_projection(probability, domain)
    np.testing.assert_allclose(projection[0], [.6, .7, .8])
    assert np.isnan(projection[1]).all()
    for level in DISPLAY_LEVELS:
        np.testing.assert_array_equal(projection >= level,
                                      (domain & (probability >= level)).any(axis=0))
    assert np.isnan(masked_max_projection(probability, np.zeros_like(domain))).all()
    with pytest.raises(ValueError, match='matching DHW'):
        masked_max_projection(probability, domain[0])


def test_candidate_partition_padding_gap_and_raw_immutability():
    probability, meta, core = inputs()
    original = probability.copy()
    domains = interpretation_domains(probability, meta, core)
    assert domains['geology'].sum() == 3
    assert domains['prediction_candidates'].sum() == 1
    assert not (domains['geology'] & domains['prediction_candidates']).any()
    assert not domains['geology_with_candidates'][1].any()
    np.testing.assert_array_equal(domains['prediction'],
        domains['geology'] | domains['prediction_candidates'] | domains['interpretation_excluded'])
    np.testing.assert_array_equal(probability, original)
    assert not np.any(domains['interpretation_excluded'] & (domains['geology'] | domains['support']))
    for level in DISPLAY_LEVELS:
        assert int((domains['prediction'] & (probability >= level)).sum()) >= int(
            (domains['geology_with_candidates'] & (probability >= level)).sum())


def test_boundary_in_physical_xy_metres_protects_core_and_support():
    probability = np.full((3, 12, 12), .8)
    core = np.zeros_like(probability, dtype=bool)
    support = np.zeros_like(core)
    core[0, 0, 0] = True
    core[2, 0, 0] = True
    support[1, 0, 1] = True
    meta = {'spacing': (50., 25., 5.), 'valid_mask': support}
    domains = interpretation_domains(probability, meta, core, boundary_m=100.)
    assert domains['boundary'][0, 3, 5]
    assert not domains['boundary'][0, 4, 5]
    assert domains['geology_with_candidates'][0, 0, 0]
    assert domains['geology_with_candidates'][1, 0, 1]
    assert not domains['geology'][1, 0, 0]
    assert domains['interpretation_excluded'][1, 0, 0]
    assert not domains['geology_with_candidates'][1, 5, 5]


@pytest.mark.parametrize('boundary', [-1., float('nan'), float('inf')])
def test_invalid_boundary_rejected(boundary):
    probability, meta, core = inputs()
    with pytest.raises(ValueError, match='boundary_m'):
        interpretation_domains(probability, meta, core, boundary)


def test_no_missing_geology_fallback_or_invented_levels():
    probability, meta, core = inputs()
    with pytest.raises(ValueError, match='not a main-map fallback'):
        interpretation_domains(probability, meta, None)
    probability[:] = .648
    table = interpretation_audit(probability, meta, core, 'area2')
    assert table[table.threshold.ge(.7)].orebody_voxels.eq(0).all()


def test_audit_counts_include_excluded_and_protected_boundary():
    probability, meta, core = inputs()
    table = interpretation_audit(probability, meta, core, 'area1')
    selected = table[table.threshold.eq(.5)].set_index('domain')
    assert selected.loc['geology', 'orebody_voxels'] == 3
    assert selected.loc['prediction_candidates', 'orebody_voxels'] == 1
    assert selected.loc['geology', 'boundary_voxels'] == 3
    assert selected.loc['geology', 'orebody_volume_m3'] == 37500.


def mock_renderers(monkeypatch):
    calls = []

    def surface(area, probability, meta, valid, records, output, **kwargs):
        calls.append((str(output), np.asarray(valid).copy()))

    monkeypatch.setattr(products, '_plot_isosurfaces', surface)
    monkeypatch.setattr(products, '_plot_voxels', surface)
    monkeypatch.setattr(products, 'plot_geology_projection', lambda *args, **kwargs: None)
    monkeypatch.setattr(products, 'plot_prediction_sources', lambda *args, **kwargs: None)
    monkeypatch.setattr(products, 'plot_depth_slices', lambda *args, **kwargs: None)
    return calls


def test_product_exports_same_main_domain_and_excel_provenance(tmp_path, monkeypatch):
    probability, meta, core = inputs()
    calls = mock_renderers(monkeypatch)
    original = probability.copy()
    result = products.write_geology_products(1, probability, meta, core, tmp_path,
                                             'voxel_results.xlsx', 'area1_voxel_predictions')
    for _, domain in calls:
        np.testing.assert_array_equal(domain, result['domains']['geology'])
    report = json.loads((tmp_path / 'geology_product_audit.json').read_text(encoding='utf-8'))
    assert report['main_domain'] == 'geology'
    assert report['source_excel'] == 'voxel_results.xlsx'
    assert report['figures']['depth_slices.png']['domain'] == 'geology'
    table = pd.read_excel(tmp_path / 'geology_projection_values.xlsx')
    assert table['geology_footprint_0.50'].sum() == 3
    assert table['prediction_candidates_footprint_0.50'].sum() == 1
    display = pd.read_excel(tmp_path / 'geology_projection_display_values.xlsx')
    np.testing.assert_array_equal(display.geology_display_probability.notna(),
                                  table.geology_max_probability.notna())
    np.testing.assert_allclose(table.geology_max_probability.to_numpy().reshape(2, 3),
                               result['projections']['geology'])
    assert report['projection_display']['sigma_m'] == 75.
    assert report['projection_display']['z_smoothing'] is False
    manifest = pd.read_csv(tmp_path / 'geology_figure_manifest.csv')
    assert manifest[manifest.artifact_role.eq('main')].domain.eq('geology').all()
    np.testing.assert_array_equal(probability, original)


def test_boundary_connection_shared_by_figures_projection_and_audit(tmp_path, monkeypatch):
    calls = mock_renderers(monkeypatch)
    probability = np.full((3, 9, 10), .55)
    core = np.zeros_like(probability, dtype=bool)
    core[1, 4, 6:10] = True
    meta = {'spacing': (50., 50., 5.), 'x_coords': np.arange(10) * 50.,
            'y_coords': np.arange(9) * 50., 'z_coords': np.arange(3) * 5.}
    holes = pd.DataFrame({'hole_id': ['edge'], 'x': [450.], 'y': [200.]})
    result = products.write_geology_products(1, probability, meta, core, tmp_path,
        'voxel_results.xlsx', 'area1_voxel_predictions', borehole_points=holes)
    for _, domain in calls:
        np.testing.assert_array_equal(domain, result['domains']['geology'])
    report = json.loads((tmp_path / 'geology_product_audit.json').read_text(encoding='utf-8'))
    assert report['boundary_control_connection_voxels'] == 1
    assert report['boundary_control_connection_columns'] == 1
    assert report['boundary_control_connection_max_path_m'] == pytest.approx(170.710678)
    assert report['raw_probabilities_unchanged']
    exported = pd.read_excel(tmp_path / 'geology_projection_values.xlsx')
    assert exported.loc[exported.x.eq(400.) & exported.y.eq(200.),
                        'geology_max_probability'].item() == .55
    assert not exported['geology_footprint_0.70'].any()
    connectivity = pd.read_csv(tmp_path / 'drillhole_connectivity_audit.csv')
    assert connectivity.loc[connectivity.threshold.isna(), 'in_largest_xy_component'].item()


def test_projection_overlay_priority_physical_extent_and_continuous_palette(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(Figure, 'savefig', lambda figure, *args, **kwargs: captured.append(figure))
    _, meta, _ = inputs()
    values = np.array([[.6, .7, .8], [np.nan, .59, np.nan]])
    candidates = np.full((2, 3), .9)
    products.plot_geology_projection(values, meta, tmp_path / 'map.png', 'test', candidates)
    continuous = captured[0].axes[0].images[0]
    assert continuous.get_clim() == (0., 1.)
    assert continuous.cmap.name == 'ore_probability'
    assert float(continuous.get_array()[1, 1]) == .59
    image = captured[0].axes[0].images[1]
    np.testing.assert_array_equal(np.ma.getmaskarray(image.get_array()),
                                  [[True, True, True], [False, True, False]])
    np.testing.assert_allclose(image.get_extent(), [697975., 698125., 4664375., 4664475.])
    assert image.get_interpolation() == 'none'


def test_projection_smoothed_display_separate_from_raw_bins(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(Figure, 'savefig', lambda figure, *args, **kwargs: captured.append(figure))
    _, meta, _ = inputs()
    raw = np.array([[.6, .7, .8], [np.nan, .59, np.nan]])
    display = np.array([[.64, .69, .77], [np.nan, .63, np.nan]])
    products.plot_geology_projection(raw, meta, tmp_path / 'smooth.png', 'smooth',
                                     display_values=display, display_audit={'sigma_m': 75.})
    assert len(captured[0].axes[0].images) == 1
    assert captured[0].axes[0].images[0].get_array()[0, 0] == .64
    displayed_domain = ~np.ma.getmaskarray(captured[0].axes[0].images[0].get_array())
    np.testing.assert_array_equal(displayed_domain,
        np.repeat(np.repeat(np.isfinite(raw), 4, axis=0), 4, axis=1))
    assert not captured[0].axes[0].collections
    assert raw[0, 0] == .6


def test_projection_display_cannot_fill_missing_domain(tmp_path):
    _, meta, _ = inputs()
    raw = np.array([[.6, .7, .8], [np.nan, .59, np.nan]])
    with pytest.raises(ValueError, match='finite domain'):
        products.plot_geology_projection(raw, meta, tmp_path / 'bad.png', 'bad',
                                         display_values=np.nan_to_num(raw))


def test_rebuild_manifest_marks_main_and_raw_diagnostics(tmp_path):
    report = {'source_excel': 'voxels.xlsx', 'voxel_sheet': 'area1_voxel_predictions',
              'model_role': 'diagnostic',
              'figures': {'prospect_2d_geology_constrained.png': 'main.png',
                          'diagnostics/depth_slices.png': 'raw.png'},
              'geology_products': {'prospect_2d_geology_constrained.png':
                                   {'domain': 'geology', 'aggregation': 'masked_Z_max',
                                    'artifact_role': 'main', 'display_levels': '.60,.70,.80'}}}
    rebuild.write_figure_manifest(tmp_path, report)
    table = pd.read_csv(tmp_path / 'figure_manifest.csv')
    assert table.iloc[0].domain == 'geology'
    assert table.iloc[0].artifact_role == 'main'
    assert table.iloc[0].aggregation == 'masked_Z_max'
    assert table.iloc[1].artifact_role == 'diagnostic'
    assert table.iloc[1].display_levels == '0.50'


@pytest.mark.parametrize('has_geology,has_sheet1', [(False, False), (True, False), (False, True)])
def test_rebuild_integrates_shared_products_without_raw_main_fallback(
        tmp_path, monkeypatch, has_geology, has_sheet1):
    probability, meta, core = inputs()
    monkeypatch.setattr(rebuild, 'load_area_volume_from_excel', lambda area, excel:
                        {'probability_raw': probability, 'voxel_meta': meta,
                         'sheet_name': 'area1_voxel_predictions'})
    monkeypatch.setattr(rebuild.pd, 'read_excel', lambda *args, **kwargs: pd.DataFrame())
    sheet1_frame = pd.DataFrame({'hole_id': ['heldout'], 'mining_area': [1],
                                'x': [698100.], 'y': [4664400.], 'elevation': [200.],
                                'depth_from': [97.5], 'depth_to': [102.5], 'mineralized': [.2]})
    monkeypatch.setattr(rebuild, 'read_drillhole_data',
                        lambda *args: sheet1_frame if has_sheet1 else pd.DataFrame())
    monkeypatch.setattr(rebuild, 'load_observed_orebody_pairs', lambda **kwargs: ([], pd.DataFrame()))
    monkeypatch.setattr(rebuild, '_model_family', lambda pairs:
                        (core.astype(int) if has_geology else None, [], {}, {}))
    build_calls = []

    def build_mask(labels, observed, meta, **kwargs):
        build_calls.append((labels.copy(), observed.copy() if observed is not None else None))
        return {'mask': core, 'details': {'schema_version': 3, 'uses_targets': observed is not None}}

    monkeypatch.setattr(rebuild, 'build_stratiform_geo_mask', build_mask)
    monkeypatch.setattr(rebuild, 'save_geo_mask', lambda *args: None)
    monkeypatch.setattr(rebuild.VoxelPredictionPipeline, 'project_to_2d',
                        lambda self, probability, **kwargs:
                        masked_max_projection(probability, kwargs['voxel_meta']['valid_mask']))
    monkeypatch.setattr(rebuild, 'plot_2d_prospect_slice', lambda *args, **kwargs: None)
    monkeypatch.setattr(rebuild, 'plot_depth_slices', lambda *args, **kwargs: None)
    monkeypatch.setattr(rebuild, '_plot_isosurfaces', lambda *args, **kwargs: None)
    monkeypatch.setattr(rebuild, '_plot_voxels', lambda *args, **kwargs: None)
    calls = []

    def writer(area, probability, meta, mask, directory, excel, sheet, **kwargs):
        calls.append(mask.copy())
        return {'figures': {}, 'audit_path': 'audit.json', 'domains': {'geology': mask}}

    monkeypatch.setattr(rebuild, 'write_geology_products', writer)
    report = rebuild.rebuild_area(1, tmp_path / 'source.xlsx', tmp_path / 'output')
    if has_geology or has_sheet1:
        assert report['main_projection'] == 'prospect_2d_voxel_component_constrained_max.png'
        assert report['main_projection_status'] == 'available'
        np.testing.assert_array_equal(calls[0], core)
        assert bool(build_calls[0][0].any()) == has_geology
        assert (build_calls[0][1] is not None) == has_sheet1
        if has_sheet1:
            assert build_calls[0][1][0, 0, 2]
            assert report['sheet1_evidence']['retained_holes'] == 1
    else:
        assert report['main_projection'] is None
        assert report['main_projection_status'] == 'unavailable_no_geology'
        assert not calls


def test_controlled_boundary_removes_geology_not_raw_probabilities():
    probability, meta, core = inputs()
    controls = np.zeros(probability.shape[1:], dtype=bool)
    controls[0, 0] = True
    domains = interpretation_domains(probability, meta, core, 100., controls)
    assert domains['geology'].sum() == 1
    assert domains['geology'][0, 0, 0]
    assert not domains['geology'][0, 0, 1]
    assert domains['boundary_removed'][0, 0, 1]
    assert domains['prediction'][0, 0, 1]
    assert probability[0, 0, 1] == .7


def test_area2_geometry_writer_uses_adaptive_boundary_policy(tmp_path, monkeypatch):
    probability, meta, core = inputs()
    meta['spacing'] = (25., 25., 5.)
    mock_renderers(monkeypatch)
    products.write_geology_products(2, probability, meta, core, tmp_path,
        'source.xlsx', 'area2_voxel_predictions')
    audit = json.loads((tmp_path / 'geology_product_audit.json').read_text(encoding='utf-8'))
    assert audit['boundary_band_m'] == 50.
    assert audit['mask_policy']['lateral_gap_m'] == 75.


def test_drillhole_marker_uses_low_raw_value_without_filling_geological_gap(tmp_path, monkeypatch):
    probability, meta, core = inputs()
    probability[0, 1, 0] = .25
    mock_renderers(monkeypatch)
    result = products.write_geology_products(1, probability, meta, core, tmp_path,
        'source.xlsx', 'area1_voxel_predictions', borehole_points=pd.DataFrame({'x': [698000.], 'y': [4664450.]}))
    holes = pd.read_excel(tmp_path / 'drillhole_projection_probability.xlsx')
    assert holes.probability.iloc[0] == .25
    assert holes.source.iloc[0] == 'support_Z_max'
    assert not result['domains']['geology'][0, 1, 0]
    assert len([name for name in result['figures'] if name.startswith('prospect_2d')]) == 1


def test_drillhole_without_support_uses_explicit_inference_diagnostic(tmp_path, monkeypatch):
    probability, meta, core = inputs()
    mock_renderers(monkeypatch)
    products.write_geology_products(1, probability, meta, core, tmp_path, 'source.xlsx',
        'area1_voxel_predictions', borehole_points=pd.DataFrame({'x': [698050.], 'y': [4664400.]}))
    holes = pd.read_excel(tmp_path / 'drillhole_projection_probability.xlsx')
    assert holes.probability.iloc[0] == .7
    assert holes.source.iloc[0] == 'inference_Z_max_diagnostic'


def test_all_controls_keep_hole_identity_and_outside_domain_missing(tmp_path, monkeypatch):
    probability, meta, core = inputs()
    mock_renderers(monkeypatch)
    controls = pd.DataFrame({'hole_id': ['low', 'high', 'outside'],
                             'x': [698000., 698050., 699000.],
                             'y': [4664450., 4664400., 4664400.]})
    products.write_geology_products(1, probability, meta, core, tmp_path,
        'source.xlsx', 'area1_voxel_predictions', borehole_points=controls)
    holes = pd.read_excel(tmp_path / 'drillhole_projection_probability.xlsx')
    assert list(holes.hole_id) == ['low', 'high', 'outside']
    assert np.isnan(holes.probability.iloc[2])
    assert holes.source.iloc[2] == 'outside_inference_domain'
    report = json.loads((tmp_path / 'geology_product_audit.json').read_text(encoding='utf-8'))
    assert report['borehole_controls'] == 3
    assert report['borehole_finite_probabilities'] == 2


def test_archive_only_exact_superseded_figures_and_preserve_data(tmp_path):
    directory = tmp_path / 'area1'
    directory.mkdir()
    old = directory / 'prospect_2d_voxel_valid_max.png'
    old.write_bytes(b'old figure')
    kept = ['prospect_2d_voxel_component_constrained_max.png', 'voxel_predictions.xlsx',
            'valid_mask.npz', 'my_prospect_2d_voxel_valid_max.png', 'last_model_voxel.pt']
    for name in kept:
        (directory / name).write_bytes(b'keep')
    records = archive_superseded_figures(directory)
    assert len(records) == 1
    assert not old.exists()
    assert all((directory / name).read_bytes() == b'keep' for name in kept)
    backup = Path(records[0]['backup'])
    assert backup.read_bytes() == b'old figure'
    assert directory not in backup.parents
    assert (backup.parent / 'archive_manifest.json').exists()
    assert archive_superseded_figures(directory) == []
