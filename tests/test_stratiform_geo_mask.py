import numpy as np
import pytest

from ACAWLR.geo_modeling.stratiform_mask import (
    build_stratiform_geo_mask,
    load_geo_mask_for,
    save_geo_mask,
)


def _meta(nz=20, ny=6, nx=8):
    return {
        'x_coords': np.arange(nx) * 50.0,
        'y_coords': np.arange(ny) * 50.0,
        'z_coords': np.arange(nz) * 5.0 + 100.0,
        'spacing': (50.0, 50.0, 5.0),
    }


def test_geo_mask_limits_columns_to_layer_and_widens_by_observed_thickness():
    meta = _meta()
    layer = np.zeros((20, 6, 8), dtype=np.int32)
    layer[8:10, :, :6] = 1                      # 10 m GemPy layer, x<6 only
    target = np.zeros_like(layer)
    target[6:12, 2, 2] = 1                      # 30 m observed run
    result = build_stratiform_geo_mask(layer, target, meta, z_buffer_m=0.0)
    mask = result['mask']
    assert not mask[:, :, 6:].any()             # outside layer footprint
    assert mask[:, :, :6].any(axis=0).all()
    column = mask[:, 2, 2]
    assert column.sum() == 6                    # 30 m band around centre 142.5
    assert not mask[:3].any() and not mask[-3:].any()
    assert result['details']['uses_targets'] is True


def test_geo_mask_keeps_stacked_layers_separate_and_never_drops_observed_ore():
    meta = _meta()
    layer = np.zeros((20, 6, 8), dtype=np.int32)
    layer[2:4, :, :6] = 1                       # lower orebody
    layer[15:17, :, :6] = 2                     # upper orebody, 55 m gap
    target = np.zeros_like(layer)
    target[2:4, 1, 1] = 1
    target[9, 4, 7] = 1                         # observed ore outside layer
    result = build_stratiform_geo_mask(layer, target, meta, z_buffer_m=0.0)
    mask = result['mask']
    assert not mask[6:13, 1, 1].any()           # gap between layers stays out
    assert mask[2:4, 1, 1].all() and mask[15:17, 1, 1].all()
    assert mask[9, 4, 7]
    assert (target.astype(bool) & ~mask).sum() == 0
    assert result['details']['observed_voxels_outside_gempy_band_retained'] == 1


def test_geo_mask_without_targets_uses_gempy_thickness_only():
    meta = _meta()
    layer = np.zeros((20, 6, 8), dtype=np.int32)
    layer[8:10] = 1
    result = build_stratiform_geo_mask(layer, None, meta, z_buffer_m=0.0)
    assert result['mask'].sum(axis=0).max() == 2
    assert result['details']['uses_targets'] is False


def test_geo_mask_expands_each_layer_without_filling_vertical_gap():
    meta = _meta(nz=24)
    layer = np.zeros((24, 6, 8), dtype=np.int32)
    layer[3:5, :, :6] = 1
    layer[15:17, :, :6] = 2
    target = np.zeros_like(layer)
    target[2:8, 2, 2] = 1
    target[14:20, 3, 3] = 1
    result = build_stratiform_geo_mask(layer, target, meta, z_buffer_m=0.0)
    column = result['mask'][:, 2, 2]
    assert column[3:5].all()
    assert not column[8:13].any()
    assert result['details']['vertical_layers'] == 2
    assert result['details']['preserves_vertical_gaps'] is True


def test_geo_mask_lateral_idw_does_not_create_vertical_bridge():
    meta = _meta(nz=20)
    layer = np.zeros((20, 6, 8), dtype=np.int32)
    layer[6:8, :, :6] = 1
    layer[12:14, :, :6] = 2
    target = np.zeros_like(layer)
    target[4:10, 1, 1] = 1
    target[10:16, 4, 4] = 1
    result = build_stratiform_geo_mask(layer, target, meta, z_buffer_m=0.0)
    for y, x in ((2, 2), (3, 3)):
        assert not result['mask'][9, y, x]
        assert result['mask'][6:8, y, x].all()
        assert result['mask'][12:14, y, x].all()


def test_geo_mask_connects_short_same_layer_xy_gap_without_growing_outer_edge():
    meta = _meta(ny=9, nx=12)
    layer = np.zeros((20, 9, 12), dtype=np.int32)
    layer[7:9, 1:8, 1:11] = 4
    layer[:, :, 5] = 0
    result = build_stratiform_geo_mask(layer, None, meta, z_buffer_m=0.)
    assert result['mask'][7:9, 4, 5].all()
    assert not result['mask'][:, :, 0].any()
    assert not result['mask'][:, :, -1].any()
    assert result['details']['lateral_interpolated_columns'] > 0
    disconnected = build_stratiform_geo_mask(
        layer, None, meta, z_buffer_m=0., lateral_gap_m=0.)
    assert not disconnected['mask'][:, 4, 5].any()


def test_geo_mask_layers_keep_object_identity_where_lower_layer_pinches_out():
    from scipy.ndimage import label

    meta = _meta(ny=9, nx=12)
    layer = np.zeros((20, 9, 12), dtype=np.int32)
    layer[3:5, 1:8, 1:11] = 2
    layer[13:15, 1:8, 1:11] = 9
    layer[3:5, :, 5] = 0
    result = build_stratiform_geo_mask(layer, None, meta, z_buffer_m=0.)
    assert result['mask'][3:5, 4, 5].all()
    assert result['mask'][13:15, 4, 5].all()
    assert not result['mask'][6:12, 4, 5].any()
    assert result['details']['vertical_layers'] == 2
    _, components = label(result['mask'])
    assert components == 2


def test_geo_mask_thick_observed_layers_cannot_close_protected_gap():
    meta = _meta(nz=30)
    layer = np.zeros((30, 6, 8), dtype=np.int32)
    layer[3:5] = 1
    layer[18:20] = 2
    target = np.zeros_like(layer)
    target[0:10, 1, 1] = 1
    target[15:28, 4, 4] = 1
    result = build_stratiform_geo_mask(
        layer, target, meta, z_buffer_m=30., min_vertical_gap_m=15.)
    assert not result['mask'][10:13, 2, 2].any()
    assert (target.astype(bool) & ~result['mask']).sum() == 0
    assert result['details']['protected_gap_voxels'] > 0


def test_geo_mask_records_observed_evidence_conflicting_with_gap():
    meta = _meta()
    layer = np.zeros((20, 6, 8), dtype=np.int32)
    layer[3:5] = 1
    layer[13:15] = 2
    target = np.zeros_like(layer)
    target[8, 2, 2] = 1
    result = build_stratiform_geo_mask(layer, target, meta)
    assert result['mask'][8, 2, 2]
    assert result['details']['observed_voxels_in_protected_gap'] == 1
    assert not result['details']['preserves_vertical_gaps']


def test_geo_mask_empty_layer_is_valid_and_keeps_exact_observations():
    meta = _meta()
    layer = np.zeros((20, 6, 8), dtype=np.int32)
    empty = build_stratiform_geo_mask(layer, None, meta)
    assert not empty['mask'].any()
    assert empty['details']['vertical_layers'] == 0
    target = layer.copy()
    target[7, 2, 2] = 1
    observed = build_stratiform_geo_mask(layer, target, meta)
    np.testing.assert_array_equal(observed['mask'], target > 0)


@pytest.mark.parametrize('parameter', [{'z_buffer_m': -1.}, {'lateral_gap_m': np.nan},
                                     {'idw_neighbours': 0}, {'min_vertical_gap_m': -1.}])
def test_geo_mask_rejects_invalid_physical_parameters(parameter):
    with pytest.raises(ValueError, match='invalid stratiform'):
        build_stratiform_geo_mask(np.zeros((20, 6, 8)), None, _meta(), **parameter)


def test_geo_mask_projected_coordinate_mismatch_is_not_relative_tolerance(tmp_path):
    meta = _meta()
    meta['x_coords'] += 700000.
    meta['y_coords'] += 4660000.
    layer = np.zeros((20, 6, 8), dtype=np.int32)
    layer[8:10] = 1
    result = build_stratiform_geo_mask(layer, None, meta)
    path = save_geo_mask(tmp_path / 'projected.npz', result, meta)
    mask, reason = load_geo_mask_for(path, layer.shape, meta['x_coords'],
                                    meta['y_coords'] + 7., meta['z_coords'])
    assert mask is None and 'y_coords mismatch' in reason


def test_geo_mask_keeps_anisotropic_gap_in_governed_render_field():
    from ACAWLR.voxel_diagnostics import build_governed_envelope_field

    meta = _meta(nz=30, ny=9, nx=12)
    layer = np.zeros((30, 9, 12), dtype=np.int32)
    layer[4:8, 1:8, 1:11] = 1
    layer[18:22, 1:8, 1:11] = 2
    result = build_stratiform_geo_mask(layer, None, meta, z_buffer_m=0.)
    probability = np.full(layer.shape, .9, dtype=np.float32)
    governed = build_governed_envelope_field(
        probability, meta['spacing'], np.zeros_like(probability),
        thresholds=(.6, .7, .8), geometry_mask=result['mask'],
        min_component_voxels=1, min_xy_extent_m=0.)
    assert not governed['render_field'][8:18].any()
    assert governed['render_field'][4:8].max() > .6
    assert governed['render_field'][18:22].max() > .6


def test_geo_mask_roundtrip_pads_and_rejects_mismatched_grid(tmp_path):
    meta = _meta()
    layer = np.zeros((20, 6, 8), dtype=np.int32)
    layer[8:10, :, :6] = 1
    result = build_stratiform_geo_mask(layer, None, meta)
    path = save_geo_mask(tmp_path / 'geo.npz', result, meta)
    padded, info = load_geo_mask_for(path, (24, 8, 8), meta['x_coords'],
                                     meta['y_coords'], meta['z_coords'])
    assert padded.shape == (24, 8, 8)
    assert padded.sum() == result['mask'].sum()
    assert not padded[20:].any() and not padded[:, 6:].any()
    assert info['path'] == str(path)
    missing, reason = load_geo_mask_for(path, (24, 8, 8), meta['x_coords'] + 7.0,
                                        meta['y_coords'], meta['z_coords'])
    assert missing is None and 'x_coords' in reason
    missing, reason = load_geo_mask_for(tmp_path / 'none.npz', (20, 6, 8),
                                        meta['x_coords'], meta['y_coords'],
                                        meta['z_coords'])
    assert missing is None and reason == 'missing_geo_mask_artifact'
