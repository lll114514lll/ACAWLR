import numpy as np
import pytest
from PIL import Image
import matplotlib.pyplot as plt

from ACAWLR.visualize_mask_ppt import _draw_mask_occupancy, _mask_occupancy_points, _plot_occupancy


def mask_item(mask):
    return {'area': 2, 'mask': mask, 'spacing': np.array([50., 50., 5.]),
            'x': 708000. + np.arange(mask.shape[2])*50.,
            'y': 4671000. + np.arange(mask.shape[1])*50.,
            'z': 500. + np.arange(mask.shape[0])*5.}


def test_single_voxel_is_plotted_at_native_centre():
    points = _mask_occupancy_points(mask_item(np.ones((1, 1, 1), dtype=bool)))
    assert points.shape == (1, 3)
    np.testing.assert_allclose(points[0], [0., 0., 500.])


def test_all_occupied_voxels_are_plotted_without_mutation():
    item = mask_item(np.ones((2, 2, 2), dtype=bool))
    before = item['mask'].copy()
    points = _mask_occupancy_points(item)
    assert len(points) == 8
    np.testing.assert_array_equal(item['mask'], before)


def test_empty_vertical_layers_are_not_filled():
    mask = np.zeros((5, 1, 1), dtype=bool)
    mask[0] = mask[-1] = True
    points = _mask_occupancy_points(mask_item(mask))
    assert len(points) == 2
    np.testing.assert_array_equal(points[:, 2], [500., 520.])


def test_large_surface_is_not_subsampled():
    mask = np.ones((1, 121, 121), dtype=bool)
    points = _mask_occupancy_points(mask_item(mask))
    assert mask.sum() > 14000
    assert len(points) == mask.sum()


@pytest.mark.parametrize('kind', ['empty', 'spacing', 'coordinates'])
def test_invalid_mask_geometry_is_rejected(kind):
    item = mask_item(np.ones((2, 2, 2), dtype=bool))
    if kind == 'empty':
        item['mask'][:] = False
    elif kind == 'spacing':
        item['spacing'][0] = 0
    else:
        item['x'][1] += 10
    with pytest.raises(ValueError):
        _mask_occupancy_points(item)


def test_ppt_export_preserves_native_occupancy(tmp_path):
    item = mask_item(np.ones((2, 2, 2), dtype=bool))
    path = tmp_path / 'occupancy.png'
    audit = _plot_occupancy(item, path)
    assert audit['occupied_voxels'] == 8
    assert audit['point_subsampling'] is False
    assert audit['mask_dilation'] is False
    assert audit['plotted_voxel_centres'] == 8
    assert audit['marker_area_pt2'] > 2.2
    assert audit['marker_alpha'] > .42
    with Image.open(path) as image:
        assert image.width > 2000
        image.verify()


def test_focus_changes_camera_only_not_mask_geometry():
    mask = np.zeros((10, 20, 20), dtype=bool)
    mask[3:6, 8:11, 8:11] = True
    item = mask_item(mask)
    fig = plt.figure()
    try:
        full = fig.add_subplot(121, projection='3d')
        focused = fig.add_subplot(122, projection='3d')
        first = _draw_mask_occupancy(full, item)
        second = _draw_mask_occupancy(focused, item, focus_mask=True)
        np.testing.assert_array_equal(first, second)
        assert np.ptp(focused.get_xlim()) < np.ptp(full.get_xlim())
        assert np.ptp(focused.get_ylim()) < np.ptp(full.get_ylim())
    finally:
        plt.close(fig)


def test_exaggeration_changes_display_aspect_not_native_coordinates():
    item = mask_item(np.ones((5, 4, 4), dtype=bool))
    original = item['mask'].copy()
    fig = plt.figure()
    try:
        normal = fig.add_subplot(121, projection='3d')
        enhanced = fig.add_subplot(122, projection='3d')
        first = _draw_mask_occupancy(normal, item, focus_mask=True)
        second = _draw_mask_occupancy(enhanced, item, focus_mask=True,
                                      vertical_exaggeration=2.5, elevation=14., azimuth=-65.)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(item['mask'], original)
        np.testing.assert_allclose(normal.get_zlim(), enhanced.get_zlim())
        normal_ratio = normal.get_box_aspect()[2]/normal.get_box_aspect()[0]
        enhanced_ratio = enhanced.get_box_aspect()[2]/enhanced.get_box_aspect()[0]
        assert enhanced_ratio == pytest.approx(2.5*normal_ratio)
        assert enhanced.elev == 14. and enhanced.azim == -65.
    finally:
        plt.close(fig)


@pytest.mark.parametrize('scale', [0., -1., np.nan, np.inf])
def test_invalid_vertical_exaggeration_rejected(scale):
    fig = plt.figure()
    try:
        with pytest.raises(ValueError, match='vertical exaggeration'):
            _draw_mask_occupancy(fig.add_subplot(projection='3d'),
                                 mask_item(np.ones((2, 2, 2), bool)), vertical_exaggeration=scale)
    finally:
        plt.close(fig)


def test_export_records_display_only_exaggeration(tmp_path):
    item = mask_item(np.ones((2, 2, 2), dtype=bool))
    audit = _plot_occupancy(item, tmp_path/'enhanced.png',
                            vertical_exaggeration=2.5, elevation=14., azimuth=-65.)
    assert audit['vertical_exaggeration'] == 2.5
    assert audit['camera_elevation_deg'] == 14.
    assert audit['native_coordinates_unchanged']
    assert audit['plotted_voxel_centres'] == item['mask'].sum()
