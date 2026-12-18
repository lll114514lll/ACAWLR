import numpy as np
import pytest

from ACAWLR.geo_modeling.xy_extension import extend_column_profiles
from ACAWLR.visual.probability_display import probability_colormap, projection_view


def test_extension_preserves_vertical_gaps_and_limits_radius():
    mask = np.zeros((10, 13, 13), dtype=bool)
    mask[1:3, 6, 6] = True
    mask[7:9, 6, 6] = True
    original = mask.copy()
    added, audit = extend_column_profiles(mask, {'spacing': (50., 25., 5.)}, 75.)
    assert added[1:3, 6, 7].all()
    assert added[7:9, 6, 7].all()
    assert not added[3:7].any()
    assert not added[:, 6, 8].any()
    assert not added[:, :, [0, -1]].any()
    assert not (added & mask).any()
    np.testing.assert_array_equal(mask, original)
    assert audit['added_columns'] > 0
    assert not audit['uses_probability_or_prior']


def test_extension_excludes_negative_padding_and_inference():
    mask = np.zeros((4, 9, 9), dtype=bool)
    mask[1:3, 4, 4] = True
    negative = np.zeros_like(mask)
    negative[1, 4, 5] = True
    padding = np.zeros_like(mask)
    padding[:, 3, 4] = True
    inference = np.ones_like(mask)
    inference[:, 5, 4] = False
    added, _ = extend_column_profiles(mask,
        {'spacing': (25., 25., 5.), 'padding_mask': padding, 'inference_domain_mask': inference},
        50., negative)
    assert not added[1, 4, 5]
    assert added[2, 4, 5]
    assert not added[:, 3, 4].any()
    assert not added[:, 5, 4].any()


def test_extension_reaches_outer_ring_only_near_controlled_hole():
    mask = np.zeros((3, 8, 8), dtype=bool)
    mask[1, 3, 2] = True
    controls = np.zeros((8, 8), dtype=bool)
    controls[3, 0] = True
    added, audit = extend_column_profiles(
        mask, {'spacing': (25., 25., 5.),
               'interpretation_control_columns': controls}, 50.)
    assert added[1, 3, 0]
    assert not added[:, 0, :].any()
    assert audit['outermost_xy_ring_policy'] == 'allowed_only_within_radius_of_control_columns'


@pytest.mark.parametrize('radius', [-1., float('nan'), float('inf')])
def test_invalid_extension_radius(radius):
    with pytest.raises(ValueError, match='radius'):
        extend_column_profiles(np.zeros((2, 3, 3), dtype=bool), {'spacing': (25., 25., 5.)}, radius)


def test_palette_is_continuous_near_thresholds():
    palette = probability_colormap()
    for threshold in (.6, .7, .8):
        assert np.max(np.abs(np.array(palette(threshold-.001)) - palette(threshold+.001))) < .03


def test_view_fits_area2_and_includes_controls():
    values = np.full((60, 80), np.nan)
    values[20:40, 30:50] = .7
    bounds, size = projection_view(values, np.arange(80)*25., np.arange(60)*25.)
    assert bounds[1] - bounds[0] < 700
    assert bounds[3] - bounds[2] < 700
    assert .7 < size[0]/size[1] < 1.3
