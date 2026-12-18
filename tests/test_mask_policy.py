import numpy as np
import pytest

from ACAWLR.geo_modeling.mask_policy import (
    resolve_interpretation_mask_policy, stratiform_mask_kwargs,
)
from ACAWLR.geo_modeling.stratiform_mask import build_stratiform_geo_mask
from ACAWLR.voxel_output_contract import interpretation_domains


def test_area2_policy_uses_physical_grid_and_caps_support():
    meta = {'spacing': np.array([25., 25., 5.])}
    policy = resolve_interpretation_mask_policy(2, meta)
    assert policy['boundary_m'] == 50.
    assert policy['lateral_gap_m'] == 75.
    assert policy['z_buffer_m'] == 5.
    assert policy['min_vertical_gap_m'] == 5.
    assert policy['affects_training_labels'] is False
    assert stratiform_mask_kwargs(policy) == {
        'lateral_gap_m': 75., 'z_buffer_m': 5., 'min_vertical_gap_m': 5.,
        'xy_extension_m': 0.,
        'observed_lateral_max_m': 600., 'observed_lateral_width_m': 50.,
        'observed_lateral_vertical_m': 60., 'observed_lateral_slope': .2}


def test_other_area_keeps_legacy_mask_defaults():
    policy = resolve_interpretation_mask_policy(1, {'spacing': [50., 50., 5.]})
    assert policy['policy'] == 'unchanged_default_post_inference_geometry'
    assert policy['boundary_m'] == 100.
    assert policy['lateral_gap_m'] == 100.


def test_area2_policy_adapts_resolution_without_exceeding_bandwidth():
    policy = resolve_interpretation_mask_policy('2', {'spacing': [50., 50., 10.]})
    assert policy['boundary_m'] == 75.
    assert policy['lateral_gap_m'] == 75.
    assert policy['z_buffer_m'] == 10.
    assert policy['min_vertical_gap_m'] == 10.


@pytest.mark.parametrize('spacing', [[0., 25., 5.], [25., np.nan, 5.], [25., 25.]])
def test_mask_policy_rejects_invalid_spacing(spacing):
    with pytest.raises(ValueError):
        resolve_interpretation_mask_policy(2, {'spacing': spacing})


def test_area2_boundary_is_narrower_without_changing_raw_probability():
    probability = np.full((2, 9, 9), .7)
    mask = np.ones_like(probability, dtype=bool)
    meta = {'spacing': [25., 25., 5.], 'inference_domain_mask': mask, 'valid_mask': mask}
    controls = np.zeros((9, 9), dtype=bool)
    controls[0, 0] = True
    adaptive = interpretation_domains(probability, meta, mask, 50., controls)
    previous = interpretation_domains(probability, meta, mask, 100., controls)
    assert adaptive['geology'].sum() > previous['geology'].sum()
    assert adaptive['geology'][:, 0, 0].all()
    assert not adaptive['geology'][:, 0, 1:].any()
    np.testing.assert_array_equal(probability, np.full((2, 9, 9), .7))


def test_area2_parameterized_mask_preserves_vertical_gap():
    labels = np.zeros((9, 5, 5), dtype=int)
    labels[2, 1:4, 1:4] = 1
    labels[6, 1:4, 1:4] = 2
    meta = {'spacing': [25., 25., 5.], 'x_coords': np.arange(5) * 25.,
            'y_coords': np.arange(5) * 25., 'z_coords': np.arange(9) * 5.}
    policy = resolve_interpretation_mask_policy(2, meta)
    result = build_stratiform_geo_mask(labels, None, meta, **stratiform_mask_kwargs(policy))
    assert result['mask'][2, 2, 2] and result['mask'][6, 2, 2]
    assert not result['mask'][4, 2, 2]
    assert result['details']['preserves_vertical_gaps']
