import os

import numpy as np
import pandas as pd
import pytest
import torch

from ACAWLR.data_utils import DRILLHOLE_PATH, read_drillhole_data
from ACAWLR.grade_data import (
    GRADE_HIGH_CUTOFF_PCT,
    build_grade_prior,
    build_oof_grade_prior,
    classify_grade,
    load_grade_data,
    rasterize_grade_intersections,
)
from ACAWLR.networks import ASPNN
from ACAWLR.utils import ACAWLR_VoxelTrainer
from ACAWLR.voxel_prediction import (
    ENVELOPE_THRESHOLDS,
    MINERALIZATION_DECISION_THRESHOLD,
    PRIMARY_ENVELOPE_THRESHOLD,
    build_probability_envelopes,
)


@pytest.fixture(scope='module')
def real_grade_data():
    if not os.path.exists(DRILLHOLE_PATH):
        pytest.skip('real grade workbook unavailable')
    collar = read_drillhole_data(DRILLHOLE_PATH)
    return load_grade_data(DRILLHOLE_PATH, collar)


def test_grade_class_boundary_is_high():
    assert GRADE_HIGH_CUTOFF_PCT == 0.01
    assert classify_grade(0.0099) == 'low'
    assert classify_grade(0.01) == 'high'


def test_real_grade_contract_and_qc(real_grade_data):
    d = real_grade_data['diagnostics']
    assert d['vertex_rows'] == 154
    assert d['quarantined_vertex_rows'] == 8
    assert d['intersection_rows'] == 43
    assert d['valid_intersections'] == 42
    assert d['matched_hole_ratio'] == 1.0
    corrected = real_grade_data['intersections'].query("corrections != ''")
    assert corrected.iloc[0]['top_z_m'] == pytest.approx(336.922)
    incomplete = real_grade_data['intersections'].query("qc_status != 'valid'")
    assert 'incomplete_triplet' in incomplete.iloc[0]['qc_flags']


def _meta(shape=(6, 4, 4)):
    return {
        'raw_shape': shape, 'shape': shape,
        'origin': (0.0, 0.0, 0.0), 'spacing': (10.0, 10.0, 5.0),
        'x_coords': np.arange(shape[2]) * 10.0 + 5.0,
        'y_coords': np.arange(shape[1]) * 10.0 + 5.0,
        'z_coords': np.arange(shape[0]) * 5.0 + 2.5,
    }


def test_grade_interval_rasterization_uses_top_down_thickness():
    frame = pd.DataFrame([{
        'qc_status': 'valid', 'x': 5.0, 'y': 5.0,
        'top_z_m': 20.0, 'bottom_z_m': 10.0, 'grade_pct': 0.02,
    }])
    result = rasterize_grade_intersections(frame, _meta())
    assert result['grade_observed_mask'][:, 0, 0].sum() == 2
    assert np.allclose(result['grade_target_grid'][2:4, 0, 0], 0.02)
    assert result['grade_support_weight'][2:4, 0, 0].sum() == pytest.approx(10.0)


def test_oof_prior_excludes_requested_hole():
    frame = pd.DataFrame([
        {'qc_status': 'valid', 'area_id': 1, 'hole_id_norm': 'a',
         'x': 5.0, 'y': 5.0, 'top_z_m': 20.0, 'bottom_z_m': 10.0, 'grade_pct': 0.01},
        {'qc_status': 'valid', 'area_id': 1, 'hole_id_norm': 'b',
         'x': 25.0, 'y': 25.0, 'top_z_m': 20.0, 'bottom_z_m': 10.0, 'grade_pct': 0.03},
    ])
    all_prior = build_grade_prior(frame, _meta())
    excluded = build_grade_prior(frame, _meta(), exclude_hole_keys={(1, 'b')})
    assert (1, 'b') in all_prior['source_holes']
    assert (1, 'b') not in excluded['source_holes']
    assert not np.allclose(all_prior['grade_prior'], excluded['grade_prior'])
    cross_fitted = build_oof_grade_prior(frame, _meta())
    b_raster = rasterize_grade_intersections(
        frame[frame['hole_id_norm'] == 'b'], _meta())
    b_mask = b_raster['grade_observed_mask']
    assert np.allclose(
        cross_fitted['grade_prior'][b_mask], excluded['grade_prior'][b_mask])
    assert cross_fitted['prior_mode'] == 'cross_fitted_at_observed_voxels'


def test_grade_head_outputs_positive_mean_and_finite_variance():
    model = ASPNN(geo_channels=2, base_channels=4, n_levels=1,
                  n_coefficients=2, use_attention_fusion=False)
    geo = torch.randn(1, 2, 6, 6, 6)
    prior = torch.zeros(1, 3, 6, 6, 6)
    logits, (mu, log_sigma) = model(
        geo, return_logits=True, return_grade=True, grade_prior=prior)
    assert logits.shape == mu.shape == log_sigma.shape
    assert torch.all(mu >= 0)
    assert torch.isfinite(log_sigma).all()


def test_masked_grade_loss_ignores_unobserved_values():
    mu = torch.tensor([[[[[0.02, 99.0]]]]])
    log_sigma = torch.zeros_like(mu)
    target = torch.tensor([[[[[0.01, -999.0]]]]])
    mask = torch.tensor([[[[[True, False]]]]])
    support = torch.ones_like(mu)
    loss, _ = ACAWLR_VoxelTrainer._masked_grade_loss(
        mu, log_sigma, target, mask, support)
    changed = target.clone(); changed[..., 1] = 1e9
    loss_changed, _ = ACAWLR_VoxelTrainer._masked_grade_loss(
        mu, log_sigma, changed, mask, support)
    assert torch.allclose(loss, loss_changed)


def test_probability_envelopes_use_raw_thresholds_and_component_rule():
    assert MINERALIZATION_DECISION_THRESHOLD == 0.20
    assert PRIMARY_ENVELOPE_THRESHOLD == 0.60
    assert ENVELOPE_THRESHOLDS == (0.60, 0.65, 0.70)
    probability = np.zeros((4, 4, 4), dtype=np.float32)
    probability[:2, :2, :2] = 0.75  # exactly 8 connected voxels
    probability[3, 3, 3] = 0.9       # too small, unsupported
    result = build_probability_envelopes(probability, _meta((4, 4, 4)))
    assert result['components'][0.60]['mask'].sum() == 8
    assert not result['components'][0.60]['mask'][3, 3, 3]
    support = np.zeros_like(probability, dtype=bool); support[3, 3, 3] = True
    supported = build_probability_envelopes(probability, _meta((4, 4, 4)), support)
    assert supported['components'][0.60]['mask'][3, 3, 3]
    assert np.all(result['components'][0.70]['mask'] <= result['components'][0.60]['mask'])
