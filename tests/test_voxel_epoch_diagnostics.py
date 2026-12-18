import numpy as np
import pytest
import torch

from ACAWLR.conservation_layer import ConservationLoss
from ACAWLR.utils import ACAWLR_VoxelTrainer, AdaptiveFocalLoss
from ACAWLR.voxel_prediction_config import (
    PRODUCTION_THRESHOLD, REPORT_FROZEN_THRESHOLD, ENVELOPE_THRESHOLDS,
)
from ACAWLR.voxel_prediction_pipeline import VoxelPredictionPipeline
from ACAWLR.visual.threshold_reporting import select_report_threshold


@pytest.mark.parametrize('area', [1, 2, 3])
def test_production_and_report_use_user_frozen_threshold_not_display_levels(area):
    import pandas as pd

    frame = pd.DataFrame({
        'mining_area': [area, area], 'hole_id': ['A', 'B'],
        'x': [0., 1000.], 'y': [0., 500.],
        'z_top_absolute': [100., 110.], 'z_bottom_absolute': [0., 10.],
        'depth_from': [0., 0.], 'depth_to': [100., 100.],
        'target': [0., 1.], 'feature': [1., 2.],
    })
    pipeline = VoxelPredictionPipeline(['feature'], use_interval_voxel=True, n_levels=1)
    decision = pipeline._resolve_voxel_decision(
        frame, area, x_range=(0., 1000.), y_range=(0., 500.), pad_to=2)
    assert decision['production_threshold'] == PRODUCTION_THRESHOLD == .60
    assert decision['production_threshold_source'] == 'uniform_production_threshold'
    report, source = select_report_threshold(
        {'threshold_info': {'validation_value': .3, 'calibration_allowed': True,
                            'validation_source': 'validation_f1', 'selection_score': .8}},
        decision['production_threshold'], REPORT_FROZEN_THRESHOLD)
    assert report == .60
    assert source == 'configured_report_frozen'
    assert ENVELOPE_THRESHOLDS == (.5, .7, .9)


@pytest.mark.parametrize('wrapped', [False, True])
def test_bce_log_reports_real_pos_weight_not_fallback_focal_alpha(tmp_path, wrapped):
    trainer = ACAWLR_VoxelTrainer(
        torch.nn.Conv3d(1, 1, 1), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path), class_weights=[3.125])
    if wrapped:
        trainer.criterion = ConservationLoss(cls_loss=trainer.criterion)
        trainer.use_conservation_loss = True
    assert trainer._classification_log_fields() == 'loss=BCE pos_weight=3.125'


def test_actual_focal_log_uses_wrapped_adaptive_alpha(tmp_path):
    trainer = ACAWLR_VoxelTrainer(
        torch.nn.Conv3d(1, 1, 1), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path))
    trainer.criterion = ConservationLoss(cls_loss=AdaptiveFocalLoss(alpha=.65))
    trainer.use_conservation_loss = True
    assert trainer._classification_log_fields() == 'loss=adaptive_focal focal_alpha=0.650'


def test_full_grid_epoch_reports_prevalence_prediction_collapse_and_scheduler(tmp_path, capsys):
    trainer = ACAWLR_VoxelTrainer(
        torch.nn.Conv3d(1, 1, 1), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path), class_weights=[3.125],
        classification_loss_weight=.65,
        scheduler_params={'reduce_monitor': 'val_ap'})
    trainer.criterion = ConservationLoss(cls_loss=trainer.criterion)
    trainer.use_conservation_loss = True
    trainer.validation_mode = 'full_grid'
    trainer.validation_support = {'ok': True}
    trainer.decision_threshold = .3
    trainer.validation_geo = None
    trainer.validation_target = np.zeros((1, 1, 192), dtype=np.float32)
    trainer.validation_target[..., :51] = 1.
    trainer.validation_meta = {
        'classification_observation_mask': np.ones((1, 1, 192), dtype=bool)}
    trainer.predict_grid = lambda *_args, **_kwargs: np.full((1, 1, 192), .6)
    trainer.train_epoch = lambda _loader: .8
    trainer.last_train_loss_components = {'thin_observed_voxels': 4273}
    trainer.export_training_log = lambda: None
    trainer.train([], [], n_epochs=1, print_freq=1)
    output = capsys.readouterr().out
    assert 'loss=BCE pos_weight=3.125' in output
    assert 'focal_alpha=' not in output
    assert 'thin_obs_visits=4273' in output
    assert 'AP_base=0.2656' in output
    assert 'pred_pos=192/192(all_positive)' in output
    assert 'BCE_unweighted' in output
    assert 'scheduler_monitor_configured=' not in output
    assert 'lr_hold_reason=none' not in output
    assert trainer.last_scheduler_info['value'] == pytest.approx(-51 / 192)
    assert trainer.scheduler.mode == 'min'
    assert trainer.last_full_grid_validation['probability_std'] == pytest.approx(0., abs=1e-6)
    assert trainer.last_full_grid_validation['brier_baseline'] == pytest.approx((51/192)*(141/192))


def test_presence_loss_has_finite_zero_and_one_fraction_gradients(tmp_path):
    trainer = ACAWLR_VoxelTrainer(
        torch.nn.Conv3d(1, 1, 1), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path),
        mineralized_thickness_constraints={'enabled': True, 'presence_consistency_weight': 1.})
    logits = torch.zeros((1, 1, 1, 1, 2), requires_grad=True)
    fraction = torch.tensor([[[[[0., 1.]]]]], requires_grad=True)
    target = torch.full_like(fraction, .4)
    loss, _, _, _ = trainer._mineralized_thickness_constraint_loss(
        logits, fraction, target, torch.ones_like(target, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(fraction.grad).all()
    assert torch.isfinite(logits.grad).all()
