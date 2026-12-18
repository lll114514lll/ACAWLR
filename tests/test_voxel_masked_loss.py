import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from ACAWLR.utils import ACAWLR_VoxelTrainer, AdaptiveFocalLoss
from ACAWLR.voxel_prediction import VoxelPatchDataset
from ACAWLR.voxel_prediction_config import DEFAULT_TRAINING_CONFIG


def test_voxel_patch_returns_valid_mask():
    geo = np.zeros((1, 4, 4, 4), dtype=np.float32)
    target = np.zeros((4, 4, 4), dtype=np.float32)
    target[1, 1, 1] = 1.0
    valid = np.zeros_like(target, dtype=bool)
    valid[1:3, 1:3, 1:3] = True
    dataset = VoxelPatchDataset(
        geo, target, patch_sizes=[(4, 4, 4)], n_samples=1,
        enable_noise=False, valid_mask=valid)

    patch_geo, patch_target, spatial, patch_valid = dataset[0]
    assert patch_geo.shape == (1, 4, 4, 4)
    assert patch_target.shape == patch_valid.shape == (4, 4, 4)
    assert patch_valid.dtype == torch.bool
    assert int(patch_valid.sum()) == int(valid.sum())
    assert spatial.shape == (3,)


def test_masked_loss_ignores_invalid_targets():
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0))
    logits = torch.zeros((1, 1, 2, 2, 2), requires_grad=True)
    target_a = torch.zeros((1, 2, 2, 2))
    target_b = target_a.clone()
    target_b[:, 1, :, :] = 1.0
    valid = torch.zeros((1, 2, 2, 2), dtype=torch.bool)
    valid[:, 0, :, :] = True

    loss_a, count_a = ACAWLR_VoxelTrainer._masked_classification_loss(
        criterion, logits, target_a, valid)
    loss_b, count_b = ACAWLR_VoxelTrainer._masked_classification_loss(
        criterion, logits, target_b, valid)

    assert count_a == count_b == 4
    assert torch.equal(loss_a, loss_b)


def test_masked_loss_supports_adaptive_focal():
    criterion = AdaptiveFocalLoss(alpha=0.65, gamma=1.5)
    logits = torch.zeros((1, 1, 2, 2, 2), requires_grad=True)
    target = torch.zeros((1, 2, 2, 2))
    target[:, 0, 0, 0] = 1.0
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[:, :1, :, :] = True
    loss, count = ACAWLR_VoxelTrainer._masked_classification_loss(
        criterion, logits, target, valid)
    assert count == 4
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_adaptive_focal_defaults_and_dynamic_bounds():
    criterion = AdaptiveFocalLoss()
    assert criterion.get_alpha() == np.float32(0.65)
    assert criterion.alpha_min == 0.65
    assert criterion.alpha_max == 0.99
    production = DEFAULT_TRAINING_CONFIG['aspnn_main']
    assert production['focal_alpha_max'] == 0.75
    bce = torch.tensor([100.0, 0.01])
    target = torch.tensor([1.0, 0.0])
    for _ in range(100):
        criterion.record_batch_statistics(bce, target)
        criterion.update_alpha()
    assert 0.65 - 1e-7 <= criterion.get_alpha() <= 0.99 + 1e-7


def test_masked_focal_ema_uses_only_valid_training_voxels():
    criterion = AdaptiveFocalLoss(momentum=0.0, loss_momentum=0.0)
    logits = torch.tensor([[[[[0.0, 0.0], [100.0, -100.0]]]]], requires_grad=True)
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    valid = torch.tensor([[[[True, True], [False, False]]]])
    ACAWLR_VoxelTrainer._masked_classification_loss(
        criterion, logits, target, valid, update_running_stats=True)
    criterion.update_alpha()
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor(0.0), torch.tensor(1.0))
    assert torch.allclose(criterion.running_loss_pos, expected)
    assert torch.allclose(criterion.running_loss_neg, expected)


def test_masked_focal_validation_does_not_update_ema():
    criterion = AdaptiveFocalLoss()
    criterion.running_loss_pos.fill_(1.25)
    criterion.running_loss_neg.fill_(0.75)
    before = criterion.state_dict()
    logits = torch.zeros((1, 1, 1, 1, 2))
    target = torch.tensor([[[[1.0, 0.0]]]])
    valid = torch.ones_like(target, dtype=torch.bool)
    ACAWLR_VoxelTrainer._masked_classification_loss(
        criterion, logits, target, valid, update_running_stats=False)
    after = criterion.state_dict()
    for key in before:
        assert torch.equal(before[key], after[key])


def test_focal_forward_is_stateless_and_epoch_uses_all_observed_voxels():
    criterion = AdaptiveFocalLoss(momentum=0.0, loss_momentum=0.0)
    target = torch.tensor([1.0, 0.0])
    logits = torch.zeros_like(target)
    before = {name: value.clone() for name, value in criterion.state_dict().items()}
    criterion(logits, target)
    assert all(torch.equal(value, criterion.state_dict()[name])
               for name, value in before.items())
    criterion.record_batch_statistics(torch.tensor([4.0, 2.0]), target)
    criterion.record_batch_statistics(torch.tensor([2.0, 1.0]), target)
    criterion.update_alpha()
    assert criterion.running_loss_pos.item() == pytest.approx(3.0)
    assert criterion.running_loss_neg.item() == pytest.approx(1.5)
    assert criterion.get_alpha() == pytest.approx(2 / 3)
    criterion.record_batch_statistics(torch.tensor([0.1]), torch.tensor([0.0]))
    criterion.update_alpha()
    assert criterion.running_loss_pos.item() == pytest.approx(3.0)
    assert criterion.get_alpha() == pytest.approx(2 / 3)
    assert criterion.state_dict()['_step_count'].item() == 2


def test_thin_constraints_weight_and_preserve_known_boundaries(tmp_path):
    trainer = ACAWLR_VoxelTrainer(
        torch.nn.Conv3d(1, 1, 1), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path),
        thickness_dz=5.0, thickness_spacing=(10.0, 10.0, 5.0),
        mineralized_thickness_constraints={
            'enabled': True, 'thin_example_weight': 2.0,
            'presence_consistency_weight': 0.1,
            'continuity_weight': 0.1,
            'continuity_target_tolerance_fraction': 0.05,
        })
    logits = torch.zeros((1, 1, 1, 1, 3), requires_grad=True)
    predicted = torch.tensor([[[[[0.8, 0.2, 0.8]]]]], requires_grad=True)
    target = torch.tensor([[[[[0.4, 0.0, 0.4]]]]])
    observed = torch.ones_like(target, dtype=torch.bool)
    weights, thin_count = trainer._thin_layer_weights(target, observed)
    assert thin_count == 2
    assert weights[0, 0, 0, 0, 0] == pytest.approx(2.0)
    coupled, presence, continuity, edge_count = \
        trainer._mineralized_thickness_constraint_loss(
            logits, predicted, target, observed)
    # The 0.4↔0 contacts are excluded, so no smooth edge is admitted.
    assert edge_count == 0
    assert continuity == pytest.approx(0.0)
    assert presence > 0
    coupled.backward()
    assert logits.grad.abs().sum() > 0


def test_sub_voxel_layer_preserves_nontrivial_presence_gradient(tmp_path):
    trainer = ACAWLR_VoxelTrainer(
        torch.nn.Conv3d(1, 1, 1), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path),
        thickness_dz=5.0, thickness_spacing=(10.0, 10.0, 5.0),
        mineralized_thickness_constraints={
            'enabled': True, 'presence_consistency_weight': 1.0,
            'thin_candidate_min_fraction': 0.05,
            'thin_candidate_max_fraction': 0.999})
    logits = torch.zeros((1, 1, 1, 1, 1), requires_grad=True)
    fraction = torch.full_like(logits, 0.04, requires_grad=True)
    observed = torch.ones_like(logits, dtype=torch.bool)
    total, presence, _, _ = trainer._mineralized_thickness_constraint_loss(
        logits, fraction, fraction.detach(), observed)
    assert presence.item() > 0.0
    total.backward()
    assert logits.grad.item() < 0.0


def test_thickness_regression_uses_dz_independent_occupancy_space():
    prediction = torch.tensor([[[[[0.3, 0.9]]]]], requires_grad=True)
    target = torch.tensor([[[[[0.2, 0.8]]]]])
    observed = torch.ones_like(target, dtype=torch.bool)
    loss, count = ACAWLR_VoxelTrainer._masked_thickness_loss(
        prediction, target, observed, beta=0.1)
    assert count == 2
    expected = torch.nn.functional.smooth_l1_loss(
        prediction, target, beta=0.1)
    assert loss.item() == pytest.approx(expected.item())
    for dz in (5.0, 35.0):
        reconstructed_fraction = (prediction * dz) / dz
        other_loss, _ = ACAWLR_VoxelTrainer._masked_thickness_loss(
            reconstructed_fraction, target, observed, beta=0.1)
        assert other_loss.item() == pytest.approx(loss.item())
    loss.backward()
    assert torch.all(prediction.grad != 0)


def test_occupancy_loss_masks_and_upweights_thin_observations():
    prediction = torch.tensor([[[[[0.3, 0.8, 0.9]]]]], requires_grad=True)
    target = torch.tensor([[[[[0.1, 0.8, 99.0]]]]])
    observed = torch.tensor([[[[[True, True, False]]]]])
    weights = torch.tensor([[[[[3.0, 1.0, 1.0]]]]])
    loss, count = ACAWLR_VoxelTrainer._masked_thickness_loss(
        prediction, target, observed, voxel_weights=weights, beta=0.1)
    assert count == 2
    assert loss.item() == pytest.approx(3.0 * 0.15 / 4.0)
    loss.backward()
    assert prediction.grad[0, 0, 0, 0, 0] > 0
    assert prediction.grad[0, 0, 0, 0, 2] == 0


def test_masked_validation_reports_only_valid_voxels(tmp_path):
    class ZeroLogitModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, geo, spatial_coords=None, return_logits=False):
            logits = self.bias + torch.zeros(
                (geo.shape[0], 1, *geo.shape[2:]), device=geo.device)
            return logits

    geo = np.zeros((1, 4, 4, 4), dtype=np.float32)
    target = np.zeros((4, 4, 4), dtype=np.float32)
    target[0, 0, 0] = 1.0
    target[3, 3, 3] = 1.0  # invalid positive must not enter metrics
    valid = np.zeros_like(target, dtype=bool)
    valid[0, 0, 0] = True
    valid[0, 0, 1] = True
    dataset = VoxelPatchDataset(
        geo, target, patch_sizes=[(4, 4, 4)], n_samples=1,
        enable_noise=False, valid_mask=valid)
    loader = DataLoader(dataset, batch_size=1)
    trainer = ACAWLR_VoxelTrainer(
        ZeroLogitModel(), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path))

    loss, metrics = trainer.validate_epoch(loader)
    assert np.isfinite(loss)
    assert len(metrics.y_true) == 2


def test_classification_observation_mask_excludes_unknown_voxels(tmp_path):
    class ZeroLogitModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, geo, spatial_coords=None, return_logits=False):
            return self.bias + torch.zeros(
                (geo.shape[0], 1, *geo.shape[2:]), device=geo.device)

    geo = np.zeros((1, 4, 4, 4), dtype=np.float32)
    target = np.zeros((4, 4, 4), dtype=np.float32)
    target[0, 0, 0] = 1.0
    target[3, 3, 3] = 1.0  # unknown positive must not enter supervision
    support = np.ones_like(target, dtype=bool)
    observed = np.zeros_like(target, dtype=bool)
    observed[0, 0, 0] = True
    observed[0, 0, 1] = True
    dataset = VoxelPatchDataset(
        geo, target, patch_sizes=[(4, 4, 4)], n_samples=1,
        enable_noise=False, valid_mask=support,
        classification_observation_mask=observed)
    sample = dataset[0]
    assert len(sample) == 5
    assert sample[4].dtype == torch.bool
    loader = DataLoader(dataset, batch_size=1)
    trainer = ACAWLR_VoxelTrainer(
        ZeroLogitModel(), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path))

    loss, metrics = trainer.validate_epoch(loader)
    assert np.isfinite(loss)
    assert len(metrics.y_true) == 2
    assert metrics.y_true.tolist() == [1.0, 0.0]


def test_legacy_patch_contract_remains_four_items_without_observation_mask():
    geo = np.zeros((1, 4, 4, 4), dtype=np.float32)
    target = np.zeros((4, 4, 4), dtype=np.float32)
    dataset = VoxelPatchDataset(
        geo, target, patch_sizes=[(4, 4, 4)], n_samples=1,
        enable_noise=False)
    assert len(dataset[0]) == 4
