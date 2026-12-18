import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from ACAWLR.stratiform_training import build_training_layer_constraints
from ACAWLR.utils import ACAWLR_VoxelTrainer
from ACAWLR.voxel_prediction_data import VoxelPatchDataset
from ACAWLR.voxel_diagnostics import build_exploratory_envelope_components


def fold_inputs():
    target = np.zeros((4, 4, 7), dtype=np.float32)
    observed = np.zeros_like(target, dtype=bool)
    observed[:, 1, 1] = True
    observed[:, 1, 5] = True
    target[0, 1, [1, 5]] = 1
    target[2, 1, [1, 5]] = 1
    hole_index = np.full_like(target, -1, dtype=np.int32)
    hole_index[:, 1, 1] = 0
    hole_index[:, 1, 5] = 1
    meta = {'x_coords': np.arange(7) * 10., 'y_coords': np.arange(4) * 10.,
            'z_coords': np.arange(4) * 5., 'spacing': (10., 10., 5.),
            'observation_hole_index': hole_index}
    return target, observed, meta


def test_training_fold_connects_xy_not_z_and_excludes_unknown_negatives():
    target, observed, meta = fold_inputs()
    result = build_training_layer_constraints(target, observed, meta, 45.)
    assert result['layer_mask'][0, 1, 3]
    assert not result['layer_mask'][1].any()
    assert not result['layer_mask'][:, :, 0].any()
    assert result['protected_gap'][1, 1, 1]
    assert not result['protected_gap'][1, 1, 3]
    assert result['audit']['uses_sheet7'] is False
    assert result['audit']['z_connection_edges'] == 0
    assert result['audit']['xy_edges'] > 0


def test_no_connection_without_two_distinct_holes_or_with_short_radius():
    target, observed, meta = fold_inputs()
    result = build_training_layer_constraints(target, observed, meta, 20.)
    assert result['audit']['xy_edges'] == 0
    meta['observation_hole_index'].fill(0)
    result = build_training_layer_constraints(target, observed, meta, 45.)
    assert result['audit']['xy_edges'] == 0


def test_unobserved_target_changes_do_not_affect_fold_constraints():
    target, observed, meta = fold_inputs()
    original = build_training_layer_constraints(target, observed, meta, 45.)
    target[~observed] = 1
    modified = build_training_layer_constraints(target, observed, meta, 45.)
    np.testing.assert_array_equal(original['layer_mask'], modified['layer_mask'])
    np.testing.assert_array_equal(original['protected_gap'], modified['protected_gap'])


def test_probability_loss_gradients_only_on_xy_and_observed_gap(tmp_path):
    trainer = ACAWLR_VoxelTrainer(torch.nn.Conv3d(1, 1, 1), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path),
        mineralized_thickness_constraints={'enabled': True,
            'xy_probability_weight': .05, 'vertical_gap_weight': .1})
    logits = torch.tensor([[[[[2., -2., 1.]], [[1., 1., 1.]]]]], requires_grad=True)
    layer = torch.tensor([[[[True, True, False]], [[False, False, False]]]])
    gap = torch.zeros_like(layer)
    gap[:, 1, :, 0] = True
    weighted, xy_raw, gap_raw, edges, positive_raw = trainer._stratiform_probability_loss(
        logits, {'layer_mask': layer, 'protected_gap': gap})
    assert edges == 1 and xy_raw.item() > 0 and gap_raw.item() > 0
    weighted.backward()
    assert logits.grad[0, 0, 0, 0, 0] > 0
    assert logits.grad[0, 0, 0, 0, 1] < 0
    assert logits.grad[0, 0, 1, 0, 0] > 0
    assert logits.grad[0, 0, 0, 0, 2] == 0
    assert logits.grad[0, 0, 1, 0, 1] == 0


def test_training_patch_constraint_contract_and_one_epoch(tmp_path):
    target, observed, meta = fold_inputs()
    constraints = build_training_layer_constraints(target, observed, meta, 45.)
    geo = np.random.RandomState(1).normal(size=(1,) + target.shape).astype(np.float32)
    dataset = VoxelPatchDataset(geo, target, patch_sizes=[target.shape], n_samples=2,
        enable_noise=False, valid_mask=np.ones_like(observed),
        classification_observation_mask=observed,
        thickness_fraction_target=target, thickness_m_target=target * 5,
        thickness_observation_mask=observed, layer_constraints=constraints)
    assert len(dataset[0]) == 9

    class DualHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Conv3d(1, 1, 1)
            self.fraction = torch.nn.Conv3d(1, 1, 1)

        def forward(self, values, spatial_coords=None, return_logits=False,
                    return_mineralized_thickness=False, thickness_dz=1.):
            logits = self.logits(values)
            if return_mineralized_thickness:
                fraction = torch.sigmoid(self.fraction(values))
                return logits, (fraction, fraction * thickness_dz)
            return logits if return_logits else torch.sigmoid(logits)

    trainer = ACAWLR_VoxelTrainer(DualHead(), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path), thickness_dz=5.,
        mineralized_thickness_constraints={'enabled': True,
            'xy_probability_weight': .05, 'vertical_gap_weight': .1})
    loss = trainer.train_epoch(DataLoader(dataset, batch_size=2))
    assert np.isfinite(loss)
    assert trainer.last_train_loss_components['xy_probability_edges'] > 0
    assert trainer.last_train_loss_components['protected_vertical_gap'] > 0


def test_lateral_exploratory_smoothing_preserves_empty_vertical_gap():
    probability = np.zeros((5, 7, 7), dtype=np.float32)
    probability[1, 2:5, 2:5] = .9
    probability[3, 2:5, 2:5] = .9
    result = build_exploratory_envelope_components(probability, (10., 10., 5.),
        thresholds=(.6,), gaussian_sigma_voxels=(1., .2, .2), lateral_only=True)
    assert not result[.6]['closed_mask'][2].any()
    assert not result[.6]['smoothed_field'][2].any()
    assert result[.6]['closing_axes'] == 'xy_only'


def test_soft_positive_evidence_avoids_constant_low_xy_solution(tmp_path):
    trainer = ACAWLR_VoxelTrainer(torch.nn.Conv3d(1, 1, 1), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path),
        mineralized_thickness_constraints={'enabled': True, 'xy_probability_weight': .1,
                                           'xy_positive_evidence_weight': .02, 'vertical_gap_weight': .1})
    logits = torch.full((1, 1, 3, 1, 2), -3., requires_grad=True)
    layer = torch.zeros((1, 3, 1, 2), dtype=torch.bool)
    layer[:, 0] = True
    gap = torch.zeros_like(layer)
    gap[:, 1, :, 0] = True
    loss, _, _, _, positive_raw = trainer._stratiform_probability_loss(logits, {'layer_mask': layer, 'protected_gap': gap})
    assert positive_raw.item() > 0
    loss.backward()
    assert (logits.grad[0, 0, 0] < 0).all()
    assert logits.grad[0, 0, 1, 0, 0] > 0
    assert logits.grad[0, 0, 2].eq(0).all()


def test_explicit_wider_corridor_connects_farther_holes_without_z_edges():
    target, observed, meta = fold_inputs()
    narrow = build_training_layer_constraints(target, observed, meta, 20.)
    wide = build_training_layer_constraints(target, observed, meta, 45., corridor_width_m=10.)
    assert narrow['audit']['xy_edges'] == 0
    assert wide['audit']['xy_edges'] > 0
    assert not wide['layer_mask'][1].any()
    assert wide['audit']['xy_corridor_width_m'] == 10.
    assert not np.any(wide['layer_mask'] & observed & (target <= 0))


def test_constraint_sampler_can_train_patch_without_classification_observations(tmp_path):
    shape = (4, 4, 4)
    layer = np.ones(shape, dtype=bool)
    observed = np.zeros(shape, dtype=bool)
    dataset = VoxelPatchDataset(np.ones((1,) + shape, dtype=np.float32), np.zeros(shape),
        patch_sizes=[shape], n_samples=2, enable_noise=False, valid_mask=layer,
        classification_observation_mask=observed,
        thickness_fraction_target=np.zeros(shape), thickness_m_target=np.zeros(shape),
        thickness_observation_mask=observed,
        layer_constraints={'layer_mask': layer, 'protected_gap': observed},
        constraint_sampling_probability=1.)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Conv3d(1, 1, 1)

        def forward(self, values, **kwargs):
            logits = self.head(values)
            fraction = torch.sigmoid(logits)
            return logits, (fraction, fraction * 5.)

    trainer = ACAWLR_VoxelTrainer(Model(), device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path), thickness_dz=5.,
        mineralized_thickness_constraints={'enabled': True, 'xy_positive_evidence_weight': .02})
    before = trainer.model.head.weight.detach().clone()
    loss = trainer.train_epoch(DataLoader(dataset, batch_size=2))
    assert np.isfinite(loss) and loss > 0
    assert trainer.last_train_loss_components['xy_positive_evidence'] > 0
    assert not torch.equal(before, trainer.model.head.weight.detach())
