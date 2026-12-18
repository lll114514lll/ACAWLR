import numpy as np
import pandas as pd
import pytest
import torch

from ACAWLR.utils import ACAWLR_VoxelTrainer
from ACAWLR.voxel_prediction_data import (
    build_voxel_from_intervals, build_voxel_from_tabular,
)


class ThresholdProbe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv3d(1, 1, 1), torch.nn.BatchNorm3d(1))

    def forward(self, features, spatial_coords=None, return_logits=False):
        return self.encoder(features)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_threshold_does_not_change_loss_gradients_updates_or_amp_scale(tmp_path, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    features = torch.linspace(-1., 1., 16).reshape(2, 1, 2, 2, 2)
    target = (features[:, 0] > .2).float()
    observed = torch.ones_like(target, dtype=torch.bool)
    observed[:, 0, 0, 0] = False
    batches = [(features, target, torch.zeros(2, 3), observed)] * 2
    runs = []
    for threshold in (.3, .6):
        torch.manual_seed(319)
        trainer = ACAWLR_VoxelTrainer(
            ThresholdProbe(), device=torch.device(device), enable_conservation=False,
            model_save_dir=str(tmp_path / str(threshold)), class_weights=[2.])
        trainer.decision_threshold = threshold
        if trainer.scaler is not None:
            trainer.scaler = torch.cuda.amp.GradScaler(init_scale=1024.)
        loss = trainer.train_epoch(batches)
        runs.append((loss, trainer))
    assert np.isfinite(runs[0][0])
    assert runs[0][0] == runs[1][0]
    first, second = runs[0][1], runs[1][1]
    assert first.last_training_numerics == second.last_training_numerics
    assert first.last_training_numerics['optimizer_updates'] == 2
    assert first.last_training_numerics['amp_nonfinite_gradient_batches'] == 0
    for name, value in first.model.state_dict().items():
        torch.testing.assert_close(value, second.model.state_dict()[name], rtol=0, atol=0)
    for before, after in zip(first.model.parameters(), second.model.parameters()):
        torch.testing.assert_close(before.grad, after.grad, rtol=0, atol=0)
    if first.scaler is not None:
        assert first.scaler.state_dict() == second.scaler.state_dict()


def test_threshold_changes_binary_decisions_not_validation_loss_auc_ap(tmp_path):
    trainer = ACAWLR_VoxelTrainer(
        ThresholdProbe(), device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path))
    target = np.array([[[0., 0., 1., 1.]]], dtype=np.float32)
    probability = np.array([[[.1, .4, .5, .8]]], dtype=np.float32)
    trainer.predict_grid = lambda *_args, **_kwargs: probability.copy()
    meta = {'classification_observation_mask': np.ones_like(target, dtype=bool)}
    results = []
    for threshold in (.3, .6):
        trainer.decision_threshold = threshold
        loss, metrics = trainer.validate_full_grid(None, target, meta)
        results.append((loss, metrics, dict(trainer.last_full_grid_validation)))
    first, second = results
    assert first[0] == second[0]
    assert first[1].auc == second[1].auc == 1.
    assert first[1].interval_pr_auc_ap == second[1].interval_pr_auc_ap == 1.
    assert first[1].f1 != second[1].f1
    assert first[2]['n_valid'] == second[2]['n_valid'] == 4
    assert first[2]['predicted_positive_count'] == 3
    assert second[2]['predicted_positive_count'] == 1


@pytest.mark.parametrize('builder', [build_voxel_from_tabular, build_voxel_from_intervals])
def test_candidate_count_is_separate_from_observed_prevalence(builder, capsys):
    frame = pd.DataFrame({
        'hole_id': ['A', 'B'], 'x': [50., 150.], 'y': [50., 150.],
        'z': [5., 15.], 'depth_from': [0., 10.], 'depth_to': [10., 20.],
        'target': [1., 0.], 'feature': [.2, .8],
    })
    _, candidates, meta = builder(
        frame, ['feature'], target_column='target', voxel_size=(50., 50., 5.),
        xy_bandwidth=100., z_bandwidth=10., x_range=(0., 200.),
        y_range=(0., 200.), pad_to=2)
    counts = meta['classification_mask_counts']
    observed = meta['classification_observation_mask']
    assert counts['observed_positive'] == int(
        ((meta['target_raw_any_overlap'] > 0) & observed).sum())
    assert counts['label_count'] == int(observed.sum())
    assert counts['observed_positive'] + counts['reliable_negative'] == counts['label_count']
    assert counts['dilated_sampling_candidates'] == np.count_nonzero(candidates > 0)
    assert counts['padded_grid_voxels'] == candidates.size
    output = capsys.readouterr().out
    assert '膨胀候选体素(仅采样/预检)' in output
    assert '实测正样本/实测分类体素' in output
    assert '未观测体素不计负样本' in output
