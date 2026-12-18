import numpy as np
import pytest
import torch

from ACAWLR.utils import ACAWLR_VoxelTrainer


class ProbeModel(torch.nn.Module):
    def __init__(self, *, fail_first=False, fail_always=False):
        super().__init__()
        self.calls = 0
        self.fail_first = fail_first
        self.fail_always = fail_always

    def forward(self, values, spatial_coords=None, return_logits=False,
                return_mineralized_thickness=False, thickness_dz=1.):
        self.calls += 1
        probability = torch.sigmoid(values[:, :1])
        if self.fail_always or (self.fail_first and self.calls == 1):
            probability = probability * float('nan')
        if return_mineralized_thickness:
            return probability, (probability, probability * thickness_dz)
        return probability


def make_trainer(model, amp=False):
    trainer = object.__new__(ACAWLR_VoxelTrainer)
    trainer.model = model
    trainer.device = torch.device('cpu')
    trainer.scaler = object() if amp else None
    trainer.spatial_coords = None
    trainer.decision_threshold = .5
    return trainer


@pytest.mark.parametrize('thickness', [False, True])
def test_nonfinite_amp_prediction_retries_fp32_without_imputation(thickness, capsys):
    model = ProbeModel(fail_first=True)
    trainer = make_trainer(model, amp=True)
    grid = np.linspace(-1., 1., 8, dtype=np.float32).reshape(1, 2, 2, 2)
    result = trainer._predict_grid_tiled(
        grid, voxel_meta={'spacing': (50., 50., 5.)}, return_thickness=thickness)
    expected = torch.sigmoid(torch.from_numpy(grid[0]))
    if thickness:
        torch.testing.assert_close(result[0], expected)
        torch.testing.assert_close(result[1], expected * 5.)
    else:
        torch.testing.assert_close(result, expected)
    assert model.calls == 2
    assert trainer.last_inference_numerics['fp32_retried_tiles'] == 1
    assert '[WARN]' in capsys.readouterr().out


def test_persistent_nonfinite_prediction_is_not_converted_to_fake_probability():
    trainer = make_trainer(ProbeModel(fail_always=True), amp=True)
    with pytest.raises(RuntimeError, match='NaN/Inf in FP32.*tile='):
        trainer.predict_grid(np.zeros((1, 2, 2, 2), dtype=np.float32))


def test_nonfinite_feature_reports_channel_before_forward():
    model = ProbeModel()
    trainer = make_trainer(model)
    grid = np.zeros((3, 2, 2, 2), dtype=np.float32)
    grid[2, 0, 1, 1] = np.nan
    with pytest.raises(ValueError, match=r'channels \[2\]'):
        trainer.predict_grid(grid)
    assert model.calls == 0


def test_full_grid_validation_preserves_singleton_dimensions_and_hole_counts():
    trainer = make_trainer(ProbeModel())
    grid = np.array([[[[-2., -1.], [1., 2.]]]], dtype=np.float32)
    target = np.array([[[0., 0.], [1., 1.]]], dtype=np.float32)
    meta = {'valid_mask': np.ones_like(target, dtype=bool),
            'observation_hole_index': np.array([[[0, 0], [1, 1]]]),
            'observation_hole_keys': ['left', 'right']}
    loss, metrics = trainer.validate_full_grid(grid, target, meta)
    assert np.isfinite(loss)
    assert metrics.auc == 1.
    audit = trainer.last_full_grid_validation
    assert audit['n_valid'] == 4
    assert audit['n_nonfinite_excluded'] == 0
    assert sum(item['n_valid'] for item in audit['per_hole'].values()) == 4


def test_nonfinite_outside_observed_validation_domain_does_not_enter_metrics():
    trainer = make_trainer(ProbeModel())
    trainer.predict_grid = lambda *_args, **_kwargs: np.array([[[.1, np.nan, .9]]])
    target = np.array([[[0., np.nan, 1.]]], dtype=np.float32)
    meta = {'classification_observation_mask': np.array([[[True, False, True]]])}
    loss, metrics = trainer.validate_full_grid(None, target, meta)
    assert np.isfinite(loss)
    assert metrics.auc == 1.
    assert trainer.last_full_grid_validation['n_valid'] == 2
