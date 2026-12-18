import numpy as np
import torch
import pytest

from ACAWLR.utils import ACAWLR_VoxelTrainer


class VoxelProbe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Sequential(torch.nn.Conv3d(1, 1, 1), torch.nn.BatchNorm3d(1))

    def forward(self, features, spatial_coords=None, return_logits=False):
        return self.stem(features)


class OverflowScaler:
    def __init__(self, scale=65536.):
        self.value = scale

    def get_scale(self):
        return self.value

    def state_dict(self):
        return {'scale': self.value}

    def load_state_dict(self, state):
        self.value = state['scale']

    def scale(self, loss):
        loss.register_hook(lambda gradient: torch.full_like(gradient, float('inf')))
        return loss

    def unscale_(self, optimizer):
        pass

    def update(self):
        self.value /= 2


def batch():
    return (torch.randn(2, 1, 2, 2, 2), torch.zeros(2, 2, 2, 2),
            torch.zeros(2, 3), torch.ones(2, 2, 2, 2, dtype=torch.bool))


def test_repeated_amp_overflow_switches_fp32_before_scaler_underflow(tmp_path, capsys):
    trainer = ACAWLR_VoxelTrainer(VoxelProbe(), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path))
    trainer.scaler = OverflowScaler()
    value = trainer.train_epoch([batch() for _ in range(4)])
    assert np.isfinite(value)
    assert trainer.scaler is None
    assert trainer.last_training_numerics == {
        'optimizer_updates': 1, 'amp_nonfinite_gradient_batches': 3, 'fp32_training': True}
    assert trainer.model.stem[1].num_batches_tracked.item() == 1
    assert all(torch.isfinite(value).all() for value in trainer.model.state_dict().values())
    assert trainer.artifact_metadata['training_numerics']['fp32_training']
    assert 'rejected_updates=3 finite_updates=1 precision=FP32' in capsys.readouterr().out


def test_saved_tiny_scaler_uses_fp32_before_backward(tmp_path):
    trainer = ACAWLR_VoxelTrainer(VoxelProbe(), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path))
    trainer.scaler = OverflowScaler(scale=1e-30)
    assert np.isfinite(trainer.train_epoch([batch()]))
    assert trainer.scaler is None
    assert trainer.last_training_numerics['amp_nonfinite_gradient_batches'] == 0


def test_old_high_scaler_is_capped_before_backward(tmp_path):
    trainer = ACAWLR_VoxelTrainer(VoxelProbe(), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path))
    trainer.scaler = OverflowScaler(scale=65536.)
    trainer._limit_amp_scale()
    assert trainer.scaler.get_scale() == 1024.
    trainer.scaler.value = 256.
    trainer._limit_amp_scale()
    assert trainer.scaler.get_scale() == 256.


@pytest.mark.parametrize('options', [
    {'amp_init_scale': float('nan')}, {'amp_max_scale': float('inf')},
    {'amp_init_scale': 2048., 'amp_max_scale': 1024.}, {'amp_init_scale': 0.},
])
def test_invalid_amp_scale_policy_is_rejected(tmp_path, options):
    with pytest.raises(ValueError, match='AMP scales'):
        ACAWLR_VoxelTrainer(VoxelProbe(), device=torch.device('cpu'),
            enable_conservation=False, model_save_dir=str(tmp_path), **options)


def test_amp_config_defaults_and_validation():
    from ACAWLR.voxel_prediction_config import resolve_training_config

    config = resolve_training_config()['aspnn_main']
    assert config['amp_enabled'] is True
    assert config['amp_init_scale'] == config['amp_max_scale'] == 1024.
    assert resolve_training_config({'aspnn_main': {'amp_enabled': False}})[
        'aspnn_main']['amp_enabled'] is False
    for options in ({'amp_enabled': 'false'}, {'amp_init_scale': 0.},
                    {'amp_max_scale': float('inf')}, {'amp_init_scale': 2048.}):
        with pytest.raises(ValueError):
            resolve_training_config({'aspnn_main': options})


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_scaler_growth_is_capped_and_preserves_update_state(tmp_path):
    trainer = ACAWLR_VoxelTrainer(VoxelProbe(), device=torch.device('cuda'),
        enable_conservation=False, model_save_dir=str(tmp_path))
    assert trainer.scaler.get_scale() == 1024.
    trainer.scaler = torch.cuda.amp.GradScaler(init_scale=512., growth_interval=1)
    assert np.isfinite(trainer.train_epoch([batch(), batch(), batch()]))
    assert trainer.scaler.get_scale() == 1024.
    assert trainer.last_training_numerics['optimizer_updates'] == 3
    assert trainer.last_training_numerics['amp_nonfinite_gradient_batches'] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_fp32_can_be_selected_explicitly(tmp_path):
    trainer = ACAWLR_VoxelTrainer(VoxelProbe(), device=torch.device('cuda'),
        enable_conservation=False, model_save_dir=str(tmp_path), amp_enabled=False)
    assert trainer.scaler is None
    assert np.isfinite(trainer.train_epoch([batch()]))
    assert trainer.last_training_numerics['fp32_training']


def test_fp32_last_checkpoint_resume_does_not_reload_null_amp_state(tmp_path):
    from ACAWLR.utils import ProspectMetrics

    trainer = ACAWLR_VoxelTrainer(VoxelProbe(), device=torch.device('cpu'),
        enable_conservation=False, model_save_dir=str(tmp_path),
        artifact_metadata={'training_numerics': {'fp32_training': True}})
    trainer.train_epoch = lambda _loader: .5
    trainer.validate_epoch = lambda _loader: (.5, ProspectMetrics(
        np.array([0., 1.]), np.array([.2, .8]), mode='binary'))
    trainer.export_training_log = lambda: None
    trainer.train([], [], n_epochs=1)
    trainer.scaler = OverflowScaler()
    assert trainer.load_last_model() == 0
    assert trainer.scaler is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_unsafe_saved_scale_recovers_with_finite_real_optimizer_update(tmp_path):
    trainer = ACAWLR_VoxelTrainer(VoxelProbe(), device=torch.device('cuda'),
        enable_conservation=False, model_save_dir=str(tmp_path))
    trainer.scaler.load_state_dict({'scale': 3.851859888774472e-34,
        'growth_factor': 2., 'backoff_factor': .5, 'growth_interval': 2000, '_growth_tracker': 5})
    assert np.isfinite(trainer.train_epoch([batch(), batch()]))
    assert trainer.scaler is None
    assert trainer.last_training_numerics['optimizer_updates'] == 2
    for state in trainer.optimizer.state.values():
        assert all(torch.isfinite(value).all() for value in state.values() if torch.is_tensor(value))
