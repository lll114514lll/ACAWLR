from pathlib import Path

import numpy as np
import pytest
import torch

from ACAWLR.utils import ACAWLR_VoxelTrainer
from ACAWLR.voxel_prediction_pipeline import _restore_training_checkpoint


class TinyVoxelModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pred_head = torch.nn.Conv3d(1, 1, 1)
        self.proportion_head = torch.nn.Conv3d(1, 3, 1)
        self.redox_head = torch.nn.Conv3d(1, 1, 1)
        self.grade_head = torch.nn.Conv3d(4, 2, 1)

    def forward(self, x, spatial_coords=None, return_logits=False):
        logits = self.pred_head(x)
        return logits if return_logits else torch.sigmoid(logits)


def test_best_checkpoint_carries_validation_timing_marker(tmp_path):
    model = TinyVoxelModel()
    trainer = ACAWLR_VoxelTrainer(
        model, device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path))
    trainer.train_epoch = lambda _loader: 0.5
    trainer.validation_support = {'ok': True}
    trainer.validate_epoch = lambda _loader: (
        0.25, type('Metrics', (), {'auc': 0.8, 'summary': lambda self: 'ok'})())
    trainer.export_training_log = lambda: None

    trainer.train([], [], n_epochs=1, early_stop_patience=0, print_freq=1)

    loaded = torch.load(
        Path(tmp_path) / 'best_model_voxel.pt', map_location='cpu',
        weights_only=False)
    assert loaded['checkpoint_parameter_timing'] == 'validation'
    assert loaded['val_loss'] == 0.25
    for key, value in model.state_dict().items():
        assert torch.equal(loaded['model_state_dict'][key], value)


@pytest.mark.parametrize('status', ['train_only', 'validation_low_support'])
def test_missing_independent_validation_fails_closed(tmp_path, status):
    model = TinyVoxelModel()
    trainer = ACAWLR_VoxelTrainer(
        model, device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path))
    trainer.training_validation_status = status
    trainer.train_epoch = lambda _loader: 0.5
    trainer.export_training_log = lambda: None

    with pytest.raises(ValueError, match='independent validation'):
        trainer.train([], None, n_epochs=1, early_stop_patience=0,
                      print_freq=1)

    assert not (Path(tmp_path) / 'last_model_voxel.pt').exists()
    assert not (Path(tmp_path) / 'best_model_voxel.pt').exists()


@pytest.mark.parametrize('support', [None, {'ok': False, 'status': 'insufficient_voxels'}])
def test_independent_validation_selects_best_only_with_eligible_support(tmp_path, support, capsys):
    model = TinyVoxelModel()
    trainer = ACAWLR_VoxelTrainer(
        model, device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path))
    trainer.train_epoch = lambda _loader: 0.5
    trainer.validation_support = support
    trainer.validate_epoch = lambda _loader: (
        0.25, type('Metrics', (), {
            'auc': 0.8, 'interval_pr_auc_ap': 0.8,
            'valid_binary_ranking': True, 'mcc': 0.5,
            'summary': lambda self: 'ok',
        })())
    trainer.export_training_log = lambda: None

    history = trainer.train([], [], n_epochs=1, early_stop_patience=0,
                            print_freq=1)

    expected_metric = ('validation_average_precision' if support is None
                       else 'unvalidated_last_epoch')
    assert history['checkpoint_selection_metric'] == expected_metric
    assert history['best_checkpoint_written'] is (support is None)
    assert history['best_epoch'] == 0
    assert (Path(tmp_path) / 'last_model_voxel.pt').exists()
    assert (Path(tmp_path) / 'best_model_voxel.pt').exists() is (support is None)
    assert 'Val Loss: 0.2500' in capsys.readouterr().out


def test_low_support_validation_holds_scheduler_and_saves_only_last(tmp_path):
    model = TinyVoxelModel()
    trainer = ACAWLR_VoxelTrainer(
        model, device=torch.device('cpu'), enable_conservation=False,
        scheduler_params={'reduce_monitor': 'val_ap', 'reduce_patience': 0,
                          'reduce_factor': 0.5},
        model_save_dir=str(tmp_path))
    trainer.validation_support = {'ok': False, 'status': 'insufficient_voxels'}
    scores = iter([0.8, 0.5, 0.4])
    epochs = iter([1.0, 2.0, 3.0])

    def train_epoch(_loader):
        with torch.no_grad():
            trainer.model.pred_head.weight.fill_(next(epochs))
        return 0.5

    def validate_epoch(_loader):
        score = next(scores)
        return 0.25, type('Metrics', (), {
            'auc': score, 'interval_pr_auc_ap': score,
            'valid_binary_ranking': True, 'mcc': score,
            'summary': lambda self: 'ok',
        })()

    trainer.train_epoch = train_epoch
    trainer.validate_epoch = validate_epoch
    trainer.export_training_log = lambda: None
    history = trainer.train([], [], n_epochs=3, early_stop_patience=0,
                            print_freq=1)

    last = torch.load(tmp_path / 'last_model_voxel.pt', weights_only=False)
    assert history['best_checkpoint_written'] is False
    assert not (tmp_path / 'best_model_voxel.pt').exists()
    assert last['epoch'] == 2
    assert last['model_state_dict']['pred_head.weight'].item() == pytest.approx(3.0)
    assert trainer.optimizer.param_groups[0]['lr'] == pytest.approx(0.001)
    assert trainer.scheduler_effective_monitor == 'skipped_low_support'


def test_pipeline_low_support_restores_current_last_not_stale_best(tmp_path, capsys):
    trainer = ACAWLR_VoxelTrainer(
        TinyVoxelModel(), device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path),
        artifact_metadata={'voxel_fingerprint': 'current-grid'})
    trainer.validation_support = {
        'ok': False, 'status': 'insufficient_voxels', 'n_valid': 130,
        'positive_count': 24, 'negative_count': 106, 'n_holes': 3}
    trainer.training_validation_status = 'independent'
    epoch_weights = iter([1., 2., 3.])

    def train_epoch(_loader):
        with torch.no_grad():
            trainer.model.pred_head.weight.fill_(next(epoch_weights))
        return .5

    trainer.train_epoch = train_epoch
    trainer.validate_epoch = lambda _loader: (
        .25, type('Metrics', (), {
            'auc': .8, 'interval_pr_auc_ap': .8, 'valid_binary_ranking': True,
            'mcc': .5, 'summary': lambda self: 'ok'})())
    trainer.export_training_log = lambda: None
    torch.save({'stale_best': True}, tmp_path / 'best_model_voxel.pt')
    history = trainer.train([], [], n_epochs=3, early_stop_patience=1, print_freq=1)
    with torch.no_grad():
        trainer.model.pred_head.weight.fill_(99.)
    provenance = _restore_training_checkpoint(
        trainer, history, {'voxel_fingerprint': 'current-grid'}, '矿区1')

    assert provenance == {'checkpoint_status': 'last_epoch_diagnostic',
                          'checkpoint_epoch': 3, 'model_selection_validated': False}
    assert trainer.model.pred_head.weight.item() == pytest.approx(3.)
    assert len(history['train_losses']) == 3
    checkpoint = torch.load(tmp_path / 'last_model_voxel.pt', weights_only=False)
    assert checkpoint['checkpoint_status'] == 'last_epoch_diagnostic'
    assert checkpoint['checkpoint_selection_metric'] == 'unvalidated_last_epoch'
    assert checkpoint['checkpoint_selection_fallback_reason'] == 'validation_insufficient_voxels'
    assert checkpoint['scheduler_effective_monitor'] == 'skipped_low_support'
    assert checkpoint['training_strategy']['early_stopping_enabled'] is False
    assert checkpoint['training_strategy']['validation_selection_enabled'] is False
    output = capsys.readouterr().out
    assert 'early_stop=disabled_low_support(configured=1)' in output
    assert '[WARN]' in output and 'test metrics remain diagnostic' in output


@pytest.mark.parametrize('fault', ['fingerprint', 'epoch', 'not_written'])
def test_pipeline_diagnostic_checkpoint_rejects_wrong_run(tmp_path, fault):
    trainer = ACAWLR_VoxelTrainer(
        TinyVoxelModel(), device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path),
        artifact_metadata={'voxel_fingerprint': 'saved-grid'})
    trainer.validation_support = {'ok': False, 'status': 'insufficient_voxels'}
    trainer.train_epoch = lambda _loader: .5
    trainer.validate_epoch = lambda _loader: (
        .25, type('Metrics', (), {'auc': .8, 'summary': lambda self: 'ok'})())
    trainer.export_training_log = lambda: None
    history = trainer.train([], [], n_epochs=1, early_stop_patience=1, print_freq=1)
    fingerprint = 'other-grid' if fault == 'fingerprint' else 'saved-grid'
    if fault == 'epoch':
        history['train_losses'].append(.5)
    if fault == 'not_written':
        history['last_checkpoint_written'] = False
    expected = {'fingerprint': 'fingerprint', 'epoch': 'epoch does not match',
                'not_written': 'no completed epoch'}[fault]
    with pytest.raises((ValueError, RuntimeError), match=expected):
        _restore_training_checkpoint(
            trainer, history, {'voxel_fingerprint': fingerprint}, 'area1')


@pytest.mark.parametrize('status', ['independent', 'train_only'])
def test_pipeline_no_eligible_best_still_fails_closed(status):
    history = {'training_validation_status': status,
               'validation_support': {'ok': True}, 'best_checkpoint_written': False}
    expected = 'no finite model-selection' if status == 'independent' else 'independent validation'
    with pytest.raises(RuntimeError, match=expected):
        _restore_training_checkpoint(None, history, {}, 'area1')


def test_pipeline_supported_validation_loads_best_with_fingerprint(tmp_path):
    trainer = ACAWLR_VoxelTrainer(
        TinyVoxelModel(), device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path), artifact_metadata={'voxel_fingerprint': 'best-grid'})
    trainer.validation_support = {'ok': True}
    trainer.train_epoch = lambda _loader: .5
    trainer.validate_epoch = lambda _loader: (
        .25, type('Metrics', (), {'auc': .8, 'summary': lambda self: 'ok'})())
    trainer.export_training_log = lambda: None
    history = trainer.train([], [], n_epochs=1, early_stop_patience=1, print_freq=1)
    provenance = _restore_training_checkpoint(
        trainer, history, {'voxel_fingerprint': 'best-grid'}, 'area1')
    assert provenance == {'checkpoint_status': 'best_validation',
                          'checkpoint_epoch': 1, 'model_selection_validated': True}


def test_last_voxel_checkpoint_restores_training_state(tmp_path):
    model = TinyVoxelModel()
    trainer = ACAWLR_VoxelTrainer(
        model, device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path),
        artifact_metadata={'voxel_fingerprint': 'abc'})
    trainer.best_epoch = 2
    trainer.best_val_loss = 0.3
    trainer.best_val_auc = 0.7
    trainer.no_improve_epochs = 1
    trainer.train_losses = [1.0, 0.8]
    trainer.val_losses = [0.9, 0.7]
    original = {k: v.detach().clone() for k, v in model.state_dict().items()}
    checkpoint = {
        'epoch': 3,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'scheduler_state_dict': trainer.scheduler.state_dict(),
        'scaler_state_dict': None,
        'best_epoch': trainer.best_epoch,
        'best_val_loss': trainer.best_val_loss,
        'best_val_auc': trainer.best_val_auc,
        'no_improve_epochs': trainer.no_improve_epochs,
        'train_losses': trainer.train_losses,
        'val_losses': trainer.val_losses,
        'best_val_average_precision': float('-inf'),
        'best_val_mcc': float('-inf'),
        '_checkpoint_selection_uses_ap': False,
        'numpy_rng_state': np.random.get_state(),
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state_all': None,
        'criterion_state_dict': trainer.criterion.state_dict(),
        'criterion_runtime_state': {'adaptive_focal_step_count': 0},
        'training_strategy': {'decision_threshold': 0.2},
        'voxel_checkpoint_format_version': 4,
        'artifact_metadata': {'voxel_fingerprint': 'abc'},
    }
    torch.save(checkpoint, Path(tmp_path) / 'last_model_voxel.pt')
    with torch.no_grad():
        for param in model.parameters():
            param.add_(5.0)
    epoch = trainer.load_last_model(expected_voxel_fingerprint='abc')
    assert epoch == 3
    assert trainer.best_epoch == 2
    assert trainer.best_val_average_precision == float('-inf')
    assert trainer.best_val_mcc == float('-inf')
    assert trainer._training_strategy['decision_threshold'] == 0.2
    for key, value in model.state_dict().items():
        assert torch.equal(value, original[key])


@pytest.mark.parametrize('fp32_training', [False, True])
def test_last_voxel_checkpoint_skips_invalid_rng_state(tmp_path, fp32_training):
    model = TinyVoxelModel()
    trainer = ACAWLR_VoxelTrainer(
        model, device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path),
        artifact_metadata={'voxel_fingerprint': 'rng-test'})
    checkpoint = {
        'epoch': 7,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'scheduler_state_dict': trainer.scheduler.state_dict(),
        'scaler_state_dict': None,
        'criterion_state_dict': trainer.criterion.state_dict(),
        'criterion_runtime_state': {'adaptive_focal_step_count': 0},
        'training_strategy': {},
        'voxel_checkpoint_format_version': 4,
        'artifact_metadata': {'voxel_fingerprint': 'rng-test',
                              'training_numerics': {'fp32_training': fp32_training}},
        # Legacy/corrupt checkpoints may contain a list or a non-byte tensor.
        'torch_rng_state': [1, 2, 3],
        'cuda_rng_state_all': None,
    }
    torch.save(checkpoint, Path(tmp_path) / 'last_model_voxel.pt')

    assert trainer.load_last_model(
        expected_voxel_fingerprint='rng-test') == 7
