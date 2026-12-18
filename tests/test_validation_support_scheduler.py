import numpy as np
import pytest
import torch

from ACAWLR.utils import ACAWLR_TabularTrainer, ACAWLR_VoxelTrainer
from ACAWLR.drillhole_gnnwr import DrillholeGNNWRTrainer
from ACAWLR.voxel_prediction_config import ConfigError, resolve_training_config
from ACAWLR.voxel_prediction_pipeline import (
    _format_threshold_calibration_skip,
)
from ACAWLR.voxel_prediction_support import (
    check_val_support,
    scan_threshold_validation,
)


def test_validation_support_matches_area1_and_area2_audit_counts():
    area1 = np.r_[np.ones(66), np.zeros(89)]
    support1 = check_val_support(area1, n_holes=3)
    assert support1['n_valid'] == 155
    assert support1['status'] == 'insufficient_voxels'
    assert not support1['ok']

    area2 = np.r_[np.ones(18), np.zeros(30)]
    support2 = check_val_support(area2, n_holes=1, split_name='test')
    assert support2['n_valid'] == 48
    assert support2['status'] == 'insufficient_one_hole'
    assert support2['reason'] == 'test_holes=1 < 2'
    assert not support2['ok']

    usable = check_val_support(
        np.r_[np.ones(100), np.zeros(200)], n_holes=3)
    assert usable['ok']
    assert usable['status'] == 'usable'


def test_threshold_scan_does_not_calibrate_low_support_validation():
    y_true = np.r_[np.ones(66), np.zeros(89)]
    y_pred = np.linspace(0.01, 0.99, len(y_true))
    threshold, score, results = scan_threshold_validation(
        y_true, y_pred, valid_mask=np.ones(len(y_true), dtype=bool))
    assert threshold == pytest.approx(0.5)
    assert np.isnan(score)
    assert results == {}


def test_full_grid_validation_rejects_nonfinite_predictions_without_sample_dropping():
    trainer = object.__new__(ACAWLR_VoxelTrainer)
    trainer.predict_grid = lambda *_args, **_kwargs: np.array(
        [[.1, np.nan], [.8, .9]], dtype=np.float32)
    trainer.decision_threshold = .5
    target = np.array([[0., 1.], [0., 1.]], dtype=np.float32)
    with pytest.raises(RuntimeError, match='refusing biased model selection'):
        trainer.validate_full_grid(
            np.zeros((1,)), target,
            {'valid_mask': np.ones_like(target, dtype=bool)})


def test_threshold_scan_can_select_f1_above_legacy_upper_bound():
    y_true = np.r_[np.ones(100), np.zeros(150)]
    y_pred = np.r_[np.full(100, 0.82), np.full(150, 0.70)]
    threshold, score, scan = scan_threshold_validation(
        y_true, y_pred, metric='f1')
    assert threshold > 0.70
    assert score == pytest.approx(1.0)
    assert max(scan) == pytest.approx(0.99)


def test_threshold_skip_log_reports_insufficient_voxels_not_single_class():
    message = _format_threshold_calibration_skip({
        'status': 'insufficient_voxels',
        'reason': 'validation_n_valid=156 < 200',
        'n_valid': 156,
        'positive_count': 46,
        'negative_count': 110,
        'n_holes': 3,
    })
    assert 'status=insufficient_voxels' in message
    assert 'reason=validation_n_valid=156 < 200' in message
    assert 'n_valid=156' in message
    assert 'positive=46' in message
    assert 'negative=110' in message
    assert 'holes=3' in message
    assert 'single class' not in message


def test_validation_support_restores_flat_target_against_grid_metadata():
    shape = (3, 4, 5)
    target = np.zeros(shape, dtype=np.float32)
    target.reshape(-1)[:6] = 1.0
    observed = np.zeros(shape, dtype=bool)
    observed.reshape(-1)[:10] = True
    valid = np.ones(shape, dtype=bool)
    support = check_val_support(
        target.reshape(-1),
        voxel_meta={
            'valid_mask': valid,
            'classification_observation_mask': observed,
        },
        n_holes=3,
        min_samples=5,
        min_positive=3,
        min_negative=3,
    )
    assert support['n_valid'] == 10
    assert support['positive_count'] == 6
    assert support['negative_count'] == 4
    assert support['ok']


def test_reduce_monitor_is_rejected_during_config_resolution():
    with pytest.raises(ConfigError, match='reduce_monitor'):
        resolve_training_config({
            'aspnn_main': {
                'scheduler_params': {'reduce_monitor': 'not_a_metric'},
            },
        })


def test_tabular_reduce_monitor_defaults_and_accepts_ap(tmp_path):
    model = torch.nn.Linear(2, 1)
    trainer = ACAWLR_TabularTrainer(
        model, device='cpu', scheduler='Reduce',
        scheduler_params={'reduce_monitor': 'val_ap'},
        model_save_dir=str(tmp_path / 'tabular'))
    assert trainer.scheduler_monitor == 'val_ap'

    default = ACAWLR_TabularTrainer(
        torch.nn.Linear(2, 1), device='cpu', scheduler='Reduce',
        model_save_dir=str(tmp_path / 'tabular_default'))
    assert default.scheduler_monitor == 'val_loss'


def test_tabular_reduce_monitor_direction_fallback_and_train_only(tmp_path):
    from types import SimpleNamespace

    trainer = ACAWLR_TabularTrainer(
        torch.nn.Linear(2, 1), device='cpu', scheduler='Reduce',
        scheduler_params={'reduce_monitor': 'val_ap', 'reduce_patience': 0,
                          'reduce_factor': 0.5, 'reduce_min_delta': 0.01},
        model_save_dir=str(tmp_path / 'tabular_monitor'))
    assert trainer.scheduler.threshold == pytest.approx(0.01)
    metrics = SimpleNamespace(interval_pr_auc_ap=0.8, valid_binary_ranking=True)
    trainer._step_validation_scheduler(0.4, metrics)
    assert trainer.scheduler_effective_monitor == 'val_ap'
    assert trainer.scheduler.best == pytest.approx(-0.8)
    assert trainer.last_scheduler_info['monitor'] == 'val_ap'
    assert trainer.last_scheduler_info['value'] == pytest.approx(-0.8)
    trainer._step_validation_scheduler(
        0.3, SimpleNamespace(interval_pr_auc_ap=float('nan'),
                             valid_binary_ranking=False))
    assert trainer.scheduler_effective_monitor == 'val_loss'
    assert trainer.scheduler.best == pytest.approx(0.3)
    assert trainer.last_scheduler_info['fallback_reason'] == 'val_ap_undefined'
    steps = trainer.scheduler.last_epoch
    trainer._step_validation_scheduler(float('nan'), metrics)
    assert trainer.scheduler_effective_monitor == 'train_only'
    assert trainer.scheduler.last_epoch == steps


def test_tabular_train_only_skips_validation_selection(tmp_path, monkeypatch):
    trainer = ACAWLR_TabularTrainer(
        torch.nn.Linear(2, 1), device='cpu', scheduler='Reduce',
        model_save_dir=str(tmp_path / 'tabular_train_only'))
    monkeypatch.setattr(trainer, 'train_epoch', lambda loader: (0.25, None))

    history = trainer.train(None, None, n_epochs=2)

    assert history['scheduler_effective_monitor'] == 'train_only'
    assert history['best_epoch'] is None
    assert not (tmp_path / 'tabular_train_only' / 'best_model.pt').exists()
    assert (tmp_path / 'tabular_train_only' / 'last_model.pt').exists()


def test_tabular_independent_validation_keeps_best_and_last(tmp_path):
    from types import SimpleNamespace

    model = torch.nn.Linear(2, 1)
    trainer = ACAWLR_TabularTrainer(
        model, device='cpu', scheduler='Reduce',
        scheduler_params={'reduce_monitor': 'val_ap', 'reduce_patience': 0},
        model_save_dir=str(tmp_path / 'tabular_validation'))
    weights = iter([1.0, 2.0])
    scores = iter([0.8, 0.4])

    def train_epoch(_loader):
        with torch.no_grad():
            model.weight.fill_(next(weights))
        return 0.5, None

    def validate_epoch(_loader):
        score = next(scores)
        return 0.25, SimpleNamespace(
            interval_pr_auc_ap=score, auc=score, mcc=score,
            valid_binary_ranking=True, brier=0.2, f1=0.5, recall=0.5,
            summary=lambda: 'ok')

    trainer.train_epoch = train_epoch
    trainer.validate_epoch = validate_epoch
    history = trainer.train(None, [], n_epochs=2, early_stop_patience=0,
                            print_freq=1)

    best = torch.load(tmp_path / 'tabular_validation' / 'best_model.pt',
                      weights_only=False)
    last = torch.load(tmp_path / 'tabular_validation' / 'last_model.pt',
                      weights_only=False)
    assert history['best_epoch'] == 0
    assert best['model_state_dict']['weight'][0, 0].item() == pytest.approx(1.0)
    assert last['model_state_dict']['weight'][0, 0].item() == pytest.approx(2.0)
    assert last['best_epoch'] == 0


def test_drillhole_best_and_last_checkpoints_are_distinct(tmp_path):
    model = torch.nn.Linear(2, 1)
    trainer = DrillholeGNNWRTrainer(
        model, device=torch.device('cpu'), model_save_dir=str(tmp_path))
    weights = iter([1.0, 2.0])
    scores = iter([0.8, 0.4])

    def train_epoch(_loader):
        with torch.no_grad():
            model.weight.fill_(next(weights))
        return 0.5

    trainer.train_epoch = train_epoch
    trainer.validate_epoch = lambda _loader: (0.2, next(scores), None, None)
    history = trainer.train(None, [], n_epochs=2, early_stop=3, print_freq=1)

    best = torch.load(tmp_path / 'best_model.pt', weights_only=False)
    last = torch.load(tmp_path / 'last_model.pt', weights_only=False)
    assert history['best_epoch'] == 0
    assert best['model_state_dict']['weight'][0, 0] == pytest.approx(1.0)
    assert last['model_state_dict']['weight'][0, 0] == pytest.approx(2.0)
    assert model.weight[0, 0].item() == pytest.approx(1.0)


def test_voxel_last_checkpoint_restores_ap_mcc_selection_state(tmp_path):
    model = torch.nn.Conv3d(1, 1, 1)
    trainer = ACAWLR_VoxelTrainer(
        model, device='cpu', enable_conservation=False,
        model_save_dir=str(tmp_path), artifact_metadata={
            'voxel_fingerprint': 'support-test'})
    checkpoint = {
        'epoch': 4,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'scheduler_state_dict': trainer.scheduler.state_dict(),
        'scaler_state_dict': None,
        'best_epoch': 3,
        'best_val_loss': 0.2,
        'best_val_auc': 0.7,
        'no_improve_epochs': 1,
        'train_losses': [],
        'val_losses': [],
        'best_val_average_precision': 0.55,
        'best_val_mcc': 0.31,
        '_checkpoint_selection_uses_ap': True,
        'numpy_rng_state': np.random.get_state(),
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state_all': None,
        'criterion_state_dict': trainer.criterion.state_dict(),
        'criterion_runtime_state': {'adaptive_focal_step_count': 0},
        'training_strategy': {},
        'voxel_checkpoint_format_version': 4,
        'artifact_metadata': {'voxel_fingerprint': 'support-test'},
    }
    torch.save(checkpoint, tmp_path / 'last_model_voxel.pt')
    trainer.load_last_model(expected_voxel_fingerprint='support-test')
    assert trainer.best_val_average_precision == pytest.approx(0.55)
    assert trainer.best_val_mcc == pytest.approx(0.31)
    assert trainer._checkpoint_selection_uses_ap is True
