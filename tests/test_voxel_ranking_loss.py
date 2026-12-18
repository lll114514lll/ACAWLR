import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from ACAWLR.utils import ACAWLR_VoxelTrainer
from ACAWLR.voxel_losses import PairwiseRankingBCEWithLogitsLoss
from ACAWLR.voxel_prediction_config import resolve_training_config
from ACAWLR.voxel_prediction_pipeline import (
    VoxelPredictionPipeline, _build_fold_classification_criterion, run_voxel_prediction,
)


def masked_loss(criterion, logits, target, observed, training=True):
    return ACAWLR_VoxelTrainer._masked_classification_loss(
        criterion, logits, target, observed, update_running_stats=training)[0]


def test_ranking_prefers_correct_order_and_moves_both_classes():
    criterion = PairwiseRankingBCEWithLogitsLoss()
    labels = torch.tensor([1., 0.])
    correct = criterion.ranking_loss(torch.tensor([2., -2.]), labels)
    reversed_scores = torch.tensor([-2., 2.], requires_grad=True)
    reversed_loss = criterion.ranking_loss(reversed_scores, labels)
    assert correct < reversed_loss
    reversed_loss.backward()
    assert reversed_scores.grad[0] < 0
    assert reversed_scores.grad[1] > 0


def test_unobserved_targets_and_logits_never_enter_ranking():
    criterion = PairwiseRankingBCEWithLogitsLoss(pos_weight=torch.tensor(3.))
    scores = torch.tensor([[[[[-1., 1., 20.]]]]], requires_grad=True)
    labels = torch.tensor([[[[1., 0., 0.]]]])
    observed = torch.tensor([[[[True, True, False]]]])
    first = masked_loss(criterion, scores, labels, observed)
    first.backward()
    assert scores.grad.flatten()[-1] == 0
    other_scores = scores.detach().clone()
    other_scores.flatten()[-1] = -100.
    other_labels = labels.clone()
    other_labels.flatten()[-1] = 1.
    second = masked_loss(criterion, other_scores, other_labels, observed)
    torch.testing.assert_close(first, second)
    assert criterion.last_ranking_pairs == 1


@pytest.mark.parametrize('positive', [False, True])
def test_single_class_batches_keep_bce_and_skip_ranking(positive):
    scores = torch.zeros(1, 1, 1, 1, 3, requires_grad=True)
    labels = torch.full((1, 1, 1, 3), float(positive))
    observed = torch.ones_like(labels, dtype=torch.bool)
    criterion = PairwiseRankingBCEWithLogitsLoss(pos_weight=torch.tensor(2.))
    value = masked_loss(criterion, scores, labels, observed)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        scores, labels.unsqueeze(1), pos_weight=criterion.pos_weight)
    torch.testing.assert_close(value, expected)
    value.backward()
    assert torch.isfinite(scores.grad).all()
    assert criterion.last_ranking_pairs == 0


def test_validation_is_not_penalized_by_training_ranking_term():
    scores = torch.tensor([[[[[-1., 1.]]]]])
    labels = torch.tensor([[[[1., 0.]]]])
    observed = torch.ones_like(labels, dtype=torch.bool)
    hybrid = PairwiseRankingBCEWithLogitsLoss(pos_weight=torch.tensor(2.))
    baseline = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.))
    train = masked_loss(hybrid, scores, labels, observed)
    validation = masked_loss(hybrid, scores, labels, observed, training=False)
    torch.testing.assert_close(validation, masked_loss(baseline, scores, labels, observed))
    assert train > validation
    assert hybrid.last_ranking_pairs == 0


def test_empty_mask_resets_ranking_audit():
    criterion = PairwiseRankingBCEWithLogitsLoss()
    criterion.ranking_loss(torch.tensor([0., 1.]), torch.tensor([1., 0.]))
    result = masked_loss(criterion, torch.zeros(1, 1, 1, 1, 2),
                         torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 1, 2, dtype=torch.bool))
    assert result is None
    assert criterion.last_ranking_pairs == 0


def test_pair_sampling_is_bounded_and_reproducible():
    criterion = PairwiseRankingBCEWithLogitsLoss(ranking_max_samples=8)
    scores = torch.linspace(-10., 10., 2000, requires_grad=True)
    labels = torch.cat([torch.ones(1000), torch.zeros(1000)])
    torch.manual_seed(32)
    first = criterion.ranking_loss(scores, labels)
    torch.manual_seed(32)
    second = criterion.ranking_loss(scores, labels)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert criterion.last_ranking_pairs == 64
    first.backward()
    assert torch.isfinite(scores.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_ranking_is_float32_under_cuda_autocast():
    criterion = PairwiseRankingBCEWithLogitsLoss().cuda()
    scores = torch.tensor([-100., 100.], device='cuda', dtype=torch.float16, requires_grad=True)
    with torch.autocast('cuda'):
        loss = criterion.ranking_loss(scores, torch.tensor([1., 0.], device='cuda'))
    assert loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(scores.grad).all()


def test_default_and_explicit_bce_factory_options():
    config = resolve_training_config()['aspnn_main']
    hybrid = _build_fold_classification_criterion(config, 3., torch.device('cpu'))
    assert isinstance(hybrid, PairwiseRankingBCEWithLogitsLoss)
    assert hybrid.ranking_weight == .1
    assert hybrid.ranking_max_samples == 128
    config['classification_loss'] = 'pos_weight_bce'
    assert type(_build_fold_classification_criterion(config, 3., torch.device('cpu'))) is torch.nn.BCEWithLogitsLoss


def test_train_epoch_records_ranking_and_observed_only_pairs(tmp_path):
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Conv3d(1, 1, 1)

        def forward(self, features, spatial_coords=None, return_logits=False):
            return self.encoder(features)

    trainer = ACAWLR_VoxelTrainer(
        Probe(), device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path), log_dir=str(tmp_path / 'logs'))
    trainer.criterion = PairwiseRankingBCEWithLogitsLoss(pos_weight=torch.tensor(2.))
    batch = (torch.tensor([[[[[-1., 0., 1.]]]]]), torch.tensor([[[[0., 1., 0.]]]]),
             torch.zeros(1, 3), torch.tensor([[[[True, True, False]]]]))
    assert np.isfinite(trainer.train_epoch([batch]))
    assert trainer.last_train_loss_components['ranking_pairs'] == 1
    assert trainer.last_train_loss_components['pairwise_ranking'] > 0
    assert 'loss=BCE+rank pos_weight=2.000 rank_w=0.100' == trainer._classification_log_fields()
    if trainer.writer is not None:
        trainer.writer.close()


@pytest.mark.parametrize('options', [
    {'ranking_weight': -.1}, {'ranking_weight': np.nan},
    {'ranking_max_samples': 0}, {'ranking_max_samples': 1.5},
])
def test_invalid_ranking_configuration_fails(options):
    with pytest.raises(ValueError):
        resolve_training_config({'aspnn_main': options})


def test_voxel_entrypoints_use_fifty_epochs_and_patience_forty():
    for entrypoint in (VoxelPredictionPipeline, run_voxel_prediction):
        signature = inspect.signature(entrypoint)
        assert signature.parameters['n_epochs'].default == 50
        assert signature.parameters['early_stop'].default == 40
    signature = inspect.signature(ACAWLR_VoxelTrainer.train)
    assert signature.parameters['n_epochs'].default == 50
    assert signature.parameters['early_stop_patience'].default == 40
    tree = ast.parse((Path(__file__).parents[1] / 'run_example.py').read_text(encoding='utf-8-sig'))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'run_voxel_prediction']
    assert calls
    for call in calls:
        arguments = {item.arg: item.value for item in call.keywords}
        assert ast.literal_eval(arguments['n_epochs']) == 50
        assert ast.literal_eval(arguments['early_stop']) == 40
