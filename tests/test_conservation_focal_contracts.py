import pytest
import torch

from ACAWLR.conservation_layer import ConservationLoss
from ACAWLR.utils import AdaptiveFocalLoss


def test_conservation_loss_forwards_adaptive_focal_state():
    classifier = AdaptiveFocalLoss(
        alpha=0.65, gamma=1.5, alpha_min=0.65, alpha_max=0.75)
    loss = ConservationLoss(cls_loss=classifier)
    before = loss.get_alpha()
    classifier.record_batch_statistics(
        torch.tensor([1.0, 0.1]), torch.tensor([1.0, 0.0]))
    loss.update_alpha()
    assert loss.get_alpha() > before
    assert loss.get_alpha() <= 0.75


def test_conservation_loss_without_adaptive_classifier_is_safe():
    loss = ConservationLoss(cls_loss=torch.nn.BCEWithLogitsLoss())
    loss.update_alpha()
    assert loss.get_alpha() is None
    assert loss._grid_y_vals is None
