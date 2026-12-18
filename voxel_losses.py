import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PairwiseRankingBCEWithLogitsLoss(nn.BCEWithLogitsLoss):
    def __init__(self, pos_weight=None, ranking_weight=.1, ranking_max_samples=128):
        super().__init__(pos_weight=pos_weight)
        self.ranking_weight = float(ranking_weight)
        if not math.isfinite(self.ranking_weight) or self.ranking_weight < 0:
            raise ValueError('ranking_weight must be finite and non-negative')
        if (isinstance(ranking_max_samples, bool) or
                int(ranking_max_samples) != ranking_max_samples or
                int(ranking_max_samples) < 1):
            raise ValueError('ranking_max_samples must be a positive integer')
        self.ranking_max_samples = int(ranking_max_samples)
        self.last_ranking_loss = 0.
        self.last_ranking_pairs = 0

    def ranking_loss(self, logits, target):
        with torch.autocast(device_type=logits.device.type, enabled=False):
            scores = logits.float().reshape(-1)
            labels = target.reshape(-1)
            positive_scores = scores[labels > .5]
            negative_scores = scores[labels <= .5]
            if (not positive_scores.numel() or not negative_scores.numel() or
                    self.ranking_weight == 0):
                self.last_ranking_loss = 0.
                self.last_ranking_pairs = 0
                return scores.sum() * 0.
            if positive_scores.numel() > self.ranking_max_samples:
                indices = torch.randperm(positive_scores.numel(), device=scores.device)
                positive_scores = positive_scores[indices[:self.ranking_max_samples]]
            if negative_scores.numel() > self.ranking_max_samples:
                indices = torch.randperm(negative_scores.numel(), device=scores.device)
                negative_scores = negative_scores[indices[:self.ranking_max_samples]]
            differences = negative_scores.unsqueeze(0) - positive_scores.unsqueeze(1)
            loss = F.softplus(differences).mean()
            self.last_ranking_loss = float(loss.detach())
            self.last_ranking_pairs = differences.numel()
            return loss

    def forward(self, logits, target):
        return (super().forward(logits, target) +
                self.ranking_weight * self.ranking_loss(logits, target))
