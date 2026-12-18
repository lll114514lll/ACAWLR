#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 训练工具

包括：
- 训练和评估循环
- 指标：ROC-AUC、F1、精确率、召回率、R2、RMSE
- 早停和模型检查点
- 学习率调度

优化器与调度器参考 GNNWR models.py 中的 init_optimizer 实现：
  Optimizers: SGD, Adam, AdamW, RMSprop, Adagrad, Adadelta  (全部已接入)
  Schedulers: MultiStepLR, CosineAnnealingLR, CosineAnnealingWarmRestarts,
              ReduceLROnPlateau, LambdaLR, StepLR, Constant  (全部已接入)
"""

import os
import copy
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from contextlib import nullcontext

# TensorBoard is optional.  Import it lazily so importing ACAWLR does not emit
# third-party deprecation warnings (or fail when protobuf/tensorboard versions
# are incompatible).  The warning filter is scoped to this legacy dependency.
SummaryWriter = None
_SUMMARY_WRITER_INITIALIZED = False


def _get_summary_writer():
    global SummaryWriter, _SUMMARY_WRITER_INITIALIZED
    if _SUMMARY_WRITER_INITIALIZED:
        return SummaryWriter
    _SUMMARY_WRITER_INITIALIZED = True
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore', category=DeprecationWarning,
                message=r'.*distutils Version classes are deprecated.*')
            from torch.utils.tensorboard import SummaryWriter as writer_cls
        SummaryWriter = writer_cls
    except Exception:
        # TensorBoard remains an optional diagnostic sink; training must work
        # without it when the installed protobuf stack is incompatible.
        SummaryWriter = None
    return SummaryWriter
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    f1_score, precision_score, recall_score,
    balanced_accuracy_score, matthews_corrcoef,
    r2_score, mean_squared_error, confusion_matrix
)
import datetime
from .voxel_losses import PairwiseRankingBCEWithLogitsLoss


# ==============================================================================
# Focal Loss + Multi-Task Loss
# ==============================================================================

class AdaptiveFocalLoss(nn.Module):
    """
    Focal Loss with dynamic α adjustment based on per-class loss ratio.

    每轮训练后从正/负样本平均 BCE loss 的比值计算新 α:
      ratio = L_pos / L_neg
      α_target = ratio / (1 + ratio)
      α ← EMA(α, α_target)  # 平滑更新，避免剧烈波动

    α 从 0.65 启动，随训练动态调整，钳制在 [0.65, 0.99]。
    上限保留至少 0.01 的负样本权重，避免正类强化时完全忽略负类。

    含义: 训练初期给予正样本较高权重，聚焦矿化段学习;
          正样本更难 (L_pos >> L_neg) → α↑ → 加强聚焦正样本;
          正样本较易时 α 可回落，但不低于0.65。
    """
    def __init__(self, alpha=0.65, gamma=1.5, reduction='mean', momentum=0.9,
                 alpha_min=0.65, alpha_max=0.99, loss_momentum=0.9):
        # alpha 是正样本权重；动态范围固定为 [0.65, 0.99]。
        super(AdaptiveFocalLoss, self).__init__()
        if not (0.0 <= momentum < 1.0 and 0.0 <= loss_momentum < 1.0):
            raise ValueError('momentum and loss_momentum must be in [0, 1)')
        if not (0.0 <= alpha_min <= alpha_max <= 1.0):
            raise ValueError('alpha bounds must satisfy 0 <= min <= max <= 1')
        self.register_buffer('alpha', torch.tensor(float(alpha)))
        self.gamma = gamma
        self.reduction = reduction
        self.momentum = momentum
        self.loss_momentum = loss_momentum
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.register_buffer('running_loss_pos', torch.tensor(0.0))
        self.register_buffer('running_loss_neg', torch.tensor(0.0))
        self.register_buffer('_step_count', torch.tensor(0, dtype=torch.long))
        self.register_buffer('_epoch_pos_sum', torch.tensor(0.0))
        self.register_buffer('_epoch_neg_sum', torch.tensor(0.0))
        self.register_buffer('_epoch_pos_count', torch.tensor(0, dtype=torch.long))
        self.register_buffer('_epoch_neg_count', torch.tensor(0, dtype=torch.long))

    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)

        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

    @torch.no_grad()
    def record_batch_statistics(self, bce, target, mask=None):
        """Accumulate unweighted BCE for observed training voxels only."""
        observed = (torch.ones_like(target, dtype=torch.bool) if mask is None
                    else mask.to(dtype=torch.bool))
        positive = observed & (target > 0.5)
        negative = observed & (target <= 0.5)
        self._epoch_pos_sum.add_(bce.detach()[positive].sum().to(self._epoch_pos_sum))
        self._epoch_neg_sum.add_(bce.detach()[negative].sum().to(self._epoch_neg_sum))
        self._epoch_pos_count.add_(positive.sum().to(self._epoch_pos_count))
        self._epoch_neg_count.add_(negative.sum().to(self._epoch_neg_count))

    @torch.no_grad()
    def update_alpha(self):
        """Update alpha once using both classes from the current epoch."""
        if self._epoch_pos_count.item() and self._epoch_neg_count.item():
            positive = self._epoch_pos_sum / self._epoch_pos_count
            negative = self._epoch_neg_sum / self._epoch_neg_count
            self.running_loss_pos.lerp_(positive, 1.0 - self.loss_momentum)
            self.running_loss_neg.lerp_(negative, 1.0 - self.loss_momentum)
            target = (positive / (positive + negative + 1e-8)).clamp(
                self.alpha_min, self.alpha_max)
            self.alpha.lerp_(target.to(self.alpha), 1.0 - self.momentum)
        self._epoch_pos_sum.zero_()
        self._epoch_neg_sum.zero_()
        self._epoch_pos_count.zero_()
        self._epoch_neg_count.zero_()
        self._step_count.add_(1)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for name in ('_step_count', '_epoch_pos_sum', '_epoch_neg_sum',
                     '_epoch_pos_count', '_epoch_neg_count'):
            state_dict.setdefault(prefix + name, getattr(self, name).clone())
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def get_alpha(self):
        return float(self.alpha.item())


class MultiTaskLoss(nn.Module):
    """
    多任务损失: 二元矿化分类 + 厚度回归 (v0.5.1)

      L = L_focal(binary) + reg_weight * L_smooth_l1(thickness)

    厚度损失仅在 mineralized voxels (target > 0) 上计算,
    自适应 α 由内部 AdaptiveFocalLoss 管理。
    """
    def __init__(self, cls_loss=None, reg_weight=0.2):
        super(MultiTaskLoss, self).__init__()
        self.cls_loss = cls_loss if cls_loss is not None else AdaptiveFocalLoss(
            alpha=0.65, gamma=1.5, alpha_min=0.65, alpha_max=0.99)
        self.reg_loss = nn.SmoothL1Loss(reduction='none')
        self.reg_weight = reg_weight

    def forward(self, outputs, targets, thickness_gt=None):
        """
        参数:
          outputs: (cls_logits, thick_logits) — ASPNN 双头输出
          targets: (B,1,D,H,W) — 二元矿化标签
          thickness_gt: (B,1,D,H,W) — 连续厚度 (log1p) 标签, 可选
        """
        cls_logits, thick_logits = outputs
        cls_loss = self.cls_loss(cls_logits, targets)

        if thickness_gt is not None and thick_logits is not None:
            # 仅在矿化体素上计算厚度损失
            mask = (targets > 0.5).float().detach()
            n_pos = mask.sum() + 1
            reg_per_voxel = self.reg_loss(thick_logits, thickness_gt)
            reg_loss = (reg_per_voxel * mask).sum() / n_pos
        else:
            reg_loss = torch.tensor(0.0, device=cls_loss.device)

        return cls_loss + self.reg_weight * reg_loss

    def update_alpha(self):
        """委托 AdaptiveFocalLoss 更新 α."""
        if hasattr(self.cls_loss, 'update_alpha'):
            self.cls_loss.update_alpha()

    def get_alpha(self):
        if hasattr(self.cls_loss, 'get_alpha'):
            return self.cls_loss.get_alpha()
        return 0.5


# ==============================================================================
# Metrics
# ==============================================================================

def compute_reliability_metrics(probabilities, labels, n_bins=10):
    """Compute fail-safe Brier/ECE/MCE diagnostics on one evaluation domain."""
    probability = np.asarray(probabilities, dtype=float).reshape(-1)
    label = np.asarray(labels, dtype=float).reshape(-1)
    finite = np.isfinite(probability) & np.isfinite(label)
    probability, label = probability[finite], label[finite]
    probability = np.clip(probability, 0.0, 1.0)
    label = (label > 0.5).astype(np.int8)
    result = {
        'sample_count': int(len(label)),
        'positive_count': int(label.sum()),
        'negative_count': int(len(label) - label.sum()),
        'brier': None, 'ece': None, 'mce': None,
        'bin_edges': [], 'bin_counts': [], 'mean_confidence': [],
        'event_frequency': [], 'valid': False, 'undefined_reason': None,
    }
    if len(label) == 0:
        result['undefined_reason'] = 'no_finite_samples'
        return result
    result['brier'] = float(np.mean((probability - label) ** 2))
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_index = np.minimum(
        np.digitize(probability, edges[1:-1], right=False), n_bins - 1)
    gaps = []
    for index in range(n_bins):
        selected = bin_index == index
        count = int(selected.sum())
        result['bin_counts'].append(count)
        if not count:
            result['mean_confidence'].append(None)
            result['event_frequency'].append(None)
            continue
        confidence = float(probability[selected].mean())
        frequency = float(label[selected].mean())
        result['mean_confidence'].append(confidence)
        result['event_frequency'].append(frequency)
        gaps.append((count / len(label), abs(confidence - frequency)))
    result['ece'] = float(sum(weight * gap for weight, gap in gaps))
    result['mce'] = float(max((gap for _, gap in gaps), default=0.0))
    result['bin_edges'] = edges.tolist()
    result['valid'] = bool(result['positive_count'] > 0 and result['negative_count'] > 0)
    if not result['valid']:
        result['undefined_reason'] = 'single_class_labels'
    return result


class ProspectMetrics:
    """
计算矿产潜力预测的评估指标。

支持二元分类（存在/不存在）和回归（品位）。
    """

    def __init__(self, y_true, y_pred, threshold=0.5, mode='binary'):
        """
参数：
y_true：真实值
y_pred：预测值（二元模式下的概率）
threshold：二分类的决策阈值
mode：'binary' 表示分类，'regression' 表示连续值回归
        """
        self.y_true = np.asarray(y_true).flatten()
        self.y_pred = np.asarray(y_pred).flatten()
        self.threshold = threshold
        self.mode = mode
        self._compute()

    def _compute(self):
        # ── 自动检测: 若标记为 binary 但 target 含 >2 类, 自动切换为 multiclass ──
        unique_targets = np.unique(self.y_true)
        n_classes = len(unique_targets)
        effective_mode = self.mode
        if self.mode == 'binary' and n_classes > 2:
            effective_mode = 'multiclass'
            print(f"  [ProspectMetrics] 检测到 {n_classes} 类 (非二元), 自动切换为多分类评估")

        if effective_mode == 'multiclass':
            y_true_int = self.y_true.astype(int)
            y_pred_int = np.argmax(self.y_pred.reshape(-1, n_classes), axis=1) if self.y_pred.ndim == 2 and self.y_pred.shape[1] == n_classes else self.y_pred.astype(int)
            y_score = self.y_pred if self.y_pred.ndim == 2 else np.eye(n_classes)[y_pred_int]

            try:
                self.auc = roc_auc_score(y_true_int, y_score, multi_class='ovr', average='macro')
            except Exception:
                self.auc = 1.0 / n_classes  # fallback: random chance
            self.f1 = f1_score(y_true_int, y_pred_int, average='macro', zero_division=0)
            self.precision = precision_score(y_true_int, y_pred_int, average='macro', zero_division=0)
            self.recall = recall_score(y_true_int, y_pred_int, average='macro', zero_division=0)
            self.accuracy = (y_pred_int == y_true_int).mean()
            self.cm = confusion_matrix(y_true_int, y_pred_int)
            self.n_classes = n_classes

        elif effective_mode == 'binary':
            y_pred_bin = (self.y_pred >= self.threshold).astype(int)
            y_true_bin = self.y_true.astype(int)

            if len(unique_targets) == 2:
                self.auc = roc_auc_score(y_true_bin, self.y_pred)
                self.average_precision = average_precision_score(y_true_bin, self.y_pred)
                self.interval_pr_auc_ap = self.average_precision
                self.brier = brier_score_loss(y_true_bin, self.y_pred)
                self.reliability = compute_reliability_metrics(
                    self.y_pred, y_true_bin)
                self.ece = self.reliability['ece']
                self.mce = self.reliability['mce']
                self.mcc = matthews_corrcoef(y_true_bin, y_pred_bin)
                self.valid_binary_ranking = True
            else:
                self.auc = np.nan
                self.average_precision = np.nan
                self.interval_pr_auc_ap = np.nan
                self.brier = np.nan
                self.reliability = compute_reliability_metrics(
                    self.y_pred, y_true_bin)
                self.ece = self.reliability['ece']
                self.mce = self.reliability['mce']
                self.mcc = np.nan
                self.valid_binary_ranking = False
            self.f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
            self.precision = precision_score(y_true_bin, y_pred_bin, zero_division=0)
            self.recall = recall_score(y_true_bin, y_pred_bin, zero_division=0)
            self.accuracy = (y_pred_bin == y_true_bin).mean()
            self.cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])

        else:
            self.rmse = np.sqrt(mean_squared_error(self.y_true, self.y_pred))
            self.r2 = r2_score(self.y_true, self.y_pred)
            self.mae = np.mean(np.abs(self.y_true - self.y_pred))

    def summary(self):
        """Return a formatted summary string."""
        if hasattr(self, 'n_classes'):
            return (f"AUC(ovr)={self.auc:.4f} F1(macro)={self.f1:.4f} "
                    f"Precision={self.precision:.4f} Recall={self.recall:.4f} "
                    f"Accuracy={self.accuracy:.4f} ({self.n_classes}类)")
        elif self.mode == 'binary':
            return (f"AUC={self.auc:.4f} AP={getattr(self, 'interval_pr_auc_ap', np.nan):.4f} "
                    f"Brier={getattr(self, 'brier', np.nan):.4f} F1={self.f1:.4f} "
                    f"Precision={self.precision:.4f} Recall={self.recall:.4f} "
                    f"MCC={self.mcc:.4f}")
        else:
            return f"RMSE={self.rmse:.4f} R2={self.r2:.4f} MAE={self.mae:.4f}"


# ==============================================================================
# Trainer for Tabular ACAWLR
# ==============================================================================

class ACAWLR_TabularTrainer:
    """
ACAWLR_Tabular 模型的训练器。

参数
----------
model: ACAWLR_Tabular
要训练的模型
device: torch.device
训练所用的设备
optimizer: str
优化器名称 (参考 GNNWR init_optimizer):
  'Adam' (当前调试启用), 'SGD', 'AdamW', 'RMSprop', 'Adagrad', 'Adadelta'
lr: float
初始学习率
weight_decay: float
用于正则化的权重衰减
scheduler: str 或 None
学习率调度器:
  'Reduce' (当前调试启用), 'Cosine', 'CosineWarmRestarts',
  'MultiStep', 'Step', 'Lambda' (Special), 'Constant'
scheduler_params: dict
调度器的参数 (参见 GNNWR optimizer_params)
model_save_dir: str
保存模型检查点的目录
log_dir: str
tensorboard 日志的目录
use_class_weights: bool
是否使用类别平衡的损失权重
    """

    def __init__(self, model, device=None,
                 optimizer='Adam', lr=1e-3, weight_decay=1e-4,
                 scheduler='Reduce', scheduler_params=None,
                 model_save_dir='./checkpoints',
                 log_dir='./logs',
                 use_class_weights=True, mode='binary',
                 aniso_enabled=False,
                 lambda_anchor=0.0,
                 loss_type='bce', focal_gamma=1.5, artifact_metadata=None):
        self.model = model
        self.device = (torch.device(device) if device is not None else
                       torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model.to(self.device)
        self.mode = mode
        self.artifact_metadata = copy.deepcopy(artifact_metadata or {})

        # v0.9.1: ASPNN-augmented training mode
        self.aniso_enabled = aniso_enabled
        self.lambda_anchor = lambda_anchor
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma
        self._geo_feature_debug_printed = False

        if scheduler_params is None:
            scheduler_params = {}

        # Loss function
        self.use_class_weights = use_class_weights and (mode == 'binary')
        if mode == 'regression':
            self.criterion = nn.MSELoss()
        elif loss_type == 'adaptive_focal':
            self.criterion = AdaptiveFocalLoss(alpha=0.65, gamma=focal_gamma,
                                              alpha_min=0.65, alpha_max=0.99)
        else:
            self.criterion = nn.BCEWithLogitsLoss()

        # ── 优化器 (全部接入) ──
        self.optimizer_name = optimizer
        if optimizer == "Adam":
            self.optimizer = optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer == "SGD":
            self.optimizer = optim.SGD(
                self.model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        elif optimizer == "AdamW":
            self.optimizer = optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer == "RMSprop":
            self.optimizer = optim.RMSprop(
                self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer == "Adagrad":
            self.optimizer = optim.Adagrad(
                self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer == "Adadelta":
            self.optimizer = optim.Adadelta(
                self.model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"不支持的优化器: {optimizer}。"
                             f"可选: Adam, SGD, AdamW, RMSprop, Adagrad, Adadelta")

        # ── 学习率调度器 (全部接入) ──
        self.scheduler = None
        self.scheduler_name = scheduler
        self.scheduler_params = dict(scheduler_params)
        self.scheduler_monitor = str(
            scheduler_params.get('reduce_monitor', 'val_loss')).lower()
        if self.scheduler_monitor not in {
                'val_loss', 'val_ap', 'val_auc', 'val_mcc', 'val_cls'}:
            raise ValueError(f'unsupported reduce_monitor: {self.scheduler_monitor}')
        self.scheduler_effective_monitor = 'none'

        if scheduler == 'Reduce':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min',
                factor=float(scheduler_params.get('reduce_factor', 0.5)),
                patience=int(scheduler_params.get('reduce_patience', 20)),
                threshold=float(scheduler_params.get('reduce_min_delta', 0.0)),
                threshold_mode='abs',
                min_lr=float(scheduler_params.get('reduce_min_lr', 1e-6)))
        elif scheduler == 'MultiStep':
            milestones = scheduler_params.get('scheduler_milestones', [15, 30])
            gamma = scheduler_params.get('scheduler_gamma', 0.5)
            self.scheduler = optim.lr_scheduler.MultiStepLR(
                self.optimizer, milestones=milestones, gamma=gamma)
        elif scheduler == 'Cosine':
            T_max = scheduler_params.get('scheduler_T_max', 80)
            eta_min = scheduler_params.get('scheduler_eta_min', 1e-6)
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=T_max, eta_min=eta_min)
        elif scheduler == 'CosineWarmRestarts':
            T_0 = scheduler_params.get('scheduler_T_0', 40)
            T_mult = scheduler_params.get('scheduler_T_mult', 3)
            eta_min = scheduler_params.get('scheduler_eta_min', 1e-6)
            self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min)
        elif scheduler == 'Step':
            step_size = scheduler_params.get('step_size', 12)
            gamma = scheduler_params.get('scheduler_gamma', 0.5)
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=step_size, gamma=gamma)
        elif scheduler == 'Lambda':
            maxlr = scheduler_params.get('maxlr', 0.1)
            minlr = scheduler_params.get('minlr', 0.01)
            upepoch = scheduler_params.get('upepoch', 10000)
            uprate = (maxlr - minlr) / upepoch
            decayepoch = scheduler_params.get('decayepoch', 20000)
            decayrate = scheduler_params.get('decayrate', 0.95)
            stop_change_epoch = scheduler_params.get('stop_change_epoch', 30000)
            stop_lr = scheduler_params.get('stop_lr', 0.001)
            lambda_lr = lambda epoch: epoch * uprate + minlr if epoch < upepoch else (
                maxlr if epoch < decayepoch else maxlr * (
                        decayrate ** ((epoch - decayepoch) // 200))) if epoch < stop_change_epoch else stop_lr
            self.scheduler = optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda=lambda_lr)
        elif scheduler == 'Constant':
            self.scheduler = optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda=lambda epoch: 1)
        elif scheduler is not None:
            raise ValueError(f"不支持的调度器: {scheduler}。"
                             f"可选: Reduce, MultiStep, Cosine, CosineWarmRestarts, Step, Lambda, Constant")

        self.model_save_dir = model_save_dir
        os.makedirs(model_save_dir, exist_ok=True)

        # Logging
        writer_cls = _get_summary_writer()
        self.writer = writer_cls(log_dir) if writer_cls else None
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_val_auc = float('-inf') if mode == 'binary' else 0.0
        self.best_epoch = 0
        self.no_improve_epochs = 0

    def _step_validation_scheduler(self, val_loss, val_metrics):
        previous_monitor = self.scheduler_effective_monitor
        self.scheduler_effective_monitor = 'none'
        self.last_scheduler_info = {
            'configured_monitor': self.scheduler_monitor,
            'monitor': 'none', 'value': None, 'fallback_reason': None,
        }
        if self.scheduler is None:
            return
        if (getattr(self, 'training_validation_status', 'independent') !=
                'independent' or not np.isfinite(val_loss)):
            self.scheduler_effective_monitor = 'train_only'
            self.last_scheduler_info['monitor'] = 'train_only'
            self.last_scheduler_info['fallback_reason'] = 'validation_unavailable'
            return
        if not isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step()
            self.scheduler_effective_monitor = 'epoch'
            self.last_scheduler_info['monitor'] = 'epoch'
            return
        metrics = {
            'val_loss': float(val_loss), 'val_cls': float(val_loss),
            'val_ap': float(getattr(val_metrics, 'interval_pr_auc_ap', np.nan)),
            'val_auc': float(getattr(val_metrics, 'auc', np.nan)),
            'val_mcc': float(getattr(val_metrics, 'mcc', np.nan)),
        }
        monitored = self.scheduler_monitor
        if monitored in {'val_ap', 'val_auc', 'val_mcc'} and not bool(
                getattr(val_metrics, 'valid_binary_ranking', False)):
            monitored = 'val_loss'
        if not np.isfinite(metrics[monitored]):
            monitored = 'val_loss'
        self.scheduler_effective_monitor = monitored
        if monitored != self.scheduler_monitor:
            print(f'  [WARN] Reduce {self.scheduler_monitor} unavailable; using val_loss')
            self.last_scheduler_info['fallback_reason'] = (
                f'{self.scheduler_monitor}_undefined')
        value = (-metrics[monitored] if monitored in {
            'val_ap', 'val_auc', 'val_mcc'} else metrics[monitored])
        if previous_monitor not in {'none', 'train_only', monitored}:
            self.scheduler.best = self.scheduler.mode_worse
            self.scheduler.num_bad_epochs = 0
            self.scheduler.cooldown_counter = 0
        self.scheduler.step(value)
        self.last_scheduler_info['monitor'] = monitored
        self.last_scheduler_info['value'] = value

    def set_class_weights(self, train_dataset):
        """从训练数据集中计算类别权重以处理数据不平衡。"""
        y = train_dataset.y.flatten()
        n_pos = y.sum()
        n_neg = len(y) - n_pos
        if n_pos > 0 and n_neg > 0:
            if self.loss_type == 'adaptive_focal':
                print("  AdaptiveFocalLoss 启用: 跳过 BCE pos_weight 覆盖")
                return
            pos_weight = n_neg / n_pos
            self.criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight]).to(self.device))

    def _make_zero_aniso(self, x_feat):
        sw = getattr(self.model, 'spatial_weight_net', None)
        md = getattr(self.model, 'spatial_dim', 3) if sw else 3
        ad = max(getattr(sw, 'spatial_dim', md) - md, 1) if sw else 8
        ad = int(getattr(self.model, 'aniso_feat_dim', ad))
        return x_feat.new_zeros(x_feat.size(0), ad), x_feat.new_zeros(x_feat.size(0), 1)

    def _split_geological_features(self, aniso, x_feat):
        """Legacy adapter: named prior fields must be handled upstream.

        The first column remains accepted only for old checkpoints. New OOF
        datasets pass prior_probability explicitly and never scale it as a
        feature.
        """
        if aniso is None or aniso.size(1) == 0:
            encoding, _ = self._make_zero_aniso(x_feat)
            return encoding, x_feat.new_full((x_feat.size(0), 1), 0.5)
        aspnn_prospect = aniso[:, 0:1]
        aniso_encoding = aniso[:, 1:]
        sw = getattr(self.model, 'spatial_weight_net', None)
        md = getattr(self.model, 'spatial_dim', 3) if sw else 3
        expected = max(getattr(sw, 'spatial_dim', md) - md, 1) if sw else aniso_encoding.size(1)
        expected = int(getattr(self.model, 'aniso_feat_dim', expected))
        if aniso_encoding.size(1) < expected:
            pad = x_feat.new_zeros(x_feat.size(0), expected - aniso_encoding.size(1))
            aniso_encoding = torch.cat([aniso_encoding, pad], dim=1)
        elif aniso_encoding.size(1) > expected:
            aniso_encoding = aniso_encoding[:, :expected]
        if not self._geo_feature_debug_printed:
            print(f"  GeologicalGNNWR legacy增强输入: prior mean={aspnn_prospect.mean().item():.3f} "
                  f"std={aspnn_prospect.std().item():.3f}; aniso_dim={aniso_encoding.size(1)}")
            self._geo_feature_debug_printed = True
        return aniso_encoding, aspnn_prospect

    def _geological_batch_logits(self, batch, features, spatial, encoding):
        if len(batch) == 6:
            prior = batch[3].to(self.device)
            availability = batch[4].to(self.device)
            return self.model(
                features, spatial, encoding, prior_probability=prior,
                prior_available=availability, return_logits=True), prior
        encoding, prior = self._split_geological_features(encoding, features)
        return self.model(features, spatial, encoding,
                          aspnn_prospect=prior, return_logits=True), prior

    def _checked_tabular_loss(self, logits, target):
        if logits.shape != target.shape:
            raise ValueError(f'tabular logits/target shape mismatch: {logits.shape} vs {target.shape}')
        if not torch.isfinite(logits).all() or not torch.isfinite(target).all():
            raise ValueError('nonfinite tabular logits/target')
        if self.mode == 'binary' and ((target < 0).any() or (target > 1).any()):
            raise ValueError('binary tabular target outside [0, 1]')
        return self.criterion(logits, target)

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        all_preds, all_targets = [], []

        for batch in train_loader:
            x_feat = batch[0].to(self.device)
            spatial = batch[1].to(self.device)
            y = batch[2].to(self.device)

            # v0.9.1: augmented format detection
            # AugmentedTabularDataset → (x, spatial, aniso, y)  — batch[2] has >1 columns
            # TabularProspectDataset    → (x, spatial, y, id)    — batch[2] has 1 column
            _is_augmented = (self.aniso_enabled and len(batch) >= 4
                             and batch[2].ndim == 2 and batch[2].size(1) >= 1)
            if _is_augmented:
                aniso = batch[2].to(self.device)
                y = batch[5 if len(batch) == 6 else 3].to(self.device)
            else:
                y = batch[2].to(self.device)
                if self.aniso_enabled:
                    aniso = None
                else:
                    aniso = None

            self.optimizer.zero_grad()

            aspnn_prospect = None
            if self.aniso_enabled:
                logits, aspnn_prospect = self._geological_batch_logits(
                    batch, x_feat, spatial, aniso)
            else:
                logits = self.model(x_feat, spatial, return_logits=True)

            # Main classification loss
            loss = self._checked_tabular_loss(logits, y)

            # v0.9.1: ASPNN prospect anchor loss
            # Only active when prospect values carry real signal (positive mean),
            # preventing degradation from zero-filled or poorly-calibrated ASPNN output.
            if (len(batch) != 6 and self.lambda_anchor > 0 and self.aniso_enabled
                    and aspnn_prospect is not None
                    and aspnn_prospect.mean() > 0.01):
                anchor_loss = torch.nn.functional.mse_loss(
                    torch.sigmoid(logits), aspnn_prospect)
                loss = loss + self.lambda_anchor * anchor_loss

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * x_feat.size(0)
            if self.mode == 'regression':
                all_preds.append(logits.detach().cpu().numpy())
            else:
                all_preds.append(torch.sigmoid(logits).detach().cpu().numpy())
            all_targets.append(y.detach().cpu().numpy())

        avg_loss = total_loss / len(train_loader.dataset)
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        metrics = ProspectMetrics(all_targets, all_preds, mode=self.mode)
        return avg_loss, metrics

    @torch.no_grad()
    def validate_epoch(self, val_loader):
        self.model.eval()
        total_loss = 0.0
        all_preds, all_targets = [], []

        for batch in val_loader:
            x_feat = batch[0].to(self.device)
            spatial = batch[1].to(self.device)

            # v0.9.2: augmented format detection
            _is_aug = (self.aniso_enabled and len(batch) >= 4
                       and batch[2].ndim == 2 and batch[2].size(1) >= 1)
            if _is_aug:
                aniso = batch[2].to(self.device)
                y = batch[5 if len(batch) == 6 else 3].to(self.device)
            else:
                y = batch[2].to(self.device)
                if self.aniso_enabled:
                    aniso = None
                else:
                    aniso = None

            if self.aniso_enabled:
                logits, aspnn_prospect = self._geological_batch_logits(
                    batch, x_feat, spatial, aniso)
            else:
                logits = self.model(x_feat, spatial, return_logits=True)

            loss = self._checked_tabular_loss(logits, y)

            total_loss += loss.item() * x_feat.size(0)
            if self.mode == 'regression':
                all_preds.append(logits.cpu().numpy())
            else:
                all_preds.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(y.cpu().numpy())

        avg_loss = total_loss / len(val_loader.dataset)
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        metrics = ProspectMetrics(all_targets, all_preds, mode=self.mode)
        return avg_loss, metrics

    def train(self, train_loader, val_loader, n_epochs=100,
              early_stop_patience=50, print_freq=10):
        """
完整的训练循环。

返回：
包含训练历史的字典
        """
        # 将训练集缩放参数挂到模型上, 供下游 GNNWR 推理 (run_gnnwr_on_high_voxels)
        # 复用同一 minmax/standard 缩放, 避免喂入未归一化的原始 UTM 坐标/特征。
        _ds = getattr(train_loader, 'dataset', None)
        if _ds is not None:
            if getattr(_ds, 'x_scale_info', None) is not None:
                self.model.x_scale_info = _ds.x_scale_info
            if getattr(_ds, 'spatial_scale_info', None) is not None:
                self.model.spatial_scale_info = _ds.spatial_scale_info
            if hasattr(_ds, 'scale_fn'):
                self.model.scale_fn = _ds.scale_fn

        if (val_loader is None or
                getattr(self, 'training_validation_status', 'independent') !=
                'independent'):
            self.scheduler_effective_monitor = 'train_only'
            for epoch in range(n_epochs):
                train_loss, _ = self.train_epoch(train_loader)
                self.train_losses.append(train_loss)
            if n_epochs:
                torch.save({
                    'epoch': n_epochs - 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_effective_monitor': 'train_only',
                }, os.path.join(self.model_save_dir, 'last_model.pt'))
            if self.writer:
                self.writer.close()
            return {
                'train_losses': self.train_losses, 'val_losses': [],
                'best_epoch': None, 'best_val_loss': None,
                'scheduler_effective_monitor': 'train_only',
            }

        for epoch in range(n_epochs):
            train_loss, train_metrics = self.train_epoch(train_loader)
            val_loss, val_metrics = self.validate_epoch(val_loader)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            self._step_validation_scheduler(val_loss, val_metrics)

            # Logging
            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                if self.mode == 'regression':
                    self.writer.add_scalar('Metrics/RMSE', val_metrics.rmse, epoch)
                    self.writer.add_scalar('Metrics/R2', val_metrics.r2, epoch)
                else:
                    self.writer.add_scalar('Metrics/AUC', val_metrics.auc, epoch)
                    self.writer.add_scalar('Metrics/F1', val_metrics.f1, epoch)
                self.writer.add_scalar('LR', self.optimizer.param_groups[0]['lr'], epoch)

            if epoch % print_freq == 0 or epoch == n_epochs - 1:
                print(f"Epoch {epoch+1}/{n_epochs} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Val Loss: {val_loss:.4f} | "
                      f"Val {val_metrics.summary()}")

            if self.scheduler_effective_monitor == 'train_only':
                raise RuntimeError('tabular validation metrics must be finite for model selection')
            # Binary checkpoint selection is led by interval AP. F1/recall
            # remain diagnostics; single-class folds are explicitly invalid.
            is_better = False
            if self.mode == 'regression':
                is_better = val_loss < self.best_val_loss
            else:
                val_score = float(val_metrics.interval_pr_auc_ap)
                is_better = (bool(val_metrics.valid_binary_ranking) and
                             val_score > self.best_val_auc)
            if is_better:
                self.best_val_loss = val_loss
                self.best_val_auc = val_score if self.mode != 'regression' else val_metrics.auc
                self.best_epoch = epoch
                self.no_improve_epochs = 0
                ckpt = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_auc': val_metrics.auc,
                    'val_average_precision': (val_metrics.interval_pr_auc_ap
                                              if self.mode != 'regression' else None),
                    'val_brier': (val_metrics.brier if self.mode != 'regression' else None),
                    'val_score': self.best_val_auc if self.mode != 'regression' else val_metrics.auc,
                    'val_f1': val_metrics.f1,
                    'val_recall': val_metrics.recall,
                    'mode': self.mode,
                    'artifact_metadata': copy.deepcopy(self.artifact_metadata),
                    'scheduler_effective_monitor': self.scheduler_effective_monitor,
                }
                if self.mode == 'regression':
                    ckpt['val_rmse'] = val_metrics.rmse
                torch.save(ckpt, os.path.join(self.model_save_dir, 'best_model.pt'))
            else:
                self.no_improve_epochs += 1

            last_ckpt = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': (
                    self.scheduler.state_dict() if self.scheduler is not None else None),
                'best_epoch': self.best_epoch,
                'best_val_loss': self.best_val_loss,
                'best_val_score': self.best_val_auc,
                'train_losses': list(self.train_losses),
                'val_losses': list(self.val_losses),
                'mode': self.mode,
                'scheduler_effective_monitor': self.scheduler_effective_monitor,
                'artifact_metadata': copy.deepcopy(self.artifact_metadata),
            }
            torch.save(last_ckpt, os.path.join(
                self.model_save_dir, 'last_model.pt'))

            # Early stopping
            if early_stop_patience > 0 and self.no_improve_epochs >= early_stop_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        if self.writer:
            self.writer.close()
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_epoch': self.best_epoch,
            'best_val_loss': self.best_val_loss,
            'scheduler_effective_monitor': self.scheduler_effective_monitor,
        }

    def load_best_model(self):
        """Load the best saved model."""
        ckpt = torch.load(os.path.join(self.model_save_dir, 'best_model.pt'),
                         map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.artifact_metadata = copy.deepcopy(ckpt.get('artifact_metadata', self.artifact_metadata))
        return ckpt

    @torch.no_grad()
    def predict(self, data_loader):
        """Generate predictions for a dataset — 与 train/validate 保持一致。"""
        self.model.eval()
        all_preds = []
        for batch in data_loader:
            x_feat = batch[0].to(self.device)
            spatial = batch[1].to(self.device)

            # v0.9.2: augmented format detection
            _is_aug = (self.aniso_enabled and len(batch) >= 4
                       and batch[2].ndim == 2 and batch[2].size(1) >= 1)
            if _is_aug:
                aniso = batch[2].to(self.device)
            else:
                if self.aniso_enabled:
                    aniso = None
                else:
                    aniso = None

            if self.aniso_enabled:
                logits, aspnn_prospect = self._geological_batch_logits(
                    batch, x_feat, spatial, aniso)
            else:
                logits = self.model(x_feat, spatial, return_logits=True)

            if self.mode == 'regression':
                preds = logits  # 直接输出米
            else:
                preds = torch.sigmoid(logits)
            all_preds.append(preds.cpu().numpy())
        return np.concatenate(all_preds)

    @torch.no_grad()
    def calibrate_threshold(self, val_loader, metrics='f1', min_precision=0.30):
        """
        在验证集上扫描最优阈值, 存储为 self._best_threshold.
        后续 predict() 或 evaluate() 调用将使用此阈值。
        """
        self.model.eval()
        all_preds, all_targets = [], []
        for batch in val_loader:
            x_feat = batch[0].to(self.device)
            spatial = batch[1].to(self.device)

            # v0.9.2: augmented format detection
            _is_aug = (self.aniso_enabled and len(batch) >= 4
                       and batch[2].ndim == 2 and batch[2].size(1) >= 1)
            if _is_aug:
                aniso = batch[2].to(self.device)
                y = batch[5 if len(batch) == 6 else 3].to(self.device)
            else:
                y = batch[2].to(self.device)
                if self.aniso_enabled:
                    aniso = None
                else:
                    aniso = None

            if self.aniso_enabled:
                logits, aspnn_prospect = self._geological_batch_logits(
                    batch, x_feat, spatial, aniso)
            else:
                logits = self.model(x_feat, spatial, return_logits=True)

            all_preds.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(y.cpu().numpy())
        yv = np.concatenate(all_targets).flatten()
        pv = np.concatenate(all_preds).flatten()

        best_t, best_v = 0.5, -1.0
        best_stats = (0.0, 0.0, 0.0)
        fallback = (0.5, -1.0, (0.0, 0.0, 0.0))
        for t in np.arange(0.05, 0.96, 0.01):
            yb = (pv >= t).astype(int)
            tp = ((yv == 1) & (yb == 1)).sum()
            fp = ((yv == 0) & (yb == 1)).sum()
            fn = ((yv == 1) & (yb == 0)).sum()
            tn = ((yv == 0) & (yb == 0)).sum()
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            f2 = 5 * precision * recall / max(4 * precision + recall, 1e-8)
            if metrics == 'f1':
                v = f1
            elif metrics == 'f2':
                v = f2
            elif metrics in ('recall', 'max_recall'):
                v = recall
            elif metrics == 'recall_at_precision':
                if f2 > fallback[1]:
                    fallback = (t, f2, (precision, recall, f1))
                if precision < min_precision:
                    continue
                v = recall
            elif metrics == 'youden':
                tpr = recall
                fpr = fp / max(fp + tn, 1)
                v = tpr - fpr
            else:
                v = precision
            if v > best_v:
                best_v, best_t = v, t
                best_stats = (precision, recall, f1)
        if metrics == 'recall_at_precision' and best_v < 0:
            best_t, best_v, best_stats = fallback
            print(f"  [WARN] 无阈值满足 min_precision={min_precision:.2f}, 回退到 F2 最优")
        self._best_threshold = float(best_t)
        self._threshold_metric = metrics
        self._threshold_precision = float(best_stats[0])
        self._threshold_recall = float(best_stats[1])
        predicted_positive = pv >= self._best_threshold
        self._threshold_audit = {
            'fit_split': 'validation',
            'positive_fraction': float(np.mean(predicted_positive)),
            'prediction_min': float(np.min(pv)),
            'prediction_max': float(np.max(pv)),
            'degenerate': bool(predicted_positive.all() or not predicted_positive.any()),
        }
        if self._threshold_audit['degenerate']:
            print('  [WARN] 校准阈值在验证集产生单类预测；保留冻结阈值，禁止按测试结果调参')
        print(f"  阈值校准 (验证集): best_t={self._best_threshold:.3f} "
              f"({metrics}={best_v:.4f}, P={best_stats[0]:.3f}, "
              f"R={best_stats[1]:.3f}, F1={best_stats[2]:.3f})")
        return self._best_threshold

    def export_training_log(self, filepath):
        """将训练历史导出至文本文件。"""
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"{'='*60}\n")
            f.write(f"ACAWLR Tabular 训练日志\n")
            f.write(f"{'='*60}\n")
            f.write(f"优化器:       {self.optimizer_name}\n")
            f.write(f"调度器:       {self.scheduler_name or 'None'}\n")
            f.write(f"最佳epoch:    {self.best_epoch + 1}\n")
            f.write(f"最佳验证损失: {self.best_val_loss:.6f}\n")
            f.write(f"总训练轮数:   {len(self.train_losses)}\n")
            f.write(f"{'='*60}\n\n")
            f.write(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12}\n")
            f.write(f"{'-'*32}\n")
            for i, (tl, vl) in enumerate(zip(self.train_losses, self.val_losses)):
                f.write(f"{i+1:>6} {tl:>12.6f} {vl:>12.6f}\n")
        print(f"  训练日志已导出: {filepath}")


# ==============================================================================
# Trainer for Voxel ACAWLR
# ==============================================================================

class ACAWLR_VoxelTrainer:
    """
ACAWLR_Voxel / ASPNN 模型的训练器 (v0.8.0: 三层厚度守恒支持)。

参数
----------
model: ASPNN
要训练的模型
device: torch.device
训练所用的设备
optimizer: str
优化器名称: 'Adam', 'SGD', 'AdamW', 'RMSprop', 'Adagrad', 'Adadelta'
lr: float
初始学习率
weight_decay: float
用于正则化的权重衰减
scheduler: str 或 None
学习率调度器: 'Reduce', 'Cosine', 'CosineWarmRestarts',
  'MultiStep', 'Step', 'Lambda', 'Constant'
scheduler_params: dict
调度器的参数
model_save_dir: str
保存模型检查点的目录
log_dir: str
tensorboard 日志的目录
class_weights: list 或 None
类别权重 [neg_weight, pos_weight]
conservation_module: ThreeLayerConservation 或 None
    v0.8.0: 三层守恒模块 (Layer1: T(x,y), Layer2: p_l, Layer3: t_l)
conservation_loss_kwargs: dict 或 None
    传递给 ConservationLoss 的 λ 参数
enable_conservation: bool
    v0.8.0: 是否启用守恒损失 (默认 True)
    """

    def __init__(self, model, device=None,
                 optimizer='Adam', lr=1e-3, weight_decay=1e-4,
                 scheduler='Reduce', scheduler_params=None,
                 model_save_dir='./checkpoints',
                 log_dir='./logs',
                 class_weights=None,
                 conservation_module=None,
                 conservation_loss_kwargs=None,
                 enable_conservation=True,
                 artifact_metadata=None,
                 thickness_loss_weight=1.0,
                 thickness_fraction_beta=0.1,
                 classification_loss_weight=0.65,
                 thickness_dz=None,
                 thickness_spacing=None,
                 mineralized_thickness_constraints=None,
                 amp_enabled=True, amp_init_scale=1024., amp_max_scale=1024.):
        self.model = model
        self.artifact_metadata = dict(artifact_metadata or {})
        self.amp_init_scale = float(amp_init_scale)
        self.amp_max_scale = float(amp_max_scale)
        if (not np.isfinite(self.amp_init_scale) or not np.isfinite(self.amp_max_scale)
                or not 1. <= self.amp_init_scale <= self.amp_max_scale):
            raise ValueError('AMP scales must be finite and satisfy 1 <= init <= max')
        self.artifact_metadata['amp_policy'] = {
            'enabled': bool(amp_enabled), 'init_scale': self.amp_init_scale,
            'max_scale': self.amp_max_scale,
        }
        self.thickness_loss_weight = float(thickness_loss_weight)
        if not np.isfinite(self.thickness_loss_weight) or self.thickness_loss_weight < 0:
            raise ValueError('thickness_loss_weight must be finite and non-negative')
        self.thickness_fraction_beta = float(thickness_fraction_beta)
        if not np.isfinite(self.thickness_fraction_beta) or not 0 < self.thickness_fraction_beta <= 1:
            raise ValueError('thickness_fraction_beta must be in (0, 1]')
        self.classification_loss_weight = float(classification_loss_weight)
        if not np.isfinite(self.classification_loss_weight) or self.classification_loss_weight < 0:
            raise ValueError('classification_loss_weight must be finite and non-negative')
        self.mineralized_thickness_dz = (None if thickness_dz is None
                                         else float(thickness_dz))
        self.mineralized_thickness_spacing = (
            None if thickness_spacing is None else tuple(map(float, thickness_spacing)))
        if (self.mineralized_thickness_spacing is not None and
                (len(self.mineralized_thickness_spacing) != 3 or
                 not np.isfinite(self.mineralized_thickness_spacing).all() or
                 any(value <= 0 for value in self.mineralized_thickness_spacing))):
            raise ValueError('thickness_spacing must be three positive finite values')
        constraints = dict(mineralized_thickness_constraints or {})
        self.mineralized_thickness_constraints = {
            'enabled': bool(constraints.get('enabled', False)),
            'thin_example_weight': float(constraints.get('thin_example_weight', 1.0)),
            'presence_consistency_weight': float(
                constraints.get('presence_consistency_weight', 0.0)),
            'continuity_weight': float(constraints.get('continuity_weight', 0.0)),
            'xy_probability_weight': float(constraints.get('xy_probability_weight', 0.0)),
            'xy_positive_evidence_weight': float(constraints.get('xy_positive_evidence_weight', 0.0)),
            'vertical_gap_weight': float(constraints.get('vertical_gap_weight', 0.0)),
            'continuity_target_tolerance_fraction': float(
                constraints.get('continuity_target_tolerance_fraction', 0.0)),
            'thin_candidate_min_fraction': float(
                constraints.get('thin_candidate_min_fraction', 0.05)),
            'thin_candidate_max_fraction': float(
                constraints.get('thin_candidate_max_fraction', 0.999)),
            'presence_fraction_power': float(
                constraints.get('presence_fraction_power', 0.5)),
        }
        for key, value in self.mineralized_thickness_constraints.items():
            if key != 'enabled' and (not np.isfinite(value) or value < 0):
                raise ValueError(f'{key} must be finite and non-negative')
        if self.mineralized_thickness_constraints['thin_example_weight'] < 1.0:
            raise ValueError('thin_example_weight must be at least 1.0')
        if not (0 <= self.mineralized_thickness_constraints['thin_candidate_min_fraction'] <
                self.mineralized_thickness_constraints['thin_candidate_max_fraction'] <= 1):
            raise ValueError('thin candidate fraction bounds must satisfy 0 <= min < max <= 1')
        if self.mineralized_thickness_constraints['presence_fraction_power'] <= 0:
            raise ValueError('presence_fraction_power must be positive')
        if (self.mineralized_thickness_dz is not None and
                (not np.isfinite(self.mineralized_thickness_dz) or
                 self.mineralized_thickness_dz <= 0)):
            raise ValueError('thickness_dz must be a positive finite value')
        self.thickness_losses_log = {'classification': [], 'regression': [],
                                     'total': [], 'observed_voxels': []}
        self.last_train_loss_components = {}
        self.device = (torch.device(device) if device is not None else
                       torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model.to(self.device)

        if scheduler_params is None:
            scheduler_params = {}
        if conservation_loss_kwargs is None:
            conservation_loss_kwargs = {}

        if class_weights is not None:
            class_weights = torch.tensor(class_weights).to(self.device)

        # ── v0.8.0: 守恒模块 ──
        self.conservation_module = conservation_module
        self.enable_conservation = (enable_conservation and
                                     conservation_module is not None)

        if self.enable_conservation:
            from .conservation_layer import ConservationLoss
            self.criterion = ConservationLoss(
                cls_loss=nn.BCEWithLogitsLoss(pos_weight=class_weights),
                **conservation_loss_kwargs)
            self.criterion.to(self.device)
            # v0.9.2 D3: 重平衡比例头损失 — 降低 L_prop/L_kl 对比例头的对称性强拉扯
            # (它们把比例头拉向 p_target, 但无法阻止泥岩/粉砂岩单向上漂), 改由反膨胀
            # 单边约束 (见 _conservation_grad_step) 直接限制泥岩/粉砂岩超目标。
            self.use_conservation_loss = True

            # v0.9.2: 比例头偏置初始化 — 见 _maybe_init_proportion_bias()。
            # 必须惰性执行: 训练器构造时 conservation_module 通常为 None (外部构建后挂回,
            # 见 voxel_prediction.py:2662), 此时无法访问 p_target 缓冲; 且重建路径
            # (voxel_prediction.py:2728) 复用已训练模型, 构造时立即置零会抹掉已学权重。
            # 故仅在首次守恒梯度步 (_cons_grad_impl) 中触发, 届时缓冲已就绪, 且可通过
            # _prop_bias_inited 标记 (跨重建保留) 避免重复置零。
        else:
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
            self.use_conservation_loss = False

        # ── 优化器 (v0.9.2: proportion_head 独立 LR) ──
        # 分离 proportion_head 参数, 给予独立学习率
        _prop_params = []
        _backbone_params = []
        for _n, _p in self.model.named_parameters():
            if not _p.requires_grad:
                continue
            if 'proportion_head' in _n:
                _prop_params.append(_p)
            else:
                _backbone_params.append(_p)
        _param_groups = []
        if _backbone_params:
            _param_groups.append({"params": _backbone_params, "lr": lr})
        if _prop_params:
            _param_groups.append({"params": _prop_params, "lr": lr})
        _opt_kwargs = {"lr": lr, "weight_decay": weight_decay}
        if optimizer == "Adam":
            self.optimizer = optim.Adam(_param_groups, **_opt_kwargs)
        elif optimizer == "SGD":
            self.optimizer = optim.SGD(_param_groups, weight_decay=weight_decay, momentum=0.9)
        elif optimizer == "AdamW":
            self.optimizer = optim.AdamW(_param_groups, **_opt_kwargs)
        elif optimizer == "RMSprop":
            self.optimizer = optim.RMSprop(_param_groups, **_opt_kwargs)
        elif optimizer == "Adagrad":
            self.optimizer = optim.Adagrad(_param_groups, **_opt_kwargs)
        elif optimizer == "Adadelta":
            self.optimizer = optim.Adadelta(_param_groups, **_opt_kwargs)
        else:
            raise ValueError(f"不支持的优化器: {optimizer}。"
                             f"可选: Adam, SGD, AdamW, RMSprop, Adagrad, Adadelta")

        # ── 学习率调度器 (全部接入) ──
        self.scheduler = None
        self.scheduler_name = scheduler
        self.scheduler_params = dict(scheduler_params)
        self.scheduler_monitor = str(
            scheduler_params.get('reduce_monitor', 'val_loss')).lower()
        if self.scheduler_monitor not in {
                'val_loss', 'val_ap', 'val_auc', 'val_mcc', 'val_cls'}:
            raise ValueError(f'unsupported reduce_monitor: {self.scheduler_monitor}')
        self.scheduler_effective_monitor = 'none'
        if scheduler == 'Reduce':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min',
                factor=float(scheduler_params.get('reduce_factor', 0.5)),
                patience=int(scheduler_params.get('reduce_patience', 5)),
                min_lr=float(scheduler_params.get('reduce_min_lr', 1e-6)))
        elif scheduler == 'MultiStep':
            milestones = scheduler_params.get('scheduler_milestones', [15, 30])
            gamma = scheduler_params.get('scheduler_gamma', 0.5)
            self.scheduler = optim.lr_scheduler.MultiStepLR(
                self.optimizer, milestones=milestones, gamma=gamma)
        elif scheduler == 'Cosine':
            T_max = scheduler_params.get('scheduler_T_max', 80)
            eta_min = scheduler_params.get('scheduler_eta_min', 1e-6)
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=T_max, eta_min=eta_min)
        elif scheduler == 'CosineWarmRestarts':
            T_0 = scheduler_params.get('scheduler_T_0', 40)
            T_mult = scheduler_params.get('scheduler_T_mult', 3)
            eta_min = scheduler_params.get('scheduler_eta_min', 1e-6)
            self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min)
        elif scheduler == 'Step':
            step_size = scheduler_params.get('step_size', 12)
            gamma = scheduler_params.get('scheduler_gamma', 0.5)
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=step_size, gamma=gamma)
        elif scheduler == 'Lambda':
            maxlr = scheduler_params.get('maxlr', 0.1)
            minlr = scheduler_params.get('minlr', 0.01)
            upepoch = scheduler_params.get('upepoch', 10000)
            uprate = (maxlr - minlr) / upepoch
            decayepoch = scheduler_params.get('decayepoch', 20000)
            decayrate = scheduler_params.get('decayrate', 0.95)
            stop_change_epoch = scheduler_params.get('stop_change_epoch', 30000)
            stop_lr = scheduler_params.get('stop_lr', 0.001)
            lambda_lr = lambda epoch: epoch * uprate + minlr if epoch < upepoch else (
                maxlr if epoch < decayepoch else maxlr * (
                        decayrate ** ((epoch - decayepoch) // 200))) if epoch < stop_change_epoch else stop_lr
            self.scheduler = optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda=lambda_lr)
        elif scheduler == 'Constant':
            self.scheduler = optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda=lambda epoch: 1)
        elif scheduler is not None:
            raise ValueError(f"不支持的调度器: {scheduler}。"
                             f"可选: Reduce, MultiStep, Cosine, CosineWarmRestarts, Step, Lambda, Constant")
        else:
            self.scheduler = None

        self.model_save_dir = model_save_dir
        os.makedirs(model_save_dir, exist_ok=True)
        writer_cls = _get_summary_writer()
        self.writer = writer_cls(log_dir) if writer_cls else None
        self.best_val_loss = float('inf')
        self.best_val_average_precision = float('-inf')
        self.best_val_mcc = float('-inf')
        self._checkpoint_selection_uses_ap = False
        self.best_checkpoint_written = False
        self.no_improve_epochs = 0
        self.scaler = (torch.cuda.amp.GradScaler(init_scale=self.amp_init_scale)
                       if self.device.type == 'cuda' and amp_enabled else None)
        self.spatial_coords = None  # 由调用方在训练前设置 (体素网格中心坐标)

        # ── v0.8.0: 守恒管道属性 ──
        self.conservation_grid_x = None  # (W,) 网格 X 坐标 (米)
        self.conservation_grid_y = None  # (H,) 网格 Y 坐标 (米)
        self._cons_T_grid = None   # 最终总厚度场 (H,W) numpy
        self._cons_t_grids = {}    # 最终岩性厚度 {key: (1,H,W) numpy}
        self._cons_p_grids = {}    # 最终岩性比例 {key: (1,H,W) numpy}
        self._cons_redox_grid = None  # 最终氧化还原预测 (H,W) numpy
        self.redox_channel_idx = None
        self.thickness_channel_idx = None  # voxel_meta 中的 thickness 块起始索引

        # v0.8.0: 自适应守恒状态
        self.validation_support = None

    @staticmethod
    def _masked_weighted_mean(per_voxel, mask, weights=None):
        """Return a mask-normalized mean with optional non-negative voxel weights."""
        selected = per_voxel.masked_select(mask)
        if weights is None:
            return selected.mean()
        if weights.ndim == per_voxel.ndim - 1:
            weights = weights.unsqueeze(1)
        if weights.shape != per_voxel.shape:
            raise ValueError(
                f'voxel weight shape {tuple(weights.shape)} != loss shape '
                f'{tuple(per_voxel.shape)}')
        selected_weights = weights.to(
            device=per_voxel.device, dtype=per_voxel.dtype).masked_select(mask)
        if (selected_weights < 0).any() or not torch.isfinite(selected_weights).all():
            raise ValueError('voxel weights must be finite and non-negative')
        return (selected * selected_weights).sum() / selected_weights.sum().clamp(min=1e-8)

    @staticmethod
    def _masked_classification_loss(cls_criterion, logits, target, valid_mask=None,
                                    update_running_stats=False, voxel_weights=None):
        """Compute valid-voxel classification loss with optional thin-layer weights."""
        target = target.unsqueeze(1) if target.ndim == logits.ndim - 1 else target
        if valid_mask is None:
            valid_mask = torch.ones_like(target, dtype=torch.bool)
        else:
            valid_mask = (valid_mask.unsqueeze(1)
                          if valid_mask.ndim == logits.ndim - 1 else valid_mask)
            valid_mask = valid_mask.to(device=logits.device, dtype=torch.bool)
        valid_count = int(valid_mask.sum().item())
        if isinstance(cls_criterion, PairwiseRankingBCEWithLogitsLoss):
            cls_criterion.last_ranking_loss = 0.
            cls_criterion.last_ranking_pairs = 0
        if valid_count == 0:
            return None, 0
        target = target.to(dtype=logits.dtype)
        if isinstance(cls_criterion, nn.BCEWithLogitsLoss):
            per_voxel = F.binary_cross_entropy_with_logits(
                logits, target,
                weight=cls_criterion.weight,
                pos_weight=cls_criterion.pos_weight,
                reduction='none')
        elif isinstance(cls_criterion, AdaptiveFocalLoss):
            # Keep the focal EMA unweighted: it tracks class difficulty rather
            # than the optional thin-layer sampling policy.
            bce = F.binary_cross_entropy_with_logits(
                logits, target, reduction='none')
            if update_running_stats:
                cls_criterion.record_batch_statistics(bce, target, valid_mask)
            pt = torch.exp(-bce)
            alpha = cls_criterion.alpha.to(device=logits.device, dtype=logits.dtype)
            alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
            per_voxel = alpha_t * (1.0 - pt).pow(cls_criterion.gamma) * bce
        else:
            raise TypeError(
                f'不支持的体素分类损失类型: {type(cls_criterion).__name__}')
        loss = ACAWLR_VoxelTrainer._masked_weighted_mean(
            per_voxel, valid_mask, voxel_weights)
        if isinstance(cls_criterion, PairwiseRankingBCEWithLogitsLoss):
            cls_criterion.last_ranking_loss = 0.
            cls_criterion.last_ranking_pairs = 0
            if update_running_stats:
                loss = loss + cls_criterion.ranking_weight * cls_criterion.ranking_loss(
                    logits.masked_select(valid_mask), target.masked_select(valid_mask))
        return loss, valid_count

    @staticmethod
    def _masked_thickness_loss(predicted_fraction, target_fraction, observation_mask,
                               voxel_weights=None, beta=0.1):
        """Compute Huber loss only on observed, unambiguous interval voxels."""
        if predicted_fraction is None or target_fraction is None or observation_mask is None:
            return None, 0
        if not np.isfinite(beta) or not 0 < beta <= 1:
            raise ValueError('occupancy beta must be in (0, 1]')
        if target_fraction.ndim == predicted_fraction.ndim - 1:
            target_fraction = target_fraction.unsqueeze(1)
        if observation_mask.ndim == predicted_fraction.ndim - 1:
            observation_mask = observation_mask.unsqueeze(1)
        observation_mask = observation_mask.to(
            device=predicted_fraction.device, dtype=torch.bool)
        if (target_fraction.shape != predicted_fraction.shape or
                observation_mask.shape != predicted_fraction.shape):
            raise ValueError(
                f'occupancy shapes mismatch: pred={tuple(predicted_fraction.shape)} '
                f'target={tuple(target_fraction.shape)} mask={tuple(observation_mask.shape)}')
        count = int(observation_mask.sum().item())
        if count == 0:
            return None, 0
        target_fraction = target_fraction.to(
            device=predicted_fraction.device, dtype=predicted_fraction.dtype)
        if (not torch.isfinite(target_fraction[observation_mask]).all() or
                (target_fraction[observation_mask] < 0).any() or
                (target_fraction[observation_mask] > 1).any()):
            raise ValueError('observed occupancy targets must be finite and in [0, 1]')
        per_voxel = F.smooth_l1_loss(
            predicted_fraction, target_fraction, reduction='none', beta=beta)
        return ACAWLR_VoxelTrainer._masked_weighted_mean(
            per_voxel, observation_mask, voxel_weights), count

    def _thin_layer_weights(self, fraction_target, observation_mask):
        """Upweight observed positive sub-voxel mineralization only when enabled."""
        if fraction_target is None or observation_mask is None:
            return None, 0
        policy = self.mineralized_thickness_constraints
        if not policy['enabled'] or policy['thin_example_weight'] == 1.0:
            return None, 0
        fraction = fraction_target
        observed = observation_mask
        if fraction.ndim == observed.ndim + 1:
            observed = observed.unsqueeze(1)
        if observed.ndim == fraction.ndim - 1:
            fraction = fraction.unsqueeze(1)
        observed = observed.to(device=fraction.device, dtype=torch.bool)
        thin = (observed &
                (fraction >= policy['thin_candidate_min_fraction']) &
                (fraction <= policy['thin_candidate_max_fraction']))
        weights = torch.ones_like(fraction)
        weights[thin] = policy['thin_example_weight']
        return weights, int(thin.sum().item())

    def _mineralized_thickness_constraint_loss(self, logits, predicted_fraction,
                                               target_fraction, observation_mask,
                                               valid_mask=None):
        """Return safe output coupling and observed-edge continuity penalties.

        Continuity is evaluated only on adjacent observed cells whose physical
        target occupancies agree within policy tolerance.  Known contacts and
        unobserved gaps are deliberately excluded, so this cannot bridge or
        smooth true thin-layer boundaries.
        """
        zero = logits.new_zeros(())
        policy = self.mineralized_thickness_constraints
        if (not policy['enabled'] or predicted_fraction is None or
                target_fraction is None or observation_mask is None):
            return zero, zero, zero, 0
        fraction_target = target_fraction
        observed = observation_mask
        if fraction_target.ndim == predicted_fraction.ndim - 1:
            fraction_target = fraction_target.unsqueeze(1)
        if observed.ndim == predicted_fraction.ndim - 1:
            observed = observed.unsqueeze(1)
        if valid_mask is not None:
            if valid_mask.ndim == predicted_fraction.ndim - 1:
                valid_mask = valid_mask.unsqueeze(1)
            observed = observed & valid_mask.to(
                device=predicted_fraction.device, dtype=torch.bool)
        observed = observed.to(device=predicted_fraction.device, dtype=torch.bool)
        fraction_target = fraction_target.to(
            device=predicted_fraction.device, dtype=predicted_fraction.dtype)
        if (fraction_target.shape != predicted_fraction.shape or
                observed.shape != predicted_fraction.shape):
            raise ValueError('fraction target/mask must match predicted thickness shape')
        if not observed.any():
            return zero, zero, zero, 0
        probability = torch.sigmoid(logits)
        presence_fraction = predicted_fraction.float().clamp(0.0, 1.0)
        presence_power = policy['presence_fraction_power']
        presence_epsilon = 1e-6
        presence_offset = presence_epsilon ** presence_power
        presence_scale = (1.0 + presence_epsilon) ** presence_power - presence_offset
        predicted_presence = (
            (presence_fraction + presence_epsilon).pow(presence_power) - presence_offset
        ) / presence_scale
        presence_floor = torch.where(
            fraction_target > 0,
            0.5 + 0.5 * predicted_presence,
            predicted_presence)
        presence = F.relu(presence_floor - probability).pow(2)
        presence_raw = self._masked_weighted_mean(presence, observed)
        continuity_raw = zero
        tolerance = policy['continuity_target_tolerance_fraction']
        edge_count = 0
        spacing = self.mineralized_thickness_spacing or (
            1.0, 1.0, self.mineralized_thickness_dz or 1.0)
        axis_spacings = (spacing[2], spacing[1], spacing[0])
        n_axes = 0
        for dim, physical_spacing in zip((2, 3, 4), axis_spacings):
            left = [slice(None)] * predicted_fraction.ndim
            right = [slice(None)] * predicted_fraction.ndim
            left[dim] = slice(None, -1)
            right[dim] = slice(1, None)
            left, right = tuple(left), tuple(right)
            edge_mask = (observed[left] & observed[right] &
                         ((fraction_target[left] - fraction_target[right]).abs() <= tolerance))
            count = int(edge_mask.sum().item())
            if count:
                edge_count += count
                n_axes += 1
                edge_delta = ((predicted_fraction[left] - predicted_fraction[right]).abs() /
                              max(float(physical_spacing), 1e-8))
                continuity_raw = continuity_raw + edge_delta.masked_select(edge_mask).mean()
        if edge_count:
            continuity_raw = continuity_raw / max(n_axes, 1)
        weighted = (policy['presence_consistency_weight'] * presence_raw +
                    policy['continuity_weight'] * continuity_raw)
        return weighted, presence_raw, continuity_raw, edge_count

    def _stratiform_probability_loss(self, logits, constraint_patch):
        zero = logits.sum() * 0.0
        if constraint_patch is None:
            return zero, zero, zero, 0, zero
        policy = self.mineralized_thickness_constraints
        if not policy['enabled']:
            return zero, zero, zero, 0, zero
        probability = torch.sigmoid(logits)
        layer = constraint_patch['layer_mask'].to(device=logits.device, dtype=torch.bool)
        gap = constraint_patch['protected_gap'].to(device=logits.device, dtype=torch.bool)
        if layer.ndim == logits.ndim - 1:
            layer, gap = layer.unsqueeze(1), gap.unsqueeze(1)
        if layer.shape != logits.shape or gap.shape != logits.shape:
            raise ValueError('stratiform probability masks must match logits')

        # XY 平面相邻位置平滑（原有逻辑）
        xy_loss, edge_count = zero, 0
        for dimension in (3, 4):
            left = [slice(None)] * logits.ndim
            right = [slice(None)] * logits.ndim
            left[dimension], right[dimension] = slice(None, -1), slice(1, None)
            left, right = tuple(left), tuple(right)
            mask = layer[left] & layer[right]
            count = int(mask.sum().item())
            if count:
                xy_loss = xy_loss + (probability[left] - probability[right]).square().masked_select(mask).sum()
                edge_count += count
        if edge_count:
            xy_loss = xy_loss / edge_count

        # Z 轴纵向变异惩罚（新增）：同一 XY 列内不同深度之间的概率变化
        z_variance_loss, z_column_count = zero, 0
        z_variance_weight = policy.get('z_column_variance_weight', 0.0)
        if z_variance_weight > 0:
            # 遍历每个 XY 列，惩罚该列内不同深度的概率方差
            for batch_idx in range(probability.shape[0]):
                for channel_idx in range(probability.shape[1]):
                    layer_2d = layer[batch_idx, channel_idx]  # (Z, Y, X)
                    prob_2d = probability[batch_idx, channel_idx]  # (Z, Y, X)
                    for y_idx in range(layer_2d.shape[1]):
                        for x_idx in range(layer_2d.shape[2]):
                            column_mask = layer_2d[:, y_idx, x_idx]
                            if column_mask.sum() > 1:  # 至少 2 个深度点才能计算方差
                                column_probs = prob_2d[:, y_idx, x_idx].masked_select(column_mask)
                                z_variance_loss = z_variance_loss + column_probs.var()
                                z_column_count += 1
            if z_column_count:
                z_variance_loss = z_variance_loss / z_column_count

        positive_evidence = (torch.nn.functional.softplus(-logits).masked_select(layer).mean()
                             if layer.any() else zero)
        gap_loss = probability.square().masked_select(gap).mean() if gap.any() else zero
        weighted = (policy['xy_probability_weight'] * xy_loss +
                    z_variance_weight * z_variance_loss +
                    policy['xy_positive_evidence_weight'] * positive_evidence +
                    policy['vertical_gap_weight'] * gap_loss)
        return weighted, xy_loss, gap_loss, edge_count, positive_evidence

    def _classification_log_fields(self):
        classifier = self.criterion.cls_loss if self.use_conservation_loss else self.criterion
        if isinstance(classifier, PairwiseRankingBCEWithLogitsLoss):
            weight = classifier.pos_weight
            value = float(weight.detach().flatten()[0].cpu()) if weight is not None else 1.0
            return (f'loss=BCE+rank pos_weight={value:.3f} '
                    f'rank_w={classifier.ranking_weight:.3f}')
        if isinstance(classifier, nn.BCEWithLogitsLoss):
            weight = classifier.pos_weight
            value = float(weight.detach().flatten()[0].cpu()) if weight is not None else 1.0
            return f'loss=BCE pos_weight={value:.3f}'
        if isinstance(classifier, AdaptiveFocalLoss):
            return f'loss=adaptive_focal focal_alpha={classifier.get_alpha():.3f}'
        return f'loss={type(classifier).__name__}'

    def _limit_amp_scale(self):
        if self.scaler is not None and self.scaler.get_scale() > self.amp_max_scale:
            state = self.scaler.state_dict()
            state['scale'] = self.amp_max_scale
            self.scaler.load_state_dict(state)

    def train_epoch(self, train_loader):
        """Train one epoch with optional masked mineralized-thickness regression.

        Legacy four-item batches retain classification-only behavior. Extended
        batches append fractional target, metre target, and observation mask.
        """

        self.model.train()
        total_loss = 0.0
        total_valid = 0
        cls_total = 0.0
        ranking_total = 0.0
        ranking_pairs_total = 0
        reg_total = 0.0
        reg_count_total = 0
        coupling_total = 0.0
        presence_total = 0.0
        continuity_total = 0.0
        continuity_edge_total = 0
        thin_count_total = 0
        xy_edge_total = 0
        xy_total = 0.0
        gap_total = 0.0
        positive_evidence_total = 0.0
        sedimentary_total = 0.0
        layer_prior_total = 0.0
        use_amp = self.scaler is not None
        if use_amp and self.scaler.get_scale() < 1.0:
            print('  [WARN] voxel training AMP scale below 1; switching to FP32 '
                  'before backward to prevent scaler underflow and invalid updates')
            self.scaler = None
            use_amp = False
        self._limit_amp_scale()
        numerical_audit = {
            'optimizer_updates': 0, 'amp_nonfinite_gradient_batches': 0,
            'fp32_training': not use_amp,
        }
        consecutive_overflows = 0
        cls_criterion = (self.criterion.cls_loss
                         if self.use_conservation_loss
                         else self.criterion)

        for batch in train_loader:
            to_device = (lambda value: value.to(self.device, non_blocking=True)
                         if self.device.type == 'cuda' else value.to(self.device))
            geo_grid = to_device(batch[0])
            target = to_device(batch[1])
            # VoxelPatchDataset: (geo, target, spatial_coords, patch_valid_mask)
            if len(batch) >= 3:
                sc = to_device(batch[2])
            else:
                B = geo_grid.size(0)
                sc = (self.spatial_coords.to(self.device)
                      if self.spatial_coords is not None
                      else geo_grid.new_zeros(B, 3))
            patch_valid = to_device(batch[3]) if len(batch) >= 4 else None
            has_thickness = len(batch) >= 7
            classification_observed = (
                to_device(batch[7]) if has_thickness and len(batch) >= 8
                else (to_device(batch[4]) if not has_thickness and len(batch) >= 5
                      else None))
            if classification_observed is not None:
                effective_classification_mask = (
                    patch_valid.bool() & classification_observed.bool()
                    if patch_valid is not None else classification_observed.bool())
            else:
                effective_classification_mask = patch_valid
            thickness_fraction_target = batch[4].to(self.device) if has_thickness else None
            thickness_observed = batch[6].to(self.device) if has_thickness else None
            if has_thickness and patch_valid is not None:
                thickness_observed = thickness_observed & patch_valid.bool()
            thin_weights, thin_count_batch = self._thin_layer_weights(
                thickness_fraction_target, thickness_observed)

            self.optimizer.zero_grad()
            saved_buffers = {name: value.detach().clone()
                             for name, value in self.model.named_buffers()}
            with torch.cuda.amp.autocast() if use_amp else nullcontext():
                if has_thickness:
                    outputs = self.model(
                        geo_grid, spatial_coords=sc, return_logits=True,
                        return_mineralized_thickness=True,
                        thickness_dz=(self.mineralized_thickness_dz or 1.0))
                    logits, (predicted_fraction, _) = outputs
                else:
                    logits = self.model(
                        geo_grid, spatial_coords=sc, return_logits=True)
                    predicted_fraction = None
                cls_loss, valid_count = self._masked_classification_loss(
                    cls_criterion, logits, target, effective_classification_mask,
                    update_running_stats=True,
                    voxel_weights=(thin_weights if has_thickness else None))
                if cls_loss is None:
                    constraint_patch = batch[8] if len(batch) >= 9 else None
                    geometry_supported = (constraint_patch is not None and
                        'sedimentary' in constraint_patch and
                        constraint_patch['sedimentary']['interface_confidence'].any())
                    if not geometry_supported and (constraint_patch is None or not any(
                            constraint_patch[name].any() for name in ('layer_mask', 'protected_gap'))):
                        continue
                    cls_loss = logits.sum() * 0.0
                    valid_count = 1
                reg_loss, reg_count = self._masked_thickness_loss(
                    predicted_fraction, thickness_fraction_target,
                    thickness_observed,
                    voxel_weights=(thin_weights if has_thickness else None),
                    beta=self.thickness_fraction_beta)
                if reg_loss is None:
                    reg_loss = cls_loss.new_zeros(())
                    reg_count = 0
                coupling_loss, presence_raw, continuity_raw, edge_count = \
                    self._mineralized_thickness_constraint_loss(
                        logits, predicted_fraction,
                        thickness_fraction_target, thickness_observed,
                        patch_valid)
                cls_weight = (self.classification_loss_weight if reg_count else 1.0)
                layer_loss, xy_raw, gap_raw, xy_edges, positive_raw = self._stratiform_probability_loss(
                    logits, batch[8] if len(batch) >= 9 else None)
                from .sedimentary_interface import geometry_loss
                sedimentary_patch = (batch[8].get('sedimentary') if len(batch) >= 9 else None)
                sedimentary_loss = geometry_loss(
                    logits, sedimentary_patch, getattr(self, 'sedimentary_config', {'enabled': False}))
                layer_prior = getattr(self, 'implicit_layer_prior', None)
                layer_prior_loss_value = logits.sum() * 0.
                if layer_prior is not None:
                    from .implicit_layer_prior import layer_prior_loss
                    observed_mask = (effective_classification_mask.bool()
                                     if effective_classification_mask is not None
                                     else torch.zeros_like(target, dtype=torch.bool))
                    layer_prior_loss_value = layer_prior['weight'] * layer_prior_loss(
                        logits, geo_grid[:, layer_prior['channel_index']].float(),
                        ~observed_mask, layer_prior['floor'],
                        inside_weight=layer_prior.get('inside_weight', 0.))
                loss = (cls_weight * cls_loss +
                        self.thickness_loss_weight * reg_loss + coupling_loss + layer_loss +
                        sedimentary_loss + layer_prior_loss_value)
                thin_count = int(thin_count_batch) if has_thickness else 0

            # 诊断: 检查 loss 是否在图里
            if not loss.requires_grad:
                _trainable = any(p.requires_grad for p in self.model.parameters())
                _cons_frozen = any('proportion_head' in n and not p.requires_grad
                                  for n, p in self.model.named_parameters())
                print(f"  [train_epoch断图] loss.grad_fn={loss.grad_fn} "
                      f"logits.grad_fn={logits.grad_fn} "
                      f"any_trainable={_trainable} prop_frozen={_cons_frozen}")
                raise RuntimeError("train_epoch loss detached from graph")

            if not torch.isfinite(loss):
                raise RuntimeError('voxel training loss contains NaN/Inf before backward')
            if use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
            else:
                loss.backward()
            parameters = [parameter for parameter in self.model.parameters()
                          if parameter.grad is not None]
            if not parameters:
                raise RuntimeError('voxel training loss produced no model gradients')
            gradients_finite = bool(torch.stack([
                torch.isfinite(parameter.grad).all() for parameter in parameters]).all())
            if not gradients_finite:
                bad_names = [name for name, parameter in self.model.named_parameters()
                             if parameter.grad is not None and
                             not torch.isfinite(parameter.grad).all()]
                with torch.no_grad():
                    for name, value in self.model.named_buffers():
                        value.copy_(saved_buffers[name])
                self.optimizer.zero_grad(set_to_none=True)
                if not use_amp:
                    raise RuntimeError(f'voxel training FP32 gradients contain NaN/Inf: {bad_names[:5]}')
                overflow_scale = float(self.scaler.get_scale())
                self.scaler.update()
                numerical_audit['amp_nonfinite_gradient_batches'] += 1
                consecutive_overflows += 1
                if numerical_audit['amp_nonfinite_gradient_batches'] == 1:
                    print(f'  [WARN] voxel AMP gradient overflow; optimizer update rejected, '
                          f'BatchNorm buffers restored; parameters={bad_names[:3]}; '
                          f'scale={overflow_scale:g}->{self.scaler.get_scale():g} '
                          f'observed={valid_count}')
                if self.scaler.get_scale() < 1.0 or consecutive_overflows >= 3:
                    self.scaler = None
                    use_amp = False
                    numerical_audit['fp32_training'] = True
                    print('  [WARN] voxel AMP repeatedly overflowed or scale reached unsafe range; '
                          'remaining training uses FP32')
                continue
            consecutive_overflows = 0
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            if use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self._limit_amp_scale()
            else:
                self.optimizer.step()
            numerical_audit['optimizer_updates'] += 1

            total_loss += loss.item() * valid_count
            cls_total += cls_loss.item() * valid_count
            ranking_total += float(getattr(cls_criterion, 'last_ranking_loss', 0.)) * valid_count
            ranking_pairs_total += int(getattr(cls_criterion, 'last_ranking_pairs', 0))
            if reg_count:
                reg_total += reg_loss.item() * reg_count
                reg_count_total += reg_count
            coupling_total += coupling_loss.item() * valid_count
            presence_total += presence_raw.item() * valid_count
            continuity_total += continuity_raw.item() * valid_count
            continuity_edge_total += edge_count
            thin_count_total += thin_count
            xy_total += xy_raw.item() * valid_count
            gap_total += gap_raw.item() * valid_count
            positive_evidence_total += positive_raw.item() * valid_count
            sedimentary_total += sedimentary_loss.item() * valid_count
            layer_prior_total += layer_prior_loss_value.item() * valid_count
            xy_edge_total += xy_edges
            total_valid += valid_count

        self.last_training_numerics = numerical_audit
        self.artifact_metadata['training_numerics'] = dict(numerical_audit)
        if numerical_audit['amp_nonfinite_gradient_batches']:
            print(f"  [WARN] voxel training numerical summary: "
                  f"rejected_updates={numerical_audit['amp_nonfinite_gradient_batches']} "
                  f"finite_updates={numerical_audit['optimizer_updates']} "
                  f"precision={'FP32' if numerical_audit['fp32_training'] else 'AMP'} "
                  f"scale={self.scaler.get_scale() if self.scaler is not None else 'off'}")
        if not numerical_audit['optimizer_updates']:
            raise RuntimeError('voxel training epoch produced no finite optimizer updates')
        bad_state = [name for name, value in self.model.state_dict().items()
                     if not torch.isfinite(value).all()]
        if bad_state:
            raise RuntimeError(f'voxel training state contains NaN/Inf before validation: {bad_state[:5]}')
        avg_loss = total_loss / max(total_valid, 1)
        avg_cls = cls_total / max(total_valid, 1)
        avg_reg = reg_total / max(reg_count_total, 1)
        self.last_train_loss_components = {
            'classification': float(avg_cls),
            'pairwise_ranking': float(ranking_total / max(total_valid, 1)),
            'ranking_pairs': int(ranking_pairs_total),
            'thickness_regression': float(avg_reg),
            'thickness_loss_space': 'mineralized_occupancy_fraction',
            'thickness_weight': float(self.thickness_loss_weight),
            'classification_weight': float(self.classification_loss_weight),
            'coupling': float(coupling_total / max(total_valid, 1)),
            'presence_consistency': float(presence_total / max(total_valid, 1)),
            'continuity': float(continuity_total / max(total_valid, 1)),
            'continuity_edges': int(continuity_edge_total),
            'xy_probability_continuity': float(xy_total / max(total_valid, 1)),
            'xy_probability_edges': int(xy_edge_total),
            'xy_positive_evidence': float(positive_evidence_total / max(total_valid, 1)),
            'sedimentary_geometry': float(sedimentary_total / max(total_valid, 1)),
            'implicit_layer_prior': float(layer_prior_total / max(total_valid, 1)),
            'protected_vertical_gap': float(gap_total / max(total_valid, 1)),
            'thin_observed_voxels': int(thin_count_total),
            'total': float(avg_loss),
            'observed_thickness_voxels': int(reg_count_total),
        }
        for key, value in (('classification', avg_cls),
                           ('regression', avg_reg),
                           ('coupling', coupling_total / max(total_valid, 1)),
                           ('presence_consistency', presence_total / max(total_valid, 1)),
                           ('continuity', continuity_total / max(total_valid, 1)),
                           ('total', avg_loss)):
            self.thickness_losses_log.setdefault(key, []).append(float(value))
        self.thickness_losses_log.setdefault('observed_voxels', []).append(
            int(reg_count_total))
        return avg_loss

    def _fixed_lithology_prior_diagnostics(self):
        """Materialize fixed p_target grids without a proportion-head gradient."""
        return self._materialize_fixed_lithology_outputs(
            getattr(self, 'geo_full', None))
        if self.conservation_module is None:
            return {'skipped': True, 'reason': 'conservation_module_missing'}
        device = self.device
        keys = list(self.conservation_module.lithology_keys)
        fixed = []
        for key in keys:
            target = getattr(self.conservation_module, f'p_target_{key}', None)
            if target is None:
                return {'skipped': True, 'reason': f'missing_fixed_prior_{key}'}
            fixed.append(torch.as_tensor(target, dtype=torch.float32, device=device))
        stacked = torch.stack(fixed, dim=0).clamp(min=0.0)
        stacked = stacked / stacked.sum(dim=0, keepdim=True).clamp(min=1e-8)
        p_grids = {key: stacked[index].unsqueeze(0)
                   for index, key in enumerate(keys)}
        with torch.no_grad():
            T_grid = self.conservation_module.layer1(
                self.conservation_grid_x, self.conservation_grid_y)
            t_grids, _ = self.conservation_module.layer3(T_grid, p_grids)
            hole_xy = self.conservation_module.layer1.hole_pts
            hole_T = self.conservation_module.layer1.hole_T
            self.criterion.set_grid_coords(
                self.conservation_grid_x, self.conservation_grid_y)
            vm2d = (self.valid_mask.any(dim=0).float()
                    if getattr(self, 'valid_mask', None) is not None else None)
            anchor = self.criterion._compute_anchor_loss(
                T_grid, hole_xy, hole_T)
            total = self.criterion._compute_sum_loss(p_grids)
            fraction = self.criterion._compute_frac_loss(t_grids, T_grid, vm2d)
        self._cons_T_grid = T_grid.detach().cpu().numpy()
        self._cons_t_grids = {key: value.detach().cpu().numpy()
                              for key, value in t_grids.items()}
        self._cons_p_grids = {key: value.detach().cpu().numpy()
                              for key, value in p_grids.items()}
        losses = {
            'fixed_lithology_prior': True,
            'prior_source': getattr(
                self, 'fixed_lithology_prior_source', 'p_target_grids'),
            'anchor': float(anchor.item()),
            'sum': float(total.item()),
            'smooth': 0.0,
            'frac': float(fraction.item()),
            'prop': 0.0,
            'kl': 0.0,
            'ore_sand': 0.0,
            'redox': 0.0,
            'cons_grad': 0.0,
        }
        if not getattr(self, '_fixed_lithology_prior_printed', False):
            self._fixed_lithology_prior_printed = True
            print('  [岩性比例先验] frozen: p_target_grids 仅用于厚度/守恒诊断；'
                  'proportion、KL、smooth、ore_sand 梯度已禁用')
            print('  [守恒诊断] fixed_lithology_prior '
                  f"anchor={losses['anchor']:.3f} sum={losses['sum']:.3f} "
                  f"frac={losses['frac']:.3f}")
        return losses

    def _conservation_grad_step(self, geo_full, epoch):
        """Run the legacy trainable conservation step when prior is not frozen."""
        return {'skipped': True, 'reason': 'conservation_gradient_removed'}

        # v0.9.2: sum/frac 由构造保证=0, 关闭; smooth/prop/kl 启用
    def _maybe_init_proportion_bias(self):
        return
        """v0.9.2: 比例头偏置初始化 (惰性)。

        proportion_head 末层 (1x1 Conv3d): 置零权重 + 设 bias=log(global_target_mean),
        使初始 raw_scores = bias → softmax ≈ 目标比例 (而非均匀 1/3)。否则 raw_scores≈0,
        每 epoch 仅一次全网格更新, KL 初始即 ~1.5, 收敛极慢。

        必须惰性执行: 训练器构造时 conservation_module=None (外部构建后挂回,
        voxel_prediction.py:2662), 故 __init__ 中无法访问 p_target 缓冲。此处由
        _cons_grad_impl 首次调用时触发, 届时缓冲已就绪。
        """
        if getattr(self, '_prop_bias_inited', False):
            return
        if not getattr(self, 'enable_conservation', False):
            return
        if self.conservation_module is None:
            return

        # v0.9.2 D3: 重平衡比例头损失 — 必须在此处执行, 因为正常流程下 criterion
        # 是外部重建的 (voxel_prediction.py:2676, 默认 lambda_prop=5/lambda_kl=2),
        # __init__ 中的重平衡因 enable_conservation=False 被跳过, 从未生效。
        _crit = getattr(self, 'criterion', None)
        if _crit is not None and hasattr(_crit, 'lambda_prop'):
            _crit.lambda_prop = min(getattr(_crit, 'lambda_prop', 5.0), 3.0)
            _crit.lambda_kl = min(getattr(_crit, 'lambda_kl', 2.0), 1.5)

        _prop_head = getattr(self.model, 'proportion_head', None)
        if _prop_head is None or not hasattr(_prop_head, '__getitem__'):
            print(f"  [比例头] 偏置跳过: proportion_head 不存在或无 __getitem__")
            self._prop_bias_inited = True  # 无比例头 → 无需初始化, 标记完成避免反复检测
            return
        _final = _prop_head[-1]
        if not (hasattr(_final, 'bias') and _final.bias is not None
                and hasattr(_final, 'weight') and _final.weight is not None):
            print(f"  [比例头] 偏置跳过: 末层无 bias/weight 属性")
            self._prop_bias_inited = True
            return

        _lith_keys = self.conservation_module.lithology_keys
        _means = []
        _p_target_avail = True
        for _lk in _lith_keys:
            _pt = getattr(self.conservation_module, f'p_target_{_lk}', None)
            if _pt is None:
                _m = 1.0 / len(_lith_keys)
                _p_target_avail = False
            else:
                _arr = (_pt.detach().cpu().numpy()
                        if torch.is_tensor(_pt) else np.asarray(_pt, dtype=np.float64))
                _m = float(np.nanmean(_arr)) if _arr.size else 1.0 / len(_lith_keys)
            _means.append(max(_m, 1e-3))
        _means = np.asarray(_means, dtype=np.float64)
        _means = _means / _means.sum()
        _log_bias = np.log(_means).astype(np.float32)
        with torch.no_grad():
            # 置零末层卷积权重, 使初始 raw_scores = bias
            _final.weight.data.zero_()
            _final.bias.data = torch.from_numpy(_log_bias).to(_final.bias.device)

        # 标记完成 (放在最后, 确保前面的操作全部成功)
        self._prop_bias_inited = True
        _src = "p_target" if _p_target_avail else "均匀回退"
        print(f"  [比例头] 偏置初始化 ({_src}) → bias={np.round(_log_bias,2).tolist()} "
              f"softmax≈{np.round(_means,3).tolist()} "
              f"(keys={list(_lith_keys)}, 权重置零, 非均匀1/3起步)")

    def _cons_grad_impl(self, geo_full, epoch):
        return {'skipped': True, 'reason': 'conservation_gradient_removed'}
        # v0.9.2: 始终启用的模块; sum/frac 由构造保证为0故关闭
        _use_smooth, _use_prop_loss = True, True
        _use_ore_sand, _use_redox_loss = True, True
        device = self.device

        # v0.9.2: 惰性初始化比例头偏置 (首次守恒步触发, conservation_module 已就绪)
        self._maybe_init_proportion_bias()

        geo_tensor = torch.as_tensor(
            geo_full, dtype=torch.float32, device=device).unsqueeze(0)
        geo_tensor = torch.nan_to_num(geo_tensor, nan=0.0, posinf=0.0, neginf=0.0)
        B = geo_tensor.size(0)
        sc = (self.spatial_coords.to(device)
              if self.spatial_coords is not None
              else geo_tensor.new_zeros(B, 3))

        # 全网格共享主干只计算一次且不建立反向图。守恒步骤按设计只更新
        # proportion_head，避免为 attention/encoder/ASPP 保存数 GB 激活。
        with torch.no_grad():
            combined, _ = self.model.encode_combined(
                geo_tensor, spatial_coords=sc)
            logits = self.model.pred_head(combined)
            redox_pred = self.model.redox_head(combined)
        combined = combined.detach()
        prop_logits = self.model.proportion_head(combined)

        # 有限性预检复用本次比例头输出，不再额外执行一次完整模型前向。
        if not torch.isfinite(prop_logits).all():
            _n = int((~torch.isfinite(prop_logits)).sum())
            _pct = 100 * _n / max(prop_logits.numel(), 1)
            if self.cons_bad_count == 0:
                self._diagnose_full_grid_quality(geo_tensor)
            self.cons_bad_count += 1
            if self.cons_bad_count >= 2:
                self.cons_disabled_epochs = 3
                self.criterion.lambda_sum = max(
                    0.1, self.criterion.lambda_sum * 0.5)
                self.criterion.lambda_frac = max(
                    0.1, self.criterion.lambda_frac * 0.5)
            if self.cons_bad_count >= 3:
                self.criterion.lambda_smooth = max(
                    0.05, self.criterion.lambda_smooth * 0.5)
            print(f"  [跳过] 比例头预检 NaN/Inf={_n} ({_pct:.1f}%) "
                  f"(累计{self.cons_bad_count}次) — 跳过本 epoch 守恒梯度")
            return {'skipped': True, 'reason': 'bad_precheck'}

        # ── 第一步: 有限性诊断 ──
        _prop_finite = torch.isfinite(prop_logits).all().item()
        if not _prop_finite:
            _n_nan = int(torch.isnan(prop_logits).sum())
            _n_inf = int(torch.isinf(prop_logits).sum())
            _pct = 100 * (_n_nan + _n_inf) / max(prop_logits.numel(), 1)
            print(f"  [NaN诊断] prop_logits: NaN={_n_nan} Inf={_n_inf} ({_pct:.1f}%) "
                  f"min={torch.nanmin(prop_logits).item():.4f} "
                  f"max={torch.nanmax(prop_logits).item():.4f}")
            if _pct > 50:
                print(f"  [熔断] NaN/Inf 占比 > 50% — 跳过守恒步骤")
                return {'skipped': True, 'reason': 'nan_ratio_gt_50'}

        # ── 第二步: softmax 前稳定化 ──
        prop_logits = torch.nan_to_num(prop_logits, nan=0.0, posinf=20.0, neginf=-20.0)
        prop_logits = prop_logits.clamp(-20.0, 20.0)

        # Z-mean-pool → per-pixel (B, L, H, W)
        prop_pixel = prop_logits.mean(dim=2)

        # softmax 稳定化: 减去 max
        prop_pixel = prop_pixel - prop_pixel.amax(dim=1, keepdim=True)
        prop_probs = torch.softmax(prop_pixel, dim=1)  # (B, L, H, W)

        # ── 第三步: post-softmax NaN 检查 + 修复 ──
        if not torch.isfinite(prop_probs).all():
            n_lith = prop_probs.shape[1]
            prop_probs = torch.nan_to_num(
                prop_probs, nan=1.0 / n_lith, posinf=0.0, neginf=0.0)
            # 重新归一化
            prop_probs = prop_probs / prop_probs.sum(dim=1, keepdim=True).clamp(min=1e-8)

        # ── Layer 1-3 守恒 (椭球调制参与训练) ──
        # Layer 1: T(x,y) — no_grad (数据驱动, 不可训练)
        T_grid = self.conservation_module.layer1(
            self.conservation_grid_x, self.conservation_grid_y)

        # Layer 2: 椭球调制 + softmax (地质方向约束在此生效)
        p_grids, r_mod = self.conservation_module.layer2(prop_pixel)

        # Layer 2 输出保护: NaN/Inf → 均匀比例
        for k in p_grids:
            p_grids[k] = torch.nan_to_num(p_grids[k], nan=1.0/len(p_grids),
                                          posinf=0.0, neginf=0.0)
            if not torch.isfinite(p_grids[k]).all():
                n_lith = len(p_grids)
                p_grids[k] = torch.full_like(p_grids[k], 1.0/n_lith)

        # Layer 3: t_l = T × p_l
        t_grids, _ = self.conservation_module.layer3(T_grid, p_grids)

        hole_xy = self.conservation_module.layer1.hole_pts
        hole_T = self.conservation_module.layer1.hole_T
        self.criterion.set_grid_coords(
            self.conservation_grid_x, self.conservation_grid_y)

        vm2d = None
        if hasattr(self, 'valid_mask') and self.valid_mask is not None:
            vm2d = self.valid_mask.any(dim=0).float()
        target_vm = getattr(self.conservation_module, 'p_target_valid_mask', None)
        if target_vm is not None:
            target_vm = target_vm.to(device=device, dtype=torch.float32)
            vm2d = target_vm if vm2d is None else vm2d * target_vm

        # ── 分阶段守恒损失 ──
        # v0.8.1: smooth 作用于比例场 p (不是厚度 t), 消除 T 的放大效应
        L_smooth = (self.criterion.lambda_smooth *
                    self.criterion._compute_smooth_loss(p_grids, vm2d)
                    if _use_smooth else torch.tensor(0.0, device=device))
        # sum/frac 由构造保证=0, 暂时关闭以简化训练
        L_sum = torch.tensor(0.0, device=device)
        L_frac = torch.tensor(0.0, device=device)

        # 比例监督
        p_target = {k: getattr(self.conservation_module, f'p_target_{k}', None)
                    for k in self.conservation_module.lithology_keys}
        p_target = {k: v for k, v in p_target.items() if v is not None}
        L_prop = torch.tensor(0.0, device=device)
        if p_target and _use_prop_loss:
            L_prop = (self.criterion.lambda_prop *
                      self.criterion._compute_proportion_loss(
                          p_grids, p_target, vm2d))

        # 氧化还原监督
        L_redox = torch.tensor(0.0, device=device)
        redox_idx = getattr(self, 'redox_channel_idx', None)
        if redox_idx is not None and redox_idx < geo_tensor.shape[1] and _use_redox_loss:
            redox_target = geo_tensor[:, redox_idx:redox_idx+1, :, :, :]
            L_redox = 0.1 * F.l1_loss(redox_pred, redox_target)

        # 存储 redox 预测 (供后续渲染氧化还原厚度图)
        redox_2d = redox_pred.mean(dim=2).squeeze(0).squeeze(0)  # (H, W)
        self._cons_redox_grid = redox_2d.detach().cpu().numpy()

        # ── v0.8.1: 矿体-砂岩耦合约束 ──
        # 矿体赋存在砂岩中 → prospectivity 应与 p_sandstone 空间正相关
        # 用负相关系数作为 loss, 鼓励两个头在空间上对齐
        L_ore_sand = torch.tensor(0.0, device=device)
        if _use_ore_sand and 'sandstone' in p_grids and logits is not None:
            # 分类头仅提供冻结参照；守恒步骤只允许比例头响应此约束。
            prosp_2d = torch.sigmoid(logits.detach()).mean(dim=2).squeeze(0).squeeze(0)  # (H, W)
            p_sand_2d = p_grids['sandstone'].squeeze(0)  # (H, W)
            # Pearson correlation (负相关作为 loss)
            prosp_c = prosp_2d - prosp_2d.mean()
            sand_c = p_sand_2d - p_sand_2d.mean()
            cov = (prosp_c * sand_c).mean()
            std_prod = (prosp_c.std() * sand_c.std()).clamp(min=1e-6)
            corr = cov / std_prod
            L_ore_sand = 1.5 * (1.0 - corr)  # corr→1 时 loss→0; v0.9.2 D3: 0.5→1.5 提权

        # ── v0.8.1: 各向异性平滑 (沿物源方向更宽松, 垂直方向更紧) ──
        L_aniso_smooth = torch.tensor(0.0, device=device)
        _dir = getattr(self.model, '_direction_prior', None)
        if _dir is not None and _use_smooth:
            L_aniso_smooth = 0.2 * self._compute_aniso_smooth(t_grids, _dir, vm2d)

        # ── v0.9.0: KL散度比例监督 (抑制泥岩/粉砂岩偏高) ──
        L_kl = torch.tensor(0.0, device=device)
        if p_target:
            L_kl = (self.criterion.lambda_kl *
                    self.criterion._compute_kl_loss(p_grids, p_target, vm2d))

        # ── v0.9.2 D3: 泥岩/粉砂岩反膨胀单边约束 ──
        L_inflate = torch.tensor(0.0, device=device)
        if p_target and _use_prop_loss:
            _lam_inflate = 3.0
            for _lk in ('mudstone', 'siltstone'):
                if _lk in p_grids and _lk in p_target:
                    _p_pred = p_grids[_lk]
                    _p_tgt = torch.as_tensor(
                        p_target[_lk], dtype=torch.float32, device=_p_pred.device)
                    _over = torch.clamp(_p_pred - _p_tgt.unsqueeze(0), min=0.0)
                    if vm2d is not None:
                        _vm = vm2d.view(1, *vm2d.shape[-2:])
                        L_inflate = L_inflate + _lam_inflate * (
                            (_over * _vm.float()).sum() / _vm.sum().clamp(min=1))
                    else:
                        L_inflate = L_inflate + _lam_inflate * _over.mean()

        # 锚点由无参数 IDW + 硬覆盖构造，仅作为守恒诊断，不参与优化。
        L_anchor = self.criterion._compute_anchor_loss(
            T_grid, hole_xy, hole_T)

        # 每个epoch打印岩性比例诊断 (v0.9.2: 提高频率跟踪比例收敛)
        if p_target:
            _info = ', '.join(
                f'{k}:{float(p_grids[k].mean()):.3f}→{float(v.mean()):.3f}'
                for k, v in p_target.items() if k in p_grids)
            _kl_info = f' KL={float(L_kl.item()):.4f}' if p_target else ''
            print(f"  [比例] 预测→目标: {_info}{_kl_info}")

        # ── 可训练损失: 只加有梯度的项 ──
        cons_loss = L_smooth + L_sum  # 基础项 (始终有梯度)
        if _use_prop_loss and p_target:
            cons_loss = cons_loss + L_prop + L_kl  # L1 + KL 双重比例监督
            cons_loss = cons_loss + L_inflate  # v0.9.2 D3: 泥岩/粉砂岩反膨胀单边约束
        if _use_ore_sand:
            cons_loss = cons_loss + L_ore_sand
        # redox 与 Layer1 anchor 仅记录诊断；它们没有 proportion_head 的可训练路径。
        if _use_smooth and _dir is not None:
            cons_loss = cons_loss + L_aniso_smooth

        # ── 每个 epoch 打印梯度状态 ──
        _terms = {'smooth': L_smooth, 'prop': L_prop, 'kl': L_kl,
                  'ore_sand': L_ore_sand, 'redox': L_redox, 'anchor': L_anchor}
        _status = ' | '.join(f'{k}:g={v.requires_grad}' for k, v in _terms.items())
        _vals = ' | '.join(f'{k}={v.item():.4f}' for k, v in _terms.items()
                          if isinstance(v, torch.Tensor) and v.requires_grad)
        print(f'  [梯度] {_status}')
        print(f'  [loss值] {_vals} | cons={cons_loss.item():.4f}')

        # ── L_frac (构造保证=0, 仅日志) ──
        with torch.no_grad():
            L_frac = self.criterion._compute_frac_loss(
                t_grids, T_grid, vm2d)

        # ── v0.8.0: loss NaN 检查 ──
        if torch.isnan(cons_loss) or torch.isinf(cons_loss):
            _detail = ', '.join(f'{k}={v.item():.4f}'
                for k, v in [('smooth', L_smooth), ('sum', L_sum),
                             ('frac', L_frac), ('prop', L_prop), ('redox', L_redox),
                             ('kl', L_kl), ('anchor', L_anchor)]
                if isinstance(v, torch.Tensor) and torch.isfinite(v))
            self.cons_bad_count += 1
            if self.cons_bad_count >= 2:
                self.criterion.lambda_sum = max(0.1, self.criterion.lambda_sum * 0.5)
                self.criterion.lambda_frac = max(0.1, self.criterion.lambda_frac * 0.5)
            if self.cons_bad_count >= 3:
                self.criterion.lambda_smooth = max(0.05, self.criterion.lambda_smooth * 0.5)
            if self.cons_bad_count >= 4:
                self.cons_disabled_epochs = 3
            print(f"  [loss NaN] 跳过 backward (累计{self.cons_bad_count}次). 分量: {_detail}")
            return {'skipped': True, 'reason': 'loss_nan'}

        # ── 仅向 proportion_head 写回守恒梯度 ──
        proportion_params = [
            (name, param) for name, param in self.model.named_parameters()
            if 'proportion_head' in name and param.requires_grad
        ]
        if not proportion_params:
            return {'skipped': True, 'reason': 'missing_proportion_head'}
        grads = torch.autograd.grad(
            cons_loss, [param for _, param in proportion_params],
            allow_unused=True)
        for (_, param), grad in zip(proportion_params, grads):
            param.grad = None if grad is None else grad.detach()

        # 存储最终输出
        self._cons_T_grid = T_grid.detach().cpu().numpy()
        self._cons_t_grids = {k: v.detach().cpu().numpy()
                              for k, v in t_grids.items()}
        self._cons_p_grids = {k: v.detach().cpu().numpy()
                              for k, v in p_grids.items()}

        losses = {
            'cons_grad': float(cons_loss.item()),
            'anchor': float(L_anchor.item()),
            'sum': float(L_sum.item()),
            'smooth': float(L_smooth.item()),
            'frac': float(L_frac.item()),
            'prop': float(L_prop.item()),
            'redox': float(L_redox.item()),
            'kl': float(L_kl.item()),
        }
        for k, v in losses.items():
            self.conservation_losses_log.setdefault(k, []).append(v)

        return losses

    def _compute_aniso_smooth(self, t_grids, direction_prior, valid_mask_2d=None):
        return torch.tensor(0.0, device=self.device)
        """
        v0.8.1: 各向异性空间平滑 — 沿物源方向更宽松, 垂直方向更紧。
        让岩性体沿物源方向自然延伸, 不强制各向同性平滑。
        direction_prior: (B, 3) — 物源方向向量 (dx, dy, dz)
        """
        if direction_prior is None:
            return torch.tensor(0.0, device=self.device)
        # 方向向量取XY分量
        dx = float(direction_prior[0, 0].item())
        dy = float(direction_prior[0, 1].item())
        mag = max((dx**2 + dy**2)**0.5, 0.01)
        dx, dy = dx/mag, dy/mag  # 单位方向
        # 沿方向: 1D Laplacian [1, -2, 1]; 垂直方向: 标准 Laplacian 加权更重
        loss = torch.tensor(0.0, device=self.device)
        for key, t in t_grids.items():
            t_in = t.unsqueeze(1)  # (B, 1, H, W)
            # 沿物源方向梯度 (sobel 核缓存复用)
            if not hasattr(self, '_sobel_kx'):
                self._sobel_kx = torch.tensor([[[[-1,0,1]]]], dtype=torch.float32)
                self._sobel_ky = torch.tensor([[[[-1],[0],[1]]]], dtype=torch.float32)
            gx = F.conv2d(t_in, self._sobel_kx.to(t_in.device), padding=(0,1))
            gy = F.conv2d(t_in, self._sobel_ky.to(t_in.device), padding=(1,0))
            # 沿方向梯度 (投影): 沿方向变化小=好, 垂直方向变化大=惩罚小
            grad_along = (gx * dx + gy * dy).abs()
            grad_across = (gx * (-dy) + gy * dx).abs()
            # 垂直方向梯度加权更重 (物源方向连续性)
            loss = loss + (0.3 * grad_along + 0.7 * grad_across).mean()
        return loss / max(len(t_grids), 1)

    def _diagnose_full_grid_quality(self, geo_tensor):
        return
        """诊断全网格输入质量 — 排查 NaN 根因。"""
        g = geo_tensor.squeeze(0)
        C, D, H, W = g.shape
        # 每通道统计
        ch_zeros = []
        ch_extreme = []
        for c in range(C):
            ch = g[c]
            zero_frac = float((ch.abs() < 1e-6).float().mean())
            if zero_frac > 0.9:
                ch_zeros.append(f'ch{c}({zero_frac:.0%}zeros)')
            if ch.abs().max() > 100:
                ch_extreme.append(f'ch{c}(max={ch.abs().max():.0f})')
        info = [f'C={C} D={D} H={H} W={W}']
        if ch_zeros:
            info.append(f'近全零通道: {", ".join(ch_zeros[:5])}')
        if ch_extreme:
            info.append(f'极端大值通道: {", ".join(ch_extreme[:5])}')
        info.append(f'全局: min={g.min():.4f} max={g.max():.4f} '
                    f'mean={g.mean():.4f} std={g.std():.4f}')
        info.append(f'有效掩膜占比: {getattr(self, "_valid_frac", "?")}')
        sep = ' | '
        print(f'  [全网格诊断] {sep.join(info)}')

    @torch.no_grad()
    def _materialize_fixed_lithology_outputs(self, geo_full):
        """Build post-training lithology artifacts without optimization."""
        if self.conservation_module is None:
            return {'skipped': True, 'reason': 'conservation_module_missing'}

        keys = list(self.conservation_module.lithology_keys)
        fixed = []
        for key in keys:
            target = getattr(
                self.conservation_module, f'p_target_{key}', None)
            if target is None:
                return {
                    'skipped': True,
                    'reason': f'missing_fixed_prior_{key}',
                }
            fixed.append(torch.as_tensor(
                target, dtype=torch.float32, device=self.device))

        p_stack = torch.stack(fixed, dim=0).clamp(min=0.0)
        p_stack = p_stack / p_stack.sum(dim=0, keepdim=True).clamp(min=1e-8)
        p_grids = {
            key: p_stack[index].unsqueeze(0)
            for index, key in enumerate(keys)
        }
        T_grid = self.conservation_module.layer1(
            self.conservation_grid_x, self.conservation_grid_y)
        t_grids, _ = self.conservation_module.layer3(T_grid, p_grids)

        self._cons_T_grid = T_grid.detach().cpu().numpy()
        self._cons_t_grids = {
            key: value.detach().cpu().numpy()
            for key, value in t_grids.items()
        }
        self._cons_p_grids = {
            key: value.detach().cpu().numpy()
            for key, value in p_grids.items()
        }

        redox_head = getattr(self.model, 'redox_head', None)
        if redox_head is not None:
            geo_tensor = torch.as_tensor(
                geo_full, dtype=torch.float32,
                device=self.device).unsqueeze(0)
            batch_size = geo_tensor.size(0)
            spatial = (
                self.spatial_coords.to(self.device)
                if self.spatial_coords is not None
                else geo_tensor.new_zeros(batch_size, 3)
            )
            combined, _ = self.model.encode_combined(
                geo_tensor, spatial_coords=spatial)
            redox_pred = redox_head(combined)
            self._cons_redox_grid = (
                redox_pred.mean(dim=2).squeeze(0).squeeze(0)
                .detach().cpu().numpy())

        return {
            'materialized': True,
            'prior_source': getattr(
                self, 'fixed_lithology_prior_source', 'p_target_grids'),
            'lithology_keys': keys,
        }

    def compute_conservation_full_grid(self, geo_full, target_full=None):
        """
        v0.8.0: 在完整网格上计算守恒损失 (eval + no_grad, 不更新 BN)。

        必须在 eval 模式下运行: 全网格 84% 噪声体素会污染 BN running stats。
        """
        if not self.use_conservation_loss:
            return {}
        was_training = self.model.training
        self.model.eval()
        try:
            return self._materialize_fixed_lithology_outputs(geo_full)
        finally:
            if was_training:
                self.model.train()

        was_training = self.model.training
        self.model.eval()
        try:
            return self._compute_conservation_impl(geo_full)
        finally:
            if was_training:
                self.model.train()

    def _compute_conservation_impl(self, geo_full):
        return self._materialize_fixed_lithology_outputs(geo_full)
        device = self.device

        with torch.no_grad():
            geo_tensor = torch.as_tensor(
                geo_full, dtype=torch.float32, device=device).unsqueeze(0)
            B = geo_tensor.size(0)
            sc = (self.spatial_coords.to(device)
                  if self.spatial_coords is not None
                  else geo_tensor.new_zeros(B, 3))

            _, prop_logits, redox_pred = self.model(
                geo_tensor, spatial_coords=sc,
                return_logits=True, return_proportions=True,
                return_redox=True)

            # ── 稳定化: NaN/Inf → 有限值, clamp, softmax ──
            prop_logits = torch.nan_to_num(
                prop_logits, nan=0.0, posinf=20.0, neginf=-20.0)
            prop_logits = prop_logits.clamp(-20.0, 20.0)
            prop_pixel = prop_logits.mean(dim=2)
            prop_pixel = prop_pixel - prop_pixel.amax(dim=1, keepdim=True)
            prop_probs = torch.softmax(prop_pixel, dim=1)
            if not torch.isfinite(prop_probs).all():
                n_lith = prop_probs.shape[1]
                prop_probs = torch.nan_to_num(
                    prop_probs, nan=1.0/n_lith, posinf=0.0, neginf=0.0)
                prop_probs = prop_probs / prop_probs.sum(
                    dim=1, keepdim=True).clamp(min=1e-8)

            # 直接用干净比例重建厚度
            T_grid, _, _ = self.conservation_module(
                self.conservation_grid_x,
                self.conservation_grid_y,
                prop_pixel)
            t_grids, _ = self.conservation_module.layer3(T_grid,
                {k: prop_probs[:, i:i+1, :, :].squeeze(1)
                 for i, k in enumerate(self.conservation_module.lithology_keys)})
            p_grids = {k: prop_probs[:, i:i+1, :, :].squeeze(1)
                       for i, k in enumerate(self.conservation_module.lithology_keys)}

            hole_xy = self.conservation_module.layer1.hole_pts
            hole_T = self.conservation_module.layer1.hole_T

            # v0.8.0: 将真实网格坐标传给 criterion, 供 _compute_anchor_loss
            # 做 世界坐标→数组索引 映射。
            self.criterion.set_grid_coords(
                self.conservation_grid_x, self.conservation_grid_y)

            vm2d = None
            if hasattr(self, 'valid_mask') and self.valid_mask is not None:
                vm = self.valid_mask
                vm2d = vm.any(dim=0).float()

            # 只计算守恒相关损失，不计算 cls
            anchor_v = self.criterion._compute_anchor_loss(
                T_grid, hole_xy, hole_T).item()
            sum_v = self.criterion._compute_sum_loss(p_grids).item()
            smooth_v = self.criterion._compute_smooth_loss(
                t_grids, vm2d).item()
            frac_v = self.criterion._compute_frac_loss(
                t_grids, T_grid, vm2d).item()

        cons_losses = {
            'anchor': anchor_v,
            'sum': sum_v,
            'smooth': smooth_v,
            'frac': frac_v,
        }

        # ── v0.9.3: 首次成功运行时打印确认 ──
        if not hasattr(self, '_cons_diag_printed'):
            self._cons_diag_printed = True
            print(f"  [守恒诊断] compute_conservation_full_grid 首次运行: "
                  f"anchor={anchor_v:.3f} sum={sum_v:.3f} "
                  f"smooth={smooth_v:.3f} frac={frac_v:.3f}")

        # 保存到历史日志
        for k, v in cons_losses.items():
            self.conservation_losses_log.setdefault(k, []).append(v)

        # v0.8.0: 存储最终守恒输出供外部调用 (run_example / visual)
        self._cons_T_grid = T_grid.detach().cpu().numpy()
        self._cons_t_grids = {k: v.detach().cpu().numpy()
                              for k, v in t_grids.items()}
        self._cons_p_grids = {k: v.detach().cpu().numpy()
                              for k, v in p_grids.items()}
        # 存储 redox 预测
        if redox_pred is not None:
            self._cons_redox_grid = redox_pred.mean(dim=2).squeeze(0).squeeze(0).detach().cpu().numpy()

        return cons_losses

    @torch.no_grad()
    def validate_epoch(self, val_loader):
        """
        验证一个 epoch — 仅在 patch 上计算分类损失和指标。
        Lithology thickness artifacts are materialized once after training.
        """
        self.model.eval()
        total_loss = 0.0
        total_valid = 0
        reg_total = 0.0
        reg_count_total = 0
        coupling_total = 0.0
        presence_total = 0.0
        continuity_total = 0.0
        continuity_edge_total = 0
        thin_count_total = 0
        all_preds, all_targets = [], []
        use_amp = self.scaler is not None

        cls_criterion = (self.criterion.cls_loss
                         if self.use_conservation_loss
                         else self.criterion)

        for batch in val_loader:
            geo_grid = batch[0].to(self.device)
            target = batch[1].to(self.device)
            if len(batch) >= 3:
                sc = batch[2].to(self.device)
            else:
                B = geo_grid.size(0)
                sc = (self.spatial_coords.to(self.device)
                      if self.spatial_coords is not None
                      else geo_grid.new_zeros(B, 3))
            patch_valid = batch[3].to(self.device) if len(batch) >= 4 else None
            has_thickness = len(batch) >= 7
            classification_observed = (
                batch[7].to(self.device) if has_thickness and len(batch) >= 8
                else (batch[4].to(self.device) if not has_thickness and len(batch) >= 5
                      else None))
            if classification_observed is not None:
                effective_classification_mask = (
                    patch_valid.bool() & classification_observed.bool()
                    if patch_valid is not None else classification_observed.bool())
            else:
                effective_classification_mask = patch_valid
            thickness_fraction_target = batch[4].to(self.device) if has_thickness else None
            thickness_observed = batch[6].to(self.device) if has_thickness else None
            if has_thickness and patch_valid is not None:
                thickness_observed = thickness_observed & patch_valid.bool()
            thin_weights, thin_count_batch = self._thin_layer_weights(
                thickness_fraction_target, thickness_observed)

            with torch.cuda.amp.autocast() if use_amp else nullcontext():
                if has_thickness:
                    outputs = self.model(
                        geo_grid, spatial_coords=sc, return_logits=True,
                        return_mineralized_thickness=True,
                        thickness_dz=(self.mineralized_thickness_dz or 1.0))
                    logits, (predicted_fraction, _) = outputs
                else:
                    logits = self.model(
                        geo_grid, spatial_coords=sc, return_logits=True)
                    predicted_fraction = None
                cls_loss, valid_count = self._masked_classification_loss(
                    cls_criterion, logits, target, effective_classification_mask,
                    update_running_stats=False,
                    voxel_weights=(thin_weights if has_thickness else None))
                if cls_loss is None:
                    continue
                reg_loss, reg_count = self._masked_thickness_loss(
                    predicted_fraction, thickness_fraction_target,
                    thickness_observed,
                    voxel_weights=(thin_weights if has_thickness else None),
                    beta=self.thickness_fraction_beta)
                if reg_loss is None:
                    reg_loss = cls_loss.new_zeros(())
                    reg_count = 0
                coupling_loss, presence_raw, continuity_raw, edge_count = \
                    self._mineralized_thickness_constraint_loss(
                        logits, predicted_fraction,
                        thickness_fraction_target, thickness_observed,
                        patch_valid)
                cls_weight = (self.classification_loss_weight if reg_count else 1.0)
                loss = (cls_weight * cls_loss +
                        self.thickness_loss_weight * reg_loss + coupling_loss)

            effective_mask = (effective_classification_mask.bool()
                              if effective_classification_mask is not None
                              else torch.ones_like(target, dtype=torch.bool))
            total_loss += loss.item() * valid_count
            if reg_count:
                reg_total += reg_loss.item() * reg_count
                reg_count_total += reg_count
            coupling_total += coupling_loss.item() * valid_count
            presence_total += presence_raw.item() * valid_count
            continuity_total += continuity_raw.item() * valid_count
            continuity_edge_total += edge_count
            thin_count_total += int(thin_count_batch)
            total_valid += valid_count
            predictions = torch.sigmoid(logits).squeeze(1)
            all_preds.append(predictions.masked_select(effective_mask).cpu().numpy())
            all_targets.append(target.masked_select(effective_mask).cpu().numpy())

        if total_valid == 0 or not all_preds:
            raise RuntimeError('验证 patch 没有任何有效体素')
        avg_loss = total_loss / total_valid
        self.last_val_loss_components = {
            'total': float(avg_loss),
            'thickness_regression': float(reg_total / max(reg_count_total, 1)),
            'thickness_loss_space': 'mineralized_occupancy_fraction',
            'coupling': float(coupling_total / max(total_valid, 1)),
            'presence_consistency': float(presence_total / max(total_valid, 1)),
            'continuity': float(continuity_total / max(total_valid, 1)),
            'continuity_edges': int(continuity_edge_total),
            'thin_observed_voxels': int(thin_count_total),
            'observed_thickness_voxels': int(reg_count_total),
        }
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        metrics = ProspectMetrics(
            all_targets, all_preds,
            threshold=float(getattr(self, 'decision_threshold', 0.20)),
            mode='binary')
        return avg_loss, metrics

    @torch.no_grad()
    def validate_full_grid(self, geo_grid, target_grid, voxel_meta=None):
        """Evaluate one validation grid once on its observed valid domain."""
        target = np.asarray(target_grid, dtype=np.float32)
        probability = np.asarray(
            self.predict_grid(geo_grid, voxel_meta=voxel_meta),
            dtype=np.float32)
        if target.shape != probability.shape:
            raise RuntimeError(
                f'full-grid validation shape mismatch: {target.shape} vs '
                f'{probability.shape}')
        meta = voxel_meta or {}
        mask = np.ones(target.shape, dtype=bool)
        for name, invert in (
                ('valid_mask', False), ('inference_domain_mask', False),
                ('padding_mask', True), ('classification_observation_mask', False)):
            value = meta.get(name)
            if value is None:
                continue
            value = np.asarray(value, dtype=bool)
            if value.shape != target.shape:
                raise RuntimeError(
                    f'full-grid validation {name} shape mismatch: '
                    f'{value.shape} vs {target.shape}')
            mask &= ~value if invert else value
        finite_evaluation = np.isfinite(target) & np.isfinite(probability)
        nonfinite_count = int((mask & ~finite_evaluation).sum())
        if nonfinite_count:
            raise RuntimeError(
                'full-grid validation contains nonfinite observed targets/predictions '
                f'after inference safeguards: count={nonfinite_count}; '
                'refusing biased model selection by dropping validation samples')
        mask &= finite_evaluation
        y_true = target[mask]
        y_prob = np.clip(probability[mask], 1e-7, 1.0 - 1e-7)
        if y_true.size == 0:
            raise RuntimeError(
                'full-grid validation has no finite observed voxels '
                f'(nonfinite_predictions={nonfinite_count})')
        avg_loss = float(-(y_true * np.log(y_prob) +
                           (1.0 - y_true) * np.log(1.0 - y_prob)).mean())
        metrics = ProspectMetrics(
            y_true, y_prob,
            threshold=float(getattr(self, 'decision_threshold', 0.20)),
            mode='binary')
        per_hole = {}
        hole_index = meta.get('observation_hole_index')
        hole_keys = meta.get('observation_hole_keys') or []
        if hole_index is not None:
            hole_index = np.asarray(hole_index)
            if hole_index.shape == target.shape:
                for hole_number, hole_key in enumerate(hole_keys):
                    hole_mask = mask & (hole_index == hole_number)
                    hole_true = target[hole_mask]
                    if hole_true.size == 0:
                        continue
                    hole_prob = np.clip(probability[hole_mask], 1e-7, 1.0 - 1e-7)
                    hole_metrics = ProspectMetrics(
                        hole_true, hole_prob,
                        threshold=float(getattr(self, 'decision_threshold', 0.20)),
                        mode='binary')
                    per_hole[str(hole_key)] = {
                        'n_valid': int(hole_true.size),
                        'positive_count': int((hole_true > 0.5).sum()),
                        'negative_count': int((hole_true <= 0.5).sum()),
                        'ap': float(getattr(
                            hole_metrics, 'interval_pr_auc_ap', np.nan)),
                        'auc': float(getattr(hole_metrics, 'auc', np.nan)),
                        'mcc': float(getattr(hole_metrics, 'mcc', np.nan)),
                    }
        self.last_full_grid_validation = {
            'n_valid': int(mask.sum()),
            'n_total': int(mask.size),
            'n_nonfinite_excluded': nonfinite_count,
            'inference_numerics': dict(getattr(self, 'last_inference_numerics', {})),
            'positive_count': int((y_true > 0.5).sum()),
            'negative_count': int((y_true <= 0.5).sum()),
            'positive_ratio': float(y_true.mean()),
            'probability_mean': float(y_prob.mean()),
            'probability_std': float(y_prob.std()),
            'probability_min': float(y_prob.min()),
            'probability_max': float(y_prob.max()),
            'predicted_positive_count': int((y_prob >= float(
                getattr(self, 'decision_threshold', 0.20))).sum()),
            'ap_baseline': float(y_true.mean()),
            'brier_baseline': float(y_true.mean() * (1.0 - y_true.mean())),
            'loss_definition': 'unweighted_observed_binary_cross_entropy',
            'has_both_classes': bool(np.unique(y_true).size >= 2),
            'per_hole': per_hole,
        }
        return avg_loss, metrics

    def train(self, train_loader, val_loader, n_epochs=50,
              early_stop_patience=40, print_freq=5,
              detect_anomaly=None):
        """
        Full training loop for voxel-based model.

        detect_anomaly: 若为 True, 启用 torch.autograd.set_detect_anomaly 定位 NaN 算子.
                       默认从环境变量 ACAWLR_DEBUG_ANOMALY=1 读取.
        """
        if detect_anomaly is None:
            detect_anomaly = os.environ.get('ACAWLR_DEBUG_ANOMALY', '0') == '1'
        if detect_anomaly:
            torch.autograd.set_detect_anomaly(True)
            print(f"  [DEBUG] autograd anomaly detection 已启用")

        self.train_losses = []
        self.val_losses = []
        self.best_epoch = 0
        self.best_val_auc = 0.0
        self.best_val_average_precision = float('-inf')
        self.best_val_mcc = float('-inf')
        self.checkpoint_selection_metric = 'validation_average_precision'
        self.checkpoint_selection_fallback_reason = None
        self._checkpoint_selection_uses_ap = False
        self.best_checkpoint_written = False
        self._training_strategy = {
            'n_epochs': int(n_epochs),
            'early_stop_patience': int(early_stop_patience),
            'scheduler': self.scheduler_name,
            'scheduler_patience': int(self.scheduler_params.get('reduce_patience', 5)),
            'validation_mode': getattr(self, 'validation_mode', 'patch'),
            'decision_threshold': float(getattr(
                self, 'decision_threshold', 0.20)),
            'threshold_source': getattr(
                self, 'decision_threshold_source', 'legacy_fixed_0.2'),
            'checkpoint_selection_policy': (
                'validation_ap_when_supported_else_last_epoch'),
            'classification_mask_semantics': getattr(
                self, 'classification_mask_semantics', 'legacy_valid_mask'),
            'thickness_supervision': {
                'enabled': bool(self.thickness_loss_weight > 0 and
                                self.mineralized_thickness_dz is not None),
                'loss_weight': float(self.thickness_loss_weight),
                'classification_loss_weight': float(self.classification_loss_weight),
                'loss_space': 'mineralized_occupancy_fraction',
                'loss': 'masked_weighted_smooth_l1',
                'beta_fraction': float(self.thickness_fraction_beta),
                'voxel_dz_m': self.mineralized_thickness_dz,
                'target_semantics': 'observed_occupancy_fraction',
                'thickness_m_semantics': 'fraction_times_voxel_dz_for_evaluation',
            },
            'mineralized_thickness_constraints': dict(
                self.mineralized_thickness_constraints),
        }
        cls_criterion = (self.criterion.cls_loss
                         if self.use_conservation_loss else self.criterion)
        if isinstance(cls_criterion, AdaptiveFocalLoss):
            self._training_strategy['adaptive_focal'] = {
                'alpha_initial': 0.65,
                'alpha_min': float(cls_criterion.alpha_min),
                'alpha_max': float(cls_criterion.alpha_max),
                'gamma': float(cls_criterion.gamma),
                'momentum': float(cls_criterion.momentum),
            }
        support_ok = (self.validation_support is None or
                      bool(self.validation_support.get('ok', False)))
        self._training_strategy['early_stopping_enabled'] = bool(
            support_ok and early_stop_patience > 0)
        self._training_strategy['validation_selection_enabled'] = support_ok
        early_stop_display = (str(early_stop_patience) if support_ok else
                              f'disabled_low_support(configured={early_stop_patience})')
        print(f"  训练策略: epochs={n_epochs} scheduler_patience="
              f"{self._training_strategy['scheduler_patience']} "
              f"early_stop={early_stop_display} "
              f"threshold={self._training_strategy['decision_threshold']:.2f}")

        if getattr(self, 'training_validation_status', 'independent') != 'independent':
            raise ValueError('voxel model selection requires independent validation')
        if val_loader is None:
            raise ValueError('independent validation requires a validation loader')

        for epoch in range(n_epochs):
            # ── Epoch 级多尺度切换 ──
            train_ds = getattr(train_loader, 'dataset', None)
            if train_ds is not None and hasattr(train_ds, 'set_epoch_scale'):
                train_ds.set_epoch_scale(epoch)
            val_ds = getattr(val_loader, 'dataset', None)
            if val_ds is not None and hasattr(val_ds, 'set_epoch_scale'):
                val_ds.set_epoch_scale(epoch)

            train_generator = getattr(train_loader, 'generator', None)
            if train_generator is not None and getattr(self, 'training_seed', None) is not None:
                train_generator.manual_seed(int(self.training_seed) + epoch)
            train_loss = self.train_epoch(train_loader)
            if getattr(self, 'validation_mode', 'patch') == 'full_grid':
                val_loss, val_metrics = self.validate_full_grid(
                    self.validation_geo, self.validation_target,
                    self.validation_meta)
            else:
                val_loss, val_metrics = self.validate_epoch(val_loader)

            # Keep an immutable validation snapshot for checkpoint selection.
            val_ap = float(getattr(val_metrics, 'interval_pr_auc_ap', np.nan))
            val_mcc = float(getattr(val_metrics, 'mcc', np.nan))
            ap_available = bool(getattr(
                val_metrics, 'valid_binary_ranking', False) and
                np.isfinite(val_ap))
            support_ok = (self.validation_support is None or
                          bool(self.validation_support.get('ok', False)))
            if not support_ok:
                self.checkpoint_selection_metric = 'unvalidated_last_epoch'
                self.checkpoint_selection_fallback_reason = (
                    'validation_' + str(self.validation_support.get('status', 'low_support')))
                is_better = False
            elif ap_available:
                if not self._checkpoint_selection_uses_ap:
                    is_better = True
                elif val_ap > self.best_val_average_precision + 1e-12:
                    is_better = True
                elif abs(val_ap - self.best_val_average_precision) <= 1e-12:
                    best_mcc = self.best_val_mcc
                    is_better = (
                        (np.isfinite(val_mcc) and not np.isfinite(best_mcc)) or
                        (np.isfinite(val_mcc) and np.isfinite(best_mcc) and
                         (val_mcc > best_mcc + 1e-12 or
                          (abs(val_mcc - best_mcc) <= 1e-12 and
                           val_loss < self.best_val_loss))))
                else:
                    is_better = False
                self.checkpoint_selection_fallback_reason = None
            elif np.isfinite(val_loss):
                self.checkpoint_selection_fallback_reason = (
                    'validation_ap_undefined_single_class_or_empty')
                is_better = (not self._checkpoint_selection_uses_ap and
                             val_loss < self.best_val_loss)
            else:
                self.checkpoint_selection_fallback_reason = 'validation_metric_undefined'
                is_better = False
            _validation_model_state = None
            _validation_optimizer_state = None
            _validation_scheduler_state = None
            if is_better:
                _validation_model_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.model.state_dict().items()}
                _validation_optimizer_state = copy.deepcopy(
                    self.optimizer.state_dict())
                _validation_scheduler_state = (
                    copy.deepcopy(self.scheduler.state_dict())
                    if self.scheduler is not None else None)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            # ── NaN 巡检 ──
            _param_nan = any(torch.isnan(p).any() for p in self.model.parameters())
            _buf_nan = any(torch.isnan(b).any() for b in self.model.buffers())
            if _param_nan or _buf_nan:
                print(f"  [NaN巡检 Epoch {epoch+1}] 参数NaN bufferNaN")

            # ── 自适应守恒训练 ──
            if False:
                _ckpt_state = copy.deepcopy(self.model.proportion_head.state_dict())
                try:
                    _cons_result = self._conservation_grad_step(
                        self.geo_full, epoch)
                except torch.cuda.OutOfMemoryError:
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.device.type == 'cuda':
                        torch.cuda.empty_cache()
                    _cons_result = {
                        'skipped': True, 'reason': 'conservation_cuda_oom'}
                    print(f"  [OOM] stage=conservation epoch={epoch+1} "
                          f"action=skip_step architecture_changed=False")
                if _cons_result and _cons_result.get('skipped'):
                    self.optimizer.zero_grad(set_to_none=True)
                else:
                    # 梯度前后检查 + 裁剪 + step + buffer回退
                    _fixed = 0
                    for n, p in self.model.named_parameters():
                        if p.grad is not None and not torch.isfinite(p.grad).all():
                            if 'aniso_estimator' in n:
                                p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                                _fixed += 1
                    _bad_grad = any(p.grad is not None and not torch.isfinite(p.grad).all()
                                    for p in self.model.parameters())
                    if _bad_grad:
                        _bad_names = [n for n, p in self.model.named_parameters()
                                      if p.grad is not None and not torch.isfinite(p.grad).all()]
                        print(f"  [grad NaN] {len(_bad_names)} params: {_bad_names[:3]}...")
                        self.cons_bad_count += 1
                        self.optimizer.zero_grad(set_to_none=True)
                    else:
                        _params_with_grad = [p for n, p in self.model.named_parameters()
                                            if 'proportion_head' in n and p.grad is not None]
                        _unexpected_grad = [n for n, p in self.model.named_parameters()
                                            if 'proportion_head' not in n and p.grad is not None]
                        if _unexpected_grad:
                            raise RuntimeError(
                                f'守恒步骤检测到非 proportion_head 梯度: {_unexpected_grad[:5]}')
                        if _params_with_grad:
                            _raw_norm = float(
                                sum(p.grad.norm()**2 for p in _params_with_grad)**0.5)
                            print(f"  [grad] raw_norm={_raw_norm:.1f} "
                                  f"n_params={len(_params_with_grad)}")
                            torch.nn.utils.clip_grad_norm_(_params_with_grad, 0.5)
                        self.optimizer.step()
                        _bad_buf = any(not torch.isfinite(buf).all()
                                       for _, buf in self.model.named_buffers())
                        if _bad_buf:
                            print(f"  [buf NaN] step后回退 Epoch {epoch+1} 比例头状态")
                            self.model.proportion_head.load_state_dict(_ckpt_state)

                # 重置 AMP scaler
                if self.scaler is not None:
                    self.scaler._found_inf = torch.zeros(1, device=self.device)
                # 训练期输出已由本次守恒前向缓存；避免每 epoch 再跑一次完整主干。
                # 最终最佳 checkpoint 加载后由调用方显式重算一次。

            scheduler_monitor_configured = self.scheduler_monitor
            scheduler_monitor_used = 'none'
            scheduler_value = float('nan')
            scheduler_fallback_reason = None
            if self.scheduler is not None:
                if isinstance(
                        self.scheduler,
                        torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler_monitor_used = scheduler_monitor_configured
                    scheduler_value = val_loss
                    metric_values = {
                        'val_ap': val_ap,
                        'val_auc': float(getattr(val_metrics, 'auc', np.nan)),
                        'val_mcc': val_mcc,
                        'val_loss': val_loss,
                        'val_cls': val_loss,
                    }
                    metric_value = float(
                        metric_values.get(scheduler_monitor_configured, val_loss))
                    if scheduler_monitor_configured in {
                            'val_ap', 'val_auc', 'val_mcc'}:
                        if np.isfinite(metric_value):
                            scheduler_value = -metric_value
                        else:
                            scheduler_monitor_used = 'val_loss'
                            scheduler_value = val_loss
                            scheduler_fallback_reason = (
                                f'{scheduler_monitor_configured}_undefined')
                    if support_ok:
                        self.scheduler.step(scheduler_value)
                    else:
                        scheduler_monitor_used = 'skipped_low_support'
                        scheduler_value = float('nan')
                        scheduler_fallback_reason = self.validation_support.get('status')
                else:
                    scheduler_monitor_used = 'epoch'
                    self.scheduler.step()
            self.last_scheduler_info = {
                'monitor': scheduler_monitor_used,
                'configured_monitor': scheduler_monitor_configured,
                'value': scheduler_value,
                'fallback_reason': scheduler_fallback_reason,
            }
            self.scheduler_effective_monitor = scheduler_monitor_used

            # ── AdaptiveFocalLoss: 每轮后根据正负 loss 比更新 α ──
            if hasattr(self.criterion, 'update_alpha'):
                self.criterion.update_alpha()

            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('Metrics/AUC', val_metrics.auc, epoch)
                components = getattr(self, 'last_train_loss_components', {})
                if components:
                    self.writer.add_scalar(
                        'Loss/classification', components.get('classification', 0.0), epoch)
                    self.writer.add_scalar(
                        'Loss/thickness_regression',
                        components.get('thickness_regression', 0.0), epoch)
                    self.writer.add_scalar(
                        'Loss/thickness_observed_voxels',
                        components.get('observed_thickness_voxels', 0), epoch)
                    for key in ('coupling', 'presence_consistency', 'continuity',
                                'thin_observed_voxels'):
                        self.writer.add_scalar(
                            f'Loss/{key}', components.get(key, 0.0), epoch)

            if epoch % print_freq == 0 or epoch == n_epochs - 1:
                extra = ' ' + self._classification_log_fields()
                components = getattr(self, 'last_train_loss_components', {})
                thin_info = ''
                if components:
                    thin_info = (f" | cpl={components.get('coupling', 0.0):.4f}"
                                 f" cont={components.get('continuity', 0.0):.4f}"
                                 f" layer={components.get('implicit_layer_prior', 0.0):.4f}"
                                 f" thin_obs_visits={components.get('thin_observed_voxels', 0)}")
                    if isinstance((self.criterion.cls_loss if self.use_conservation_loss
                                   else self.criterion), PairwiseRankingBCEWithLogitsLoss):
                        thin_info += (f" rank={components.get('pairwise_ranking', 0.):.4f}"
                                      f" rank_pairs={components.get('ranking_pairs', 0)}")
                validation_info = ''
                validation_loss_basis = ''
                audit = getattr(self, 'last_full_grid_validation', {})
                if getattr(self, 'validation_mode', 'patch') == 'full_grid' and audit:
                    count = audit['n_valid']
                    positives = audit['predicted_positive_count']
                    status = ('all_positive' if positives == count else
                              'all_negative' if positives == 0 else 'mixed')
                    validation_info = (
                        f" | val_n={count} AP_base={audit['ap_baseline']:.4f}"
                        f" Brier_base={audit['brier_baseline']:.4f}"
                        f" pred_pos={positives}/{count}({status})"
                        f" p_std={audit['probability_std']:.4g}")
                    validation_loss_basis = ' (BCE_unweighted)'
                configured_info = (f" | scheduler_monitor_configured={scheduler_monitor_configured}"
                                   if scheduler_monitor_used != scheduler_monitor_configured else '')
                print(f"Epoch {epoch+1}/{n_epochs} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Val Loss: {val_loss:.4f}{validation_loss_basis} | "
                      f"Val@{getattr(self, 'decision_threshold', 0.20):.2f} "
                      f"{val_metrics.summary()} cls_w={self.classification_loss_weight:.3f}"
                      f"{extra}{thin_info}{validation_info} | "
                      f"scheduler_monitor={scheduler_monitor_used}{configured_info} | "
                      f"scheduler_value={scheduler_value:.6g} | "
                      f"lr={self.optimizer.param_groups[0]['lr']:.3g}"
                      + (f" | lr_hold_reason={scheduler_fallback_reason}"
                         if scheduler_fallback_reason else ''))

            if is_better:
                self.best_val_loss = val_loss
                self.best_val_auc = val_metrics.auc
                self.best_val_average_precision = val_ap
                self.best_val_mcc = val_mcc
                self._checkpoint_selection_uses_ap = ap_available
                self.best_epoch = epoch
                self.no_improve_epochs = 0
                ckpt = {'epoch': epoch,
                        'model_state_dict': _validation_model_state,
                         'checkpoint_parameter_timing': 'validation',
                        'optimizer_state_dict': _validation_optimizer_state,
                        'scheduler_state_dict': _validation_scheduler_state,
                        'val_loss': val_loss, 'val_auc': val_metrics.auc,
                        'val_average_precision': val_ap,
                        'val_mcc': val_mcc,
                        'val_brier': getattr(val_metrics, 'brier', np.nan),
                        'val_ece': getattr(val_metrics, 'ece', None),
                        'validation_reliability': getattr(val_metrics, 'reliability', None),
                        'checkpoint_selection_metric': self.checkpoint_selection_metric,
                        'checkpoint_selection_policy': self._training_strategy[
                            'checkpoint_selection_policy'],
                         'checkpoint_selection_fallback_reason': (
                             self.checkpoint_selection_fallback_reason),
                         'scheduler_effective_monitor': scheduler_monitor_used,
                        'best_epoch': self.best_epoch,
                        'best_val_loss': self.best_val_loss,
                        'best_val_auc': self.best_val_auc,
                        'best_val_average_precision': self.best_val_average_precision,
                        'best_val_mcc': self.best_val_mcc,
                        'no_improve_epochs': self.no_improve_epochs,
                        'train_losses': list(self.train_losses),
                        'val_losses': list(self.val_losses),
                         'validation_support': self.validation_support,
                         '_checkpoint_selection_uses_ap': (
                             self._checkpoint_selection_uses_ap),
                        'numpy_rng_state': np.random.get_state(),
                        'torch_rng_state': torch.get_rng_state(),
                        'cuda_rng_state_all': (torch.cuda.get_rng_state_all()
                                               if torch.cuda.is_available() else None),
                        'criterion_state_dict': self.criterion.state_dict(),
                        'criterion_runtime_state': {
                            'adaptive_focal_step_count': int(getattr(
                                cls_criterion, '_step_count', 0))},
                        'training_strategy': dict(self._training_strategy),
                        'training_seed': getattr(self, 'training_seed', None),
                        'voxel_checkpoint_format_version': 4,
                        'artifact_metadata': self.artifact_metadata}
                if self.scaler is not None:
                    ckpt['scaler_state_dict'] = self.scaler.state_dict()
                torch.save(ckpt, os.path.join(self.model_save_dir, 'best_model_voxel.pt'))
                self.best_checkpoint_written = True
                # Continue training from the post-conservation parameters; the
                # best artifact intentionally retains the pre-step snapshot.
            else:
                self.no_improve_epochs += 1

            last_ckpt = {
                'epoch': epoch,
                'checkpoint_status': ('last_epoch_resume' if support_ok else
                                      'last_epoch_diagnostic'),
                'checkpoint_selection_metric': self.checkpoint_selection_metric,
                'checkpoint_selection_fallback_reason': (
                    self.checkpoint_selection_fallback_reason),
                'scheduler_effective_monitor': self.scheduler_effective_monitor,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': (self.scheduler.state_dict()
                                         if self.scheduler is not None else None),
                'scaler_state_dict': (self.scaler.state_dict()
                                      if self.scaler is not None else None),
                'best_epoch': self.best_epoch,
                'best_val_loss': self.best_val_loss,
                 'best_val_auc': self.best_val_auc,
                 'best_val_average_precision': self.best_val_average_precision,
                 'best_val_mcc': self.best_val_mcc,
                 '_checkpoint_selection_uses_ap': (
                     self._checkpoint_selection_uses_ap),
                 'no_improve_epochs': self.no_improve_epochs,
                 'train_losses': list(self.train_losses),
                 'training_seed': getattr(self, 'training_seed', None),
                 'val_losses': list(self.val_losses),
                 'validation_support': self.validation_support,
                'numpy_rng_state': np.random.get_state(),
                'torch_rng_state': torch.get_rng_state(),
                'cuda_rng_state_all': (torch.cuda.get_rng_state_all()
                                       if torch.cuda.is_available() else None),
                'criterion_state_dict': self.criterion.state_dict(),
                'criterion_runtime_state': {
                    'adaptive_focal_step_count': int(getattr(
                        cls_criterion, '_step_count', 0))},
                'training_strategy': dict(self._training_strategy),
                'voxel_checkpoint_format_version': 4,
                'artifact_metadata': self.artifact_metadata,
            }
            torch.save(last_ckpt, os.path.join(
                self.model_save_dir, 'last_model_voxel.pt'))

            if (support_ok and early_stop_patience > 0 and
                    self.no_improve_epochs >= early_stop_patience):
                print(f"Early stopping at epoch {epoch+1}")
                break

        if self.writer:
            self.writer.close()

        self.export_training_log()

        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_epoch': self.best_epoch,
            'best_val_loss': self.best_val_loss,
            'best_val_auc': self.best_val_auc,
            'best_val_average_precision': self.best_val_average_precision,
            'best_val_mcc': self.best_val_mcc,
            'checkpoint_selection_metric': self.checkpoint_selection_metric,
            'checkpoint_selection_fallback_reason': self.checkpoint_selection_fallback_reason,
            'best_checkpoint_written': bool(self.best_checkpoint_written),
            'last_checkpoint_written': bool(self.train_losses),
            'validation_support': self.validation_support,
            'training_validation_status': 'independent',
        }

    def export_training_log(self):
        """导出体素模型训练日志."""
        log_dir = os.path.dirname(self.model_save_dir)
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        log_path = os.path.join(log_dir, f'voxel_training_{timestamp}.txt')
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write(f"Voxel Training Log\n")
            status = getattr(self, 'training_validation_status', 'independent')
            f.write(f"Validation Status: {status}\n")
            if status == 'independent' and self.best_checkpoint_written:
                f.write(f"Best Epoch: {self.best_epoch}\n")
                f.write(f"Best Val Loss: {self.best_val_loss:.6f}\n")
                f.write(f"Best Val AUC: {self.best_val_auc:.4f}\n")
            else:
                f.write('Checkpoint: last epoch (no eligible validation selection)\n')
            f.write(f"Total Epochs: {len(self.train_losses)}\n\n")
            f.write(f"{'Epoch':<8}{'Train Loss':<16}{'Val Loss':<16}\n")
            f.write("-" * 40 + "\n")
            for epoch, train_loss in enumerate(self.train_losses):
                val_loss = (f'{self.val_losses[epoch]:.6f}'
                            if epoch < len(self.val_losses) else 'N/A')
                f.write(f"{epoch:<8}{train_loss:<16.6f}{val_loss:<16}\n")
        print(f"  [voxel] 训练日志已保存: {log_path}")

    @staticmethod
    def _redox_input_copy(geo_features, voxel_meta):
        """Return a copy with all target-provenance redox/color channels masked."""
        masked = np.asarray(geo_features, dtype=np.float32).copy()
        names = list((voxel_meta or {}).get('all_channel_names', []))
        hidden = []
        for index, name in enumerate(names):
            if (name.startswith('redox_') or name.startswith('lith_color_')):
                masked[index] = 0.0
                hidden.append(name)
        return masked, hidden

    @staticmethod
    def _redox_metrics(target, probability):
        y = np.asarray(target, dtype=np.int64).reshape(-1)
        p = np.asarray(probability, dtype=np.float64).reshape(-1)
        pred = (p >= 0.5).astype(np.int64)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        result = {
            'n': int(len(y)),
            'nll': float(-np.mean(
                y * np.log(np.clip(p, 1e-8, 1.0)) +
                (1 - y) * np.log(np.clip(1.0 - p, 1e-8, 1.0)))),
            'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'mcc': float(matthews_corrcoef(y, pred)),
            'precision_reduced': float(precision_score(y, pred, pos_label=0, zero_division=0)),
            'recall_reduced': float(recall_score(y, pred, pos_label=0, zero_division=0)),
            'precision_oxidized': float(precision_score(y, pred, pos_label=1, zero_division=0)),
            'recall_oxidized': float(recall_score(y, pred, pos_label=1, zero_division=0)),
            'support_reduced': int((y == 0).sum()),
            'support_oxidized': int((y == 1).sum()),
            'confusion_matrix': cm.tolist(),
        }
        if np.unique(y).size == 2:
            result.update({
                'roc_auc': float(roc_auc_score(y, p)),
                'average_precision': float(average_precision_score(y, p)),
                'brier': float(brier_score_loss(y, p)),
            })
        else:
            result.update({'roc_auc': None, 'average_precision': None, 'brier': None})
        return result

    def _cache_redox_split(self, geo_features, voxel_meta):
        redox = (voxel_meta or {}).get('redox') or {}
        observed = np.asarray(redox.get('observed_mask', []), dtype=bool)
        target = np.asarray(redox.get('target_grid', []), dtype=np.int64)
        if observed.size == 0 or target.shape != observed.shape or not observed.any():
            return None
        masked_geo, hidden = self._redox_input_copy(geo_features, voxel_meta)
        geo = torch.as_tensor(masked_geo, dtype=torch.float32,
                              device=self.device).unsqueeze(0)
        spatial = (self.spatial_coords.to(self.device)
                   if self.spatial_coords is not None else geo.new_zeros(1, 3))
        self.model.eval()
        with torch.no_grad():
            combined, _ = self.model.encode_combined(geo, spatial_coords=spatial)
        return {
            'combined': combined.detach(),
            'target': torch.as_tensor(target, dtype=torch.long, device=self.device),
            'mask': torch.as_tensor(observed, dtype=torch.bool, device=self.device),
            'hidden_channels': hidden,
            'metadata': redox,
        }

    def train_redox_class_head(self, train_geo, train_meta, val_geo, val_meta,
                               n_epochs=40, lr=2e-3, patience=10,
                               weight_decay=1e-4):
        """Freeze mineralization backbone and formally fit binary redox classification."""
        train_cache = self._cache_redox_split(train_geo, train_meta)
        val_cache = self._cache_redox_split(val_geo, val_meta) if val_geo is not None else None
        if train_cache is None or val_cache is None:
            return {'supported': False, 'trained': False,
                    'reason': 'missing_train_or_validation_redox_evidence'}
        train_y = train_cache['target'][train_cache['mask']]
        val_y = val_cache['target'][val_cache['mask']]
        if torch.unique(train_y).numel() < 2 or torch.unique(val_y).numel() < 2:
            return {'supported': False, 'trained': False,
                    'reason': 'train_or_validation_redox_single_class'}
        requires_grad = {name: param.requires_grad
                         for name, param in self.model.named_parameters()}
        for name, param in self.model.named_parameters():
            param.requires_grad = name.startswith('redox_class_head.')
        params = list(self.model.redox_class_head.parameters())
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        counts = torch.bincount(train_y, minlength=2).float()
        weights = counts.sum() / counts.clamp(min=1.0)
        weights = weights / weights.mean()
        before_probability = None
        self.model.eval()
        with torch.no_grad():
            before_probability = torch.sigmoid(
                self.model.pred_head(train_cache['combined'])).cpu()
        best_state, best_f1, best_loss, wait = None, -np.inf, float('inf'), 0
        gradient_verified = False
        parameter_changed = False
        initial_head = {k: v.detach().cpu().clone()
                        for k, v in self.model.redox_class_head.state_dict().items()}
        history = []
        try:
            for epoch in range(int(n_epochs)):
                optimizer.zero_grad(set_to_none=True)
                logits = self.model.redox_class_head(train_cache['combined'])
                logits_obs = logits.permute(0, 2, 3, 4, 1)[0][train_cache['mask']]
                loss = F.cross_entropy(logits_obs, train_y, weight=weights)
                loss.backward()
                grads = [p.grad for p in params if p.grad is not None]
                gradient_verified = gradient_verified or bool(
                    grads and all(torch.isfinite(g).all() for g in grads) and
                    any(float(g.abs().sum()) > 0 for g in grads))
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                with torch.no_grad():
                    val_logits = self.model.redox_class_head(val_cache['combined'])
                    val_obs = val_logits.permute(0, 2, 3, 4, 1)[0][val_cache['mask']]
                    val_loss = F.cross_entropy(val_obs, val_y, weight=weights)
                    val_prob = torch.softmax(val_obs, dim=1)[:, 1].cpu().numpy()
                    metrics = self._redox_metrics(val_y.cpu().numpy(), val_prob)
                value = float(val_loss)
                history.append({'epoch': epoch + 1, 'val_loss': value, **metrics})
                if metrics['macro_f1'] > best_f1 or (
                        metrics['macro_f1'] == best_f1 and value < best_loss):
                    best_f1, best_loss = metrics['macro_f1'], value
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in self.model.redox_class_head.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= int(patience):
                        break
            if best_state is not None:
                self.model.redox_class_head.load_state_dict(best_state)
            parameter_changed = any(
                not torch.equal(value.detach().cpu(), initial_head[key])
                for key, value in self.model.redox_class_head.state_dict().items())
            with torch.no_grad():
                after_probability = torch.sigmoid(
                    self.model.pred_head(train_cache['combined'])).cpu()
            if not torch.equal(before_probability, after_probability):
                raise RuntimeError('redox头训练改变了冻结的矿化概率输出')
            train_prediction = self.predict_redox_grid(train_geo, train_meta)
            validation_prediction = self.predict_redox_grid(val_geo, val_meta)
            result = {
                'supported': True,
                'trained': bool(gradient_verified and parameter_changed and best_state is not None),
                'gradient_verified': gradient_verified,
                'parameter_changed': parameter_changed,
                'best_val_macro_f1': float(best_f1),
                'best_val_loss': float(best_loss),
                'best_epoch': int(max(
                    (row['epoch'] for row in history
                     if row['macro_f1'] == best_f1), default=0)),
                'history': history,
                'hidden_channels': train_cache['hidden_channels'],
                'train_metrics': train_prediction['metrics'],
                'validation_metrics': validation_prediction['metrics'],
                'predictions_by_split': {
                    'train': train_prediction,
                    'validation': validation_prediction,
                },
                'class_names': ['reduced', 'oxidized'],
                'label_mode': (train_cache['metadata'].get(
                    'label_mode', 'color_proxy_binary_v1')),
                'loss_wired': True,
                'optimizer_contains_head': True,
            }
            result['trained'] = bool(result['trained'])
            if result['trained']:
                checkpoint = {
                    'checkpoint_format_version': 1,
                    'target': 'redox_color_proxy_binary_v1',
                    'class_names': result['class_names'],
                    'trained': True,
                    'gradient_verified': bool(gradient_verified),
                    'parameter_changed': bool(parameter_changed),
                    'hidden_channels': list(result['hidden_channels']),
                    'best_epoch': result['best_epoch'],
                    'validation_metrics': result['validation_metrics'],
                    'model_state_dict': self.model.state_dict(),
                    'head_state_dict': self.model.redox_class_head.state_dict(),
                    'artifact_metadata': self.artifact_metadata,
                }
                torch.save(checkpoint, os.path.join(
                    self.model_save_dir, 'best_model_multitask.pt'))
            return result
        finally:
            for name, param in self.model.named_parameters():
                param.requires_grad = requires_grad[name]

    @torch.no_grad()
    def predict_redox_grid(self, geo_features, voxel_meta, require_evidence=True):
        redox_meta = (voxel_meta or {}).get('redox') or {}
        observed = np.asarray(redox_meta.get('observed_mask', []), dtype=bool)
        target = np.asarray(redox_meta.get('target_grid', []), dtype=np.int64)
        if require_evidence:
            cache = self._cache_redox_split(geo_features, voxel_meta)
            if cache is None:
                return {'supported': False, 'reason': 'no_redox_evidence'}
        else:
            masked_geo, hidden = self._redox_input_copy(geo_features, voxel_meta)
            geo = torch.as_tensor(masked_geo, dtype=torch.float32,
                                  device=self.device).unsqueeze(0)
            spatial = (self.spatial_coords.to(self.device)
                       if self.spatial_coords is not None else geo.new_zeros(1, 3))
            self.model.eval()
            combined, _ = self.model.encode_combined(geo, spatial_coords=spatial)
            cache = {
                'combined': combined.detach(),
                'hidden_channels': hidden,
                'mask': (torch.as_tensor(observed, dtype=torch.bool, device=self.device)
                         if observed.shape == tuple(geo.shape[-3:]) else None),
                'target': (torch.as_tensor(target, dtype=torch.long, device=self.device)
                           if target.shape == tuple(geo.shape[-3:]) else None),
            }
        logits = self.model.redox_class_head(cache['combined'])
        probability = torch.softmax(logits, dim=1).squeeze(0)
        oxidized = probability[1].cpu().numpy().astype(np.float32)
        reduced = probability[0].cpu().numpy().astype(np.float32)
        metrics = None
        if cache.get('mask') is not None and cache.get('target') is not None:
            mask_np = cache['mask'].cpu().numpy()
            target_np = cache['target'].cpu().numpy()
            if mask_np.any():
                metrics = self._redox_metrics(target_np[mask_np], oxidized[mask_np])
        confidence = np.maximum(reduced, oxidized)
        predicted = np.argmax(np.stack([reduced, oxidized]), axis=0).astype(np.uint8)
        entropy = -(np.stack([reduced, oxidized]) * np.log(
            np.clip(np.stack([reduced, oxidized]), 1e-8, 1.0))).sum(axis=0) / np.log(2.0)
        return {
            'supported': True,
            'probability_reduced': reduced,
            'probability_oxidized': oxidized,
            'predicted_class': predicted,
            'confidence': confidence.astype(np.float32),
            'entropy': entropy.astype(np.float32),
            'signed_score': (oxidized - reduced).astype(np.float32),
            'metrics': metrics,
            'hidden_channels': cache['hidden_channels'],
        }

    @staticmethod
    def _grade_prior_tensor(grade_meta, device):
        prior = np.asarray(grade_meta['grade_prior'], dtype=np.float32)
        support = np.asarray(grade_meta['grade_prior_support'], dtype=np.float32)
        distance = np.asarray(grade_meta['grade_prior_distance_m'], dtype=np.float32)
        finite = distance[np.isfinite(distance)]
        scale = float(np.percentile(finite, 90)) if len(finite) else 1.0
        distance = np.nan_to_num(distance, nan=scale, posinf=scale, neginf=0.0)
        distance = np.clip(distance / max(scale, 1e-6), 0.0, 1.0)
        stacked = np.stack([prior, support, distance], axis=0)
        return torch.as_tensor(stacked, dtype=torch.float32, device=device).unsqueeze(0)

    @staticmethod
    def _masked_grade_loss(mu, log_sigma, target, mask, support,
                           block_targets=None, prospect=None):
        mask = mask.bool()
        if not mask.any():
            return None, {'strong_nll': 0.0, 'block_huber': 0.0}
        sigma_inv2 = torch.exp(-2.0 * log_sigma)
        residual = mu - target
        nll = 0.5 * sigma_inv2 * residual.square() + log_sigma
        weights = support.clamp(min=1e-3)
        strong = (nll[mask] * weights[mask]).sum() / weights[mask].sum().clamp(min=1e-6)
        strong = strong + 0.2 * F.smooth_l1_loss(mu[mask], target[mask])
        block_loss = mu.new_tensor(0.0)
        n_blocks = 0
        if block_targets:
            probability = (prospect.detach() if prospect is not None
                           else torch.ones_like(mu))
            for record in block_targets:
                spatial_mask = torch.as_tensor(
                    record['mask'], dtype=torch.bool, device=mu.device)
                if not spatial_mask.any():
                    continue
                mask3 = spatial_mask.unsqueeze(0).unsqueeze(0).expand_as(mu)
                block_weights = probability * mask3.float()
                denom = block_weights.sum()
                if denom <= 0:
                    continue
                predicted = (mu * block_weights).sum() / denom
                observed = mu.new_tensor(float(record['grade_pct']))
                block_loss = block_loss + F.smooth_l1_loss(predicted, observed)
                n_blocks += 1
        if n_blocks:
            block_loss = block_loss / n_blocks
        total = strong + 0.5 * block_loss
        return total, {'strong_nll': float(strong.detach()),
                       'block_huber': float(block_loss.detach()),
                       'n_blocks': n_blocks}

    def train_grade_head(self, geo_features, grade_meta, n_epochs=80,
                         lr=2e-3, patience=15, weight_decay=1e-4):
        """Freeze probability model and fit conditional grade mean/variance."""
        if not grade_meta or not grade_meta.get('grade_supported', False):
            return {'supported': False,
                    'reason': (grade_meta or {}).get(
                        'grade_support_reason', 'grade_metadata_missing')}
        observed = np.asarray(grade_meta['grade_observed_mask'], dtype=bool).copy()
        target_grid = np.asarray(grade_meta['grade_target_grid'])
        if observed.shape != target_grid.shape:
            raise ValueError('grade observed mask and target grid shape mismatch')
        valid = grade_meta.get('valid_mask')
        if valid is not None:
            valid = np.asarray(valid, dtype=bool)
            if valid.shape != observed.shape:
                raise ValueError('grade valid mask and target grid shape mismatch')
            observed = observed & valid
        inference_domain = grade_meta.get('inference_domain_mask')
        if inference_domain is not None:
            inference_domain = np.asarray(inference_domain, dtype=bool)
            if inference_domain.shape != observed.shape:
                raise ValueError('inference domain mask and target grid shape mismatch')
            observed = observed & inference_domain
        padding = grade_meta.get('padding_mask')
        if padding is not None:
            padding = np.asarray(padding, dtype=bool)
            if padding.shape != observed.shape:
                raise ValueError('padding mask and target grid shape mismatch')
            observed = observed & ~padding
        if not observed.any():
            return {'supported': False, 'reason': 'no_valid_grade_voxels'}
        requires_grad = {name: param.requires_grad
                         for name, param in self.model.named_parameters()}
        for name, param in self.model.named_parameters():
            param.requires_grad = name.startswith('grade_head.')
        grade_params = [param for name, param in self.model.named_parameters()
                        if name.startswith('grade_head.')]
        optimizer = torch.optim.AdamW(grade_params, lr=lr, weight_decay=weight_decay)
        geo = torch.as_tensor(geo_features, dtype=torch.float32,
                              device=self.device).unsqueeze(0)
        prior = self._grade_prior_tensor(grade_meta, self.device)
        target = torch.as_tensor(
            grade_meta['grade_target_grid'], dtype=torch.float32,
            device=self.device).unsqueeze(0).unsqueeze(0)
        mask = torch.as_tensor(observed, dtype=torch.bool,
                               device=self.device).unsqueeze(0).unsqueeze(0)
        support = torch.as_tensor(
            grade_meta['grade_support_weight'], dtype=torch.float32,
            device=self.device).unsqueeze(0).unsqueeze(0)
        spatial = (self.spatial_coords.to(self.device)
                   if self.spatial_coords is not None
                   else geo.new_zeros(1, 3))
        observed_values = target[mask]
        median_grade = float(observed_values.median().detach())
        raw_bias = np.log(np.expm1(max(median_grade, 1e-6)))
        final = self.model.grade_head[-1]
        with torch.no_grad():
            final.bias[0] = float(raw_bias)
            final.bias[1] = float(np.log(max(median_grade * 0.25, 1e-4)))
        best_loss, best_state, wait = float('inf'), None, 0
        history = []
        probability_before = None
        self.model.eval()
        with torch.no_grad():
            combined, _ = self.model.encode_combined(
                geo, spatial_coords=spatial)
            combined = combined.detach()
            logits_cached = self.model.pred_head(combined).detach()
            probability_before = torch.sigmoid(logits_cached).detach().cpu()
        try:
            for epoch in range(int(n_epochs)):
                optimizer.zero_grad(set_to_none=True)
                grade_raw = self.model.grade_head(
                    torch.cat([combined, prior], dim=1))
                mu = F.softplus(grade_raw[:, 0:1])
                log_sigma = grade_raw[:, 1:2].clamp(-7.0, 2.0)
                loss, parts = self._masked_grade_loss(
                    mu, log_sigma, target, mask, support,
                    block_targets=grade_meta.get('block_targets'),
                    prospect=torch.sigmoid(logits_cached))
                if loss is None or not torch.isfinite(loss):
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(grade_params, 1.0)
                optimizer.step()
                value = float(loss.detach())
                history.append({'epoch': epoch + 1, 'loss': value, **parts})
                if value < best_loss - 1e-7:
                    best_loss = value
                    best_state = {key: tensor.detach().cpu().clone()
                                  for key, tensor in self.model.grade_head.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= int(patience):
                        break
            if best_state is None:
                return {'supported': False, 'reason': 'grade_training_no_finite_updates',
                        'history': history}
            self.model.grade_head.load_state_dict(best_state)
            with torch.no_grad():
                probability_after = torch.sigmoid(
                    self.model.pred_head(combined)).detach().cpu()
            if not torch.equal(probability_before, probability_after):
                raise RuntimeError('品位训练改变了冻结的概率输出')
            prediction = self._grade_prediction_from_cache(
                combined, logits_cached, prior, grade_meta)
            prediction.update({'supported': True, 'history': history,
                               'best_loss': best_loss})
            checkpoint_path = os.path.join(self.model_save_dir, 'grade_head_model.pt')
            torch.save({
                'model_state_dict': {name: value.detach().cpu()
                                     for name, value in self.model.state_dict().items()},
                'artifact_metadata': copy.deepcopy(self.artifact_metadata),
                'direction_prior': (self.model._direction_prior.detach().cpu()
                                    if hasattr(self.model, '_direction_prior') else None),
                'grade_training': {'epochs': int(n_epochs), 'patience': int(patience),
                                   'lr': float(lr), 'weight_decay': float(weight_decay),
                                   'observed_voxels': int(observed.sum()),
                                   'grade_fingerprint': grade_meta.get('grade_fingerprint'),
                                   'grade_scope': grade_meta.get('grade_scope'),
                                   'best_loss': float(best_loss), 'history': history},
            }, checkpoint_path)
            prediction['grade_checkpoint_path'] = checkpoint_path
            return prediction
        finally:
            for name, param in self.model.named_parameters():
                param.requires_grad = requires_grad[name]

    def _grade_prediction_from_cache(self, combined, logits, prior, grade_meta):
        """Build grade products from a cached frozen backbone representation."""
        with torch.no_grad():
            grade_raw = self.model.grade_head(
                torch.cat([combined, prior], dim=1))
            mu = F.softplus(grade_raw[:, 0:1])
            log_sigma = grade_raw[:, 1:2].clamp(-7.0, 2.0)
            probability = torch.sigmoid(logits)
            sigma = torch.exp(log_sigma)
            expected = probability * mu
            low = torch.clamp(mu - 1.96 * sigma, min=0.0)
            high = mu + 1.96 * sigma
        valid = (grade_meta or {}).get('valid_mask')
        if valid is None:
            # Compatibility fallback for pre-split callers only.
            valid = getattr(self, 'valid_mask', None)
        valid_mask = None if valid is None else np.asarray(
            valid.cpu() if isinstance(valid, torch.Tensor) else valid,
            dtype=bool)
        grade_support = (grade_meta or {}).get('grade_valid_mask')
        grade_support_source = 'grade_valid_mask'
        if grade_support is None:
            grade_support = (grade_meta or {}).get('grade_support_mask')
            grade_support_source = 'grade_support_mask'
        if grade_support is None:
            grade_support = (grade_meta or {}).get('grade_observed_mask')
            grade_support_source = 'grade_observed_mask'
        grade_support_mask = (None if grade_support is None else
                              np.asarray(grade_support, dtype=bool))
        output_shape = tuple(mu.shape[2:])
        output_grade_support = (np.zeros(output_shape, dtype=bool)
                                if grade_support_mask is None
                                else grade_support_mask.copy())
        if output_grade_support.shape != output_shape:
            raise ValueError('grade support mask and grade output shape mismatch')
        for name, mask_value in (
                ('valid_mask', valid_mask),
                ('inference_domain_mask', (grade_meta or {}).get(
                    'inference_domain_mask'))):
            if mask_value is None:
                continue
            mask_value = np.asarray(
                mask_value.cpu() if isinstance(mask_value, torch.Tensor)
                else mask_value, dtype=bool)
            if mask_value.shape != output_shape:
                raise ValueError(f'{name} and grade output shape mismatch')
            output_grade_support &= mask_value
        padding = (grade_meta or {}).get('padding_mask')
        if padding is not None:
            padding = np.asarray(padding, dtype=bool)
            if padding.shape != output_shape:
                raise ValueError('padding mask and grade output shape mismatch')
            output_grade_support &= ~padding

        prediction_domain = np.ones(output_shape, dtype=bool)
        for mask_name in ('inference_domain_mask', 'padding_mask'):
            mask_value = (grade_meta or {}).get(mask_name)
            if mask_value is not None:
                mask_value = np.asarray(mask_value, dtype=bool)
                if mask_value.shape != output_shape:
                    raise ValueError(f'{mask_name} and grade output shape mismatch')
                prediction_domain &= ~mask_value if mask_name == 'padding_mask' else mask_value

        def _prediction_array(value):
            array = value.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
            if not np.isfinite(array[prediction_domain]).all():
                raise RuntimeError('grade model produced NaN/Inf inside inference domain')
            return np.where(prediction_domain, array, np.nan)

        def _array(value, grade_field=False):
            arr = value.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
            if valid_mask is not None:
                arr = np.where(valid_mask, arr, np.nan)
            if grade_field:
                arr = np.where(output_grade_support, arr, np.nan)
            return arr

        return {
            'conditional_grade_pct': _array(mu, grade_field=True),
            'grade_std_pct': _array(sigma, grade_field=True),
            'grade_ci95_low_pct': _array(low, grade_field=True),
            'grade_ci95_high_pct': _array(high, grade_field=True),
            'expected_grade_pct': _array(expected, grade_field=True),
            'predicted_conditional_grade_pct': _prediction_array(mu),
            'predicted_grade_std_pct': _prediction_array(sigma),
            'predicted_grade_ci95_low_pct': _prediction_array(low),
            'predicted_grade_ci95_high_pct': _prediction_array(high),
            'predicted_expected_grade_pct': _prediction_array(expected),
            'grade_prediction_valid_mask': prediction_domain,
            'grade_prediction_extrapolated_mask': prediction_domain & ~output_grade_support,
            'grade_observed_mask': np.asarray(
                grade_meta.get('grade_observed_mask', np.zeros(output_shape, dtype=bool)), dtype=bool),
            'grade_prediction_semantics': 'model_prediction_including_unvalidated_extrapolation',
            'grade_prior': np.asarray(grade_meta['grade_prior'], dtype=np.float32),
            'grade_prior_support': np.asarray(
                grade_meta['grade_prior_support'], dtype=np.float32),
            'grade_prior_distance_m': np.asarray(
                grade_meta['grade_prior_distance_m'], dtype=np.float32),
            'grade_valid_mask': output_grade_support,
            'grade_scope': grade_meta.get('grade_scope'),
            'grade_support_source': grade_support_source,
            'grade_semantics': 'support_only_observed_assay',
            'authoritative_for_single_orebody': False,
        }

    def predict_grade_grid(self, geo_features, grade_meta):
        geo = torch.as_tensor(geo_features, dtype=torch.float32,
                              device=self.device).unsqueeze(0)
        prior = self._grade_prior_tensor(grade_meta, self.device)
        spatial = (self.spatial_coords.to(self.device)
                   if self.spatial_coords is not None
                   else geo.new_zeros(1, 3))
        self.model.eval()
        with torch.no_grad():
            combined, _ = self.model.encode_combined(
                geo, spatial_coords=spatial)
            logits = self.model.pred_head(combined)
        return self._grade_prediction_from_cache(
            combined, logits, prior, grade_meta)

    @torch.no_grad()
    def predict_voxel_semantics(self, geo_features, lithology_keys=None):
        """Predict probability and three-class lithology logits from one backbone pass."""
        geo = torch.as_tensor(
            geo_features, dtype=torch.float32, device=self.device).unsqueeze(0)
        spatial = (self.spatial_coords.to(self.device)
                   if self.spatial_coords is not None
                   else geo.new_zeros(1, 3))
        self.model.eval()
        combined, _ = self.model.encode_combined(
            geo, spatial_coords=spatial)
        logits = self.model.pred_head(combined)
        probability = torch.sigmoid(logits).squeeze(0).squeeze(0)
        if (getattr(self, 'fixed_lithology_prior', False) and
                self.conservation_module is not None):
            # In frozen-prior mode do not expose the frozen head as a learned
            # spatial prediction. Broadcast the fixed 2-D prior along Z.
            fixed_2d = []
            for key in self.conservation_module.lithology_keys:
                target = getattr(self.conservation_module,
                                 f'p_target_{key}', None)
                if target is None:
                    fixed_2d = []
                    break
                fixed_2d.append(torch.as_tensor(
                    target, dtype=combined.dtype, device=combined.device))
            if fixed_2d:
                fixed_stack = torch.stack(fixed_2d, dim=0)
                fixed_stack = fixed_stack / fixed_stack.sum(
                    dim=0, keepdim=True).clamp(min=1e-8)
                lith_prob = fixed_stack.unsqueeze(1).expand(
                    -1, combined.shape[2], -1, -1)
                lithology_source = 'fixed_lithology_prior'
            else:
                prop_logits = self.model.proportion_head(combined)
                lith_prob = torch.softmax(prop_logits, dim=1).squeeze(0)
                lithology_source = 'frozen_proportion_head_legacy_fallback'
        else:
            prop_logits = self.model.proportion_head(combined)
            lith_prob = torch.softmax(prop_logits, dim=1).squeeze(0)
            lithology_source = 'proportion_head'
        if lith_prob.shape[-3:] != probability.shape[-3:]:
            raise RuntimeError('岩性比例先验 shape 与矿化概率网格不一致')
        if lithology_keys is None:
            lithology_keys = (list(self.conservation_module.lithology_keys)
                              if self.conservation_module is not None
                              else ['mudstone', 'siltstone', 'sandstone'])
        else:
            lithology_keys = [str(key) for key in lithology_keys]
        if len(lithology_keys) != int(lith_prob.shape[0]):
            raise RuntimeError(
                f'岩性键数量 {len(lithology_keys)} 与比例通道数量 '
                f'{int(lith_prob.shape[0])} 不一致')
        if not lithology_keys or len(set(lithology_keys)) != len(lithology_keys):
            raise ValueError('lithology_keys 必须是非空且不重复的列表')
        return {
            'probability_raw': probability.cpu().numpy().astype(np.float32),
            'lithology_probabilities': lith_prob.cpu().numpy().astype(np.float32),
            'lithology_keys': list(lithology_keys),
            'lithology_source': lithology_source,
            'fixed_lithology_prior': bool(getattr(
                self, 'fixed_lithology_prior', False)),
        }

    @staticmethod
    def _coerce_torch_rng_state(value):
        """Return a valid CPU ByteTensor RNG state or None."""
        if value is None:
            return None
        try:
            state = torch.as_tensor(value, dtype=torch.uint8).detach().cpu()
            if state.ndim != 1 or state.numel() == 0:
                return None
            return state.contiguous()
        except (TypeError, ValueError, RuntimeError):
            return None

    def load_last_model(self, expected_voxel_fingerprint=None):
        """Restore the latest same-architecture training state for explicit resume."""
        path = os.path.join(self.model_save_dir, 'last_model_voxel.pt')
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        metadata = ckpt.get('artifact_metadata', {})
        if (expected_voxel_fingerprint is not None and
                metadata.get('voxel_fingerprint') != expected_voxel_fingerprint):
            raise ValueError('last checkpoint fingerprint 与当前网格配置不一致')
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        checkpoint_version = int(ckpt.get('voxel_checkpoint_format_version', 0))
        if checkpoint_version < 4 or ckpt.get('criterion_state_dict') is None:
            raise ValueError(
                '旧体素 checkpoint 缺少 AdaptiveFocalLoss 状态，不能精确续训')
        self.criterion.load_state_dict(ckpt['criterion_state_dict'])
        cls_criterion = (self.criterion.cls_loss
                         if self.use_conservation_loss else self.criterion)
        runtime = ckpt.get('criterion_runtime_state') or {}
        if isinstance(cls_criterion, AdaptiveFocalLoss):
            cls_criterion._step_count.fill_(int(
                runtime.get('adaptive_focal_step_count',
                            cls_criterion._step_count.item())))
        self._training_strategy = dict(ckpt.get('training_strategy') or {})
        if self.scheduler is not None and ckpt.get('scheduler_state_dict') is not None:
            self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        if (ckpt.get('artifact_metadata') or {}).get('training_numerics', {}).get('fp32_training'):
            self.scaler = None
        if self.scaler is not None and ckpt.get('scaler_state_dict') is not None:
            self.scaler.load_state_dict(ckpt['scaler_state_dict'])
        self.best_epoch = int(ckpt.get('best_epoch', 0))
        self.best_val_loss = float(ckpt.get('best_val_loss', float('inf')))
        self.best_val_auc = float(ckpt.get('best_val_auc', 0.0))
        self.best_val_average_precision = float(
            ckpt.get('best_val_average_precision', float('-inf')))
        self.best_val_mcc = float(ckpt.get('best_val_mcc', float('-inf')))
        self._checkpoint_selection_uses_ap = bool(
            ckpt.get('_checkpoint_selection_uses_ap', False))
        self.validation_support = ckpt.get('validation_support')
        self.no_improve_epochs = int(ckpt.get('no_improve_epochs', 0))
        self.train_losses = list(ckpt.get('train_losses', []))
        self.val_losses = list(ckpt.get('val_losses', []))
        if ckpt.get('numpy_rng_state') is not None:
            try:
                np.random.set_state(ckpt['numpy_rng_state'])
            except (TypeError, ValueError):
                warnings.warn(
                    'Skipping invalid numpy RNG state in voxel checkpoint',
                    RuntimeWarning)
        torch_rng_state = self._coerce_torch_rng_state(
            ckpt.get('torch_rng_state'))
        if torch_rng_state is not None:
            try:
                torch.set_rng_state(torch_rng_state)
            except (TypeError, ValueError, RuntimeError):
                warnings.warn(
                    'Skipping invalid torch RNG state in voxel checkpoint',
                    RuntimeWarning)
        elif ckpt.get('torch_rng_state') is not None:
            warnings.warn(
                'Skipping invalid torch RNG state in voxel checkpoint',
                RuntimeWarning)
        if torch.cuda.is_available() and ckpt.get('cuda_rng_state_all') is not None:
            cuda_states = []
            for value in ckpt['cuda_rng_state_all']:
                state = self._coerce_torch_rng_state(value)
                if state is None:
                    cuda_states = []
                    break
                cuda_states.append(state)
            if cuda_states:
                try:
                    torch.cuda.set_rng_state_all(cuda_states)
                except (TypeError, ValueError, RuntimeError):
                    warnings.warn(
                        'Skipping invalid CUDA RNG state in voxel checkpoint',
                        RuntimeWarning)
        return int(ckpt['epoch'])

    def load_best_model(self, expected_voxel_fingerprint=None,
                        allow_legacy=False):
        ckpt = torch.load(os.path.join(self.model_save_dir, 'best_model_voxel.pt'),
                         map_location=self.device, weights_only=False)
        metadata = ckpt.get('artifact_metadata', {})
        actual_fingerprint = metadata.get('voxel_fingerprint')
        if expected_voxel_fingerprint is not None:
            if actual_fingerprint is None and not allow_legacy:
                raise ValueError('旧体素 checkpoint 缺少 voxel fingerprint')
            if (actual_fingerprint is not None and
                    actual_fingerprint != expected_voxel_fingerprint):
                raise ValueError('体素 checkpoint fingerprint 与当前网格配置不一致')
        try:
            incompatible = self.model.load_state_dict(ckpt['model_state_dict'], strict=False)
            allowed_missing = [key for key in incompatible.missing_keys
                               if (key.startswith('grade_head.') or
                                   key.startswith('redox_class_head.'))]
            real_missing = [key for key in incompatible.missing_keys
                            if key not in allowed_missing]
            if real_missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    f'checkpoint不兼容: missing={real_missing}, '
                    f'unexpected={incompatible.unexpected_keys}')
            if allowed_missing:
                missing_heads = sorted({key.split('.', 1)[0] for key in allowed_missing})
                print(f"  [voxel] 旧checkpoint缺少 {missing_heads}，已保留新初始化预测头")
        except RuntimeError:
            state = ckpt['model_state_dict']
            filtered = {k: v for k, v in state.items() if not k.startswith('var_head.')}
            if len(filtered) == len(state):
                raise
            incompatible = self.model.load_state_dict(filtered, strict=False)
            unexpected = [k for k in incompatible.unexpected_keys if not k.startswith('var_head.')]
            if incompatible.missing_keys or unexpected:
                raise
            print("  [voxel] 旧checkpoint含 var_head.*，已按学生化模块删除兼容加载")
        if (ckpt.get('artifact_metadata') or {}).get('training_numerics', {}).get('fp32_training'):
            self.scaler = None
        if self.scaler is not None and ckpt.get('scaler_state_dict') is not None:
            self.scaler.load_state_dict(ckpt['scaler_state_dict'])
        if int(ckpt.get('voxel_checkpoint_format_version', 0)) >= 4:
            if ckpt.get('criterion_state_dict') is not None:
                self.criterion.load_state_dict(ckpt['criterion_state_dict'])
            cls_criterion = (self.criterion.cls_loss
                             if self.use_conservation_loss else self.criterion)
            runtime = ckpt.get('criterion_runtime_state') or {}
            if isinstance(cls_criterion, AdaptiveFocalLoss):
                cls_criterion._step_count.fill_(int(
                    runtime.get('adaptive_focal_step_count',
                                cls_criterion._step_count.item())))
            self._training_strategy = dict(ckpt.get('training_strategy') or {})
        elif not allow_legacy:
            raise ValueError(
                '旧体素 checkpoint 缺少 AdaptiveFocalLoss 状态；仅允许显式 legacy 推理')
        else:
            print('  [voxel] legacy checkpoint仅恢复模型权重，未恢复动态损失状态')
        return ckpt

    def _inference_spatial_context(self, voxel_meta, shape, starts, tile_shape):
        meta = voxel_meta or {}
        coords = [meta.get(name) for name in ('x_coords', 'y_coords', 'z_coords')]
        if not all(value is not None for value in coords):
            if self.spatial_coords is not None:
                return self.spatial_coords.detach().cpu().float()
            return torch.zeros((1, 3), dtype=torch.float32)
        raw_shape = meta.get('raw_shape')
        if raw_shape is not None:
            raw_depth, raw_height, raw_width = map(int, raw_shape)
            coords = (coords[0][:raw_width], coords[1][:raw_height],
                      coords[2][:raw_depth])
        x_coords, y_coords, z_coords = [np.asarray(value, dtype=np.float64)
                                        for value in coords]
        d0, h0, w0 = starts
        td, th, tw = tile_shape
        ix = min(w0 + (tw - 1) / 2.0, len(x_coords) - 1)
        iy = min(h0 + (th - 1) / 2.0, len(y_coords) - 1)
        iz = min(d0 + (td - 1) / 2.0, len(z_coords) - 1)
        center = np.array([
            (x_coords[0] + x_coords[-1]) / 2.0,
            (y_coords[0] + y_coords[-1]) / 2.0,
            (z_coords[0] + z_coords[-1]) / 2.0,
        ])
        norm = np.maximum(np.array([
            abs(x_coords[-1] - x_coords[0]) / 2.0,
            abs(y_coords[-1] - y_coords[0]) / 2.0,
            abs(z_coords[-1] - z_coords[0]) / 2.0,
        ]), 1.0)
        tile_center = np.array([
            np.interp(ix, np.arange(len(x_coords)), x_coords),
            np.interp(iy, np.arange(len(y_coords)), y_coords),
            np.interp(iz, np.arange(len(z_coords)), z_coords),
        ])
        return torch.as_tensor(((tile_center - center) / norm)[None, :],
                               dtype=torch.float32)

    @staticmethod
    def _tile_starts(length, tile, stride):
        if length <= tile:
            return [0]
        starts = list(range(0, length - tile + 1, stride))
        last = length - tile
        if starts[-1] != last:
            starts.append(last)
        return starts

    @torch.no_grad()
    def _predict_grid_tiled(self, geo_grid, voxel_meta=None,
                            return_thickness=False):
        geo_tensor = torch.as_tensor(
            geo_grid, dtype=torch.float32, device=self.device).unsqueeze(0)
        if not torch.isfinite(geo_tensor).all():
            bad_channels = torch.where(
                ~torch.isfinite(geo_tensor).flatten(2).all(dim=2)[0])[0].tolist()
            raise ValueError(
                f'voxel inference input contains NaN/Inf in channels {bad_channels}; '
                'check validation feature construction, not classification labels')
        _, _, depth, height, width = geo_tensor.shape
        tile_size = getattr(self, 'inference_tile_size', None)
        if tile_size is None or voxel_meta is None:
            tile_size = (depth, height, width)
        tile_size = tuple(min(int(size), actual) for size, actual in zip(
            tile_size, (depth, height, width)))
        overlap = getattr(self, 'inference_tile_overlap', None)
        if overlap is None:
            overlap = tuple(max(size // 2, 0) for size in tile_size)
        overlap = tuple(int(value) for value in overlap)
        if (len(tile_size) != 3 or len(overlap) != 3 or
                any(size <= 0 for size in tile_size) or
                any(shared < 0 or shared >= size
                    for shared, size in zip(overlap, tile_size))):
            raise ValueError('inference tile size/overlap must be valid 3-tuples')
        stride = tuple(max(size - int(shared), 1)
                       for size, shared in zip(tile_size, overlap))
        starts = [self._tile_starts(length, tile, step) for length, tile, step in
                  zip((depth, height, width), tile_size, stride)]
        if return_thickness:
            fraction_sum = torch.zeros((1, 1, depth, height, width), device=self.device)
            thickness_sum = torch.zeros_like(fraction_sum)
        else:
            probability_sum = torch.zeros((1, 1, depth, height, width), device=self.device)
        counts = torch.zeros((1, 1, depth, height, width), device=self.device)
        use_amp = self.scaler is not None
        fp32_retries = 0
        for d0 in starts[0]:
            for h0 in starts[1]:
                for w0 in starts[2]:
                    d1, h1 = d0 + tile_size[0], h0 + tile_size[1]
                    w1 = w0 + tile_size[2]
                    tile = geo_tensor[:, :, d0:d1, h0:h1, w0:w1]
                    sc = self._inference_spatial_context(
                        voxel_meta, tile.shape, (d0, h0, w0), tile.shape[-3:]
                    ).to(self.device)
                    if not torch.isfinite(sc).all():
                        raise ValueError('voxel inference spatial context contains NaN/Inf')
                    with torch.cuda.amp.autocast() if use_amp else nullcontext():
                        if return_thickness:
                            outputs = self.model(
                                tile, spatial_coords=sc, return_logits=True,
                                return_mineralized_thickness=True,
                                thickness_dz=float((voxel_meta or {}).get(
                                    'spacing', (1.0, 1.0, 1.0))[2]))
                            logits, (fraction, thickness_m) = outputs
                            tile_outputs = (fraction, thickness_m)
                        else:
                            tile_outputs = (self.model(tile, spatial_coords=sc),)
                    if not all(torch.isfinite(value).all() for value in tile_outputs) and use_amp:
                        fp32_retries += 1
                        if fp32_retries == 1:
                            print('  [WARN] voxel inference produced NaN/Inf under AMP; '
                                  'retrying affected tiles in FP32, preserving all validation samples')
                        with torch.autocast(device_type=self.device.type, enabled=False):
                            if return_thickness:
                                _, (fraction, thickness_m) = self.model(
                                    tile.float(), spatial_coords=sc.float(), return_logits=True,
                                    return_mineralized_thickness=True,
                                    thickness_dz=float((voxel_meta or {}).get(
                                        'spacing', (1.0, 1.0, 1.0))[2]))
                                tile_outputs = (fraction, thickness_m)
                            else:
                                tile_outputs = (self.model(tile.float(), spatial_coords=sc.float()),)
                    if not all(torch.isfinite(value).all() for value in tile_outputs):
                        raise RuntimeError(
                            'voxel inference output contains NaN/Inf in FP32 '
                            f'at tile={(d0, h0, w0)}; check model parameters, buffers and features')
                    if return_thickness:
                        fraction_sum[:, :, d0:d1, h0:h1, w0:w1] += tile_outputs[0].float()
                        thickness_sum[:, :, d0:d1, h0:h1, w0:w1] += tile_outputs[1].float()
                    else:
                        probability_sum[:, :, d0:d1, h0:h1, w0:w1] += tile_outputs[0].float()
                    counts[:, :, d0:d1, h0:h1, w0:w1] += 1.0
        self.last_inference_numerics = {
            'amp_enabled': bool(use_amp), 'fp32_retried_tiles': int(fp32_retries),
            'nonfinite_output_policy': 'retry_fp32_then_fail_not_impute_or_drop',
        }
        if return_thickness:
            return (fraction_sum / counts).squeeze(0).squeeze(0), (
                thickness_sum / counts).squeeze(0).squeeze(0)
        return (probability_sum / counts).squeeze(0).squeeze(0)

    @torch.no_grad()
    def predict_grid(self, geo_grid, batch_size=1, voxel_meta=None,
                     spatial_coords=None):
        """
        Predict prospectivity for a large 3D geological grid.
        Supports tiled prediction for grids larger than GPU memory.

        Args:
            geo_grid: (C, D, H, W) np.ndarray
            batch_size: tiles per batch (unused for single grid)

        Returns:
            prospectivity: (D, H, W) np.ndarray
        """
        self.model.eval()
        if spatial_coords is not None:
            self.spatial_coords = spatial_coords
        return self._predict_grid_tiled(geo_grid, voxel_meta=voxel_meta).cpu().numpy()

    @torch.no_grad()
    def predict_mineralized_thickness_grid(self, geo_grid, voxel_meta=None,
                                           spatial_coords=None):
        """Return independent occupancy-fraction and physical-thickness grids."""
        self.model.eval()
        if spatial_coords is not None:
            self.spatial_coords = spatial_coords
        fraction, thickness_m = self._predict_grid_tiled(
            geo_grid, voxel_meta=voxel_meta, return_thickness=True)
        fraction = fraction.cpu().numpy().astype(np.float32)
        thickness_m = thickness_m.cpu().numpy().astype(np.float32)
        spacing = (voxel_meta or {}).get('spacing', (1.0, 1.0, 1.0))
        dz = float(spacing[2])
        result = {
            'predicted_mineralized_occupancy_fraction': np.clip(fraction, 0.0, 1.0),
            'predicted_mineralized_thickness_m': np.maximum(thickness_m, 0.0),
            'voxel_dz_m': dz,
            'prediction_semantics': 'sigmoid_fraction_times_voxel_dz',
        }
        valid = (voxel_meta or {}).get('valid_mask')
        if valid is not None and np.asarray(valid).shape == fraction.shape:
            result['valid_mask'] = np.asarray(valid, dtype=bool)
        thickness_eval = (voxel_meta or {}).get('thickness_eval') or {}
        observed = thickness_eval.get('interval_observation_mask')
        if observed is not None and np.asarray(observed).shape == fraction.shape:
            result['interval_observation_mask'] = np.asarray(observed, dtype=bool)
        return result

OPTIMIZER_SCHEDULER_COMBOS = [
    # (optimizer, scheduler, scheduler_params) — 适配 40 epoch
    ('Adam',    'Reduce',            None),
    ('Adam',    'Cosine',            {'scheduler_T_max': 40, 'scheduler_eta_min': 1e-6}),
    ('Adam',    'CosineWarmRestarts', {'scheduler_T_0': 20, 'scheduler_T_mult': 2, 'scheduler_eta_min': 1e-6}),
    ('Adam',    'Step',              {'step_size': 12, 'scheduler_gamma': 0.5}),
    ('AdamW',   'Reduce',            None),
    ('AdamW',   'Cosine',            {'scheduler_T_max': 40, 'scheduler_eta_min': 1e-6}),
    ('AdamW',   'CosineWarmRestarts', {'scheduler_T_0': 20, 'scheduler_T_mult': 2, 'scheduler_eta_min': 1e-6}),
    ('SGD',     'Reduce',            None),
    ('SGD',     'MultiStep',         {'scheduler_milestones': [15, 30], 'scheduler_gamma': 0.5}),
    ('SGD',     'Cosine',            {'scheduler_T_max': 40, 'scheduler_eta_min': 1e-6}),
    ('RMSprop', 'Reduce',            None),
    ('RMSprop', 'Step',              {'step_size': 12, 'scheduler_gamma': 0.5}),
    ('Adagrad', 'None',              None),
    ('Adadelta','None',              None),
]


def compare_optimizers_schedulers(
        train_loader, val_loader, test_loader,
        model_class, model_kwargs,
        combos=None,
        n_epochs=30, early_stop=15,
        device=None, log_dir='./training_logs',
        mode='binary', aniso_enabled=False):
    """
    对比不同优化器+调度器组合的训练效果, 选出最佳模型。
    训练日志导出至以结束时间命名的 .txt 文件。

    参数:
      train_loader, val_loader, test_loader: DataLoader
      model_class: GeologicalGNNWR 或 ACAWLR_Tabular 等模型类
      model_kwargs: dict, 传递给 model_class 的参数
      combos: list of (optimizer, scheduler, scheduler_params) 或 None (默认)
      n_epochs: 每种组合的训练轮数
      early_stop: 早停轮数
      device: torch.device
      log_dir: 日志输出目录
      mode: 'binary' 或 'regression' (厚度预测)
      aniso_enabled: True 时使用 ASPNN 增强数据集格式

    返回:
      best_result: dict {optimizer, scheduler, model, trainer, metrics, log_file}
      all_results: list of dict
    """
    import datetime

    if combos is None:
        combos = OPTIMIZER_SCHEDULER_COMBOS

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # v0.9.1: 根据数据集格式确定标签索引
    # TabularProspectDataset → (x, spatial, y, id): y at index 2
    # AugmentedTabularDataset → (x, spatial, aniso, y): y at index 3
    y_index = (5 if len(train_dataset[0]) == 6 else 3) if aniso_enabled else 2

    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    master_log = os.path.join(log_dir, f'comparison_master_{timestamp}.txt')

    all_results = []
    best_score = -1 if mode == 'binary' else float('inf')
    best_result = None

    metric_header = (f"{'AP':>8} {'AUC':>8} {'F1':>8} {'Prec':>8} {'Recall':>8}"
                     if mode == 'binary'
                     else f"{'RMSE':>8} {'R2':>8} {'MAE':>8}")

    print(f"  优化器+调度器对比 ({len(combos)} 种组合, mode={mode})")
    print(f"  训练轮数: {n_epochs}, 早停: {early_stop}")
    print(f"  日志目录: {log_dir}/")

    with open(master_log, 'w', encoding='utf-8') as master_f:
        master_f.write(f"ACAWLR 优化器+调度器对比报告 (mode={mode})\n")
        master_f.write(f"训练开始: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        master_f.write(f"组合数: {len(combos)}, 每组合 {n_epochs} epochs, 早停 {early_stop}\n")
        master_f.write(f"{'='*70}\n\n")
        master_f.write(f"{'#':>3} {'优化器':>10} {'调度器':>18} "
                       f"{metric_header} {'BestEp':>7} {'时间':>8}\n")
        master_f.write(f"{'-'*90}\n")

        for idx, (opt_name, sch_name, sch_params) in enumerate(combos):
            combo_label = f"{opt_name}+{sch_name}"
            print(f"\n[{idx+1}/{len(combos)}] {combo_label}")

            # 创建模型 (复制 dict, 避免污染传入的 model_kwargs)
            _kwargs = dict(model_kwargs)
            if 'mode' not in _kwargs:
                _kwargs['mode'] = mode
            # 释放上轮 GPU 缓存
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            model = model_class(**_kwargs)
            model.to(device)

            # 创建训练器 (v0.9.1: aniso_enabled 支持)
            trainer = ACAWLR_TabularTrainer(
                model, device=device,
                optimizer=opt_name, lr=1e-3, weight_decay=1e-4,
                scheduler=sch_name if sch_name != 'None' else None,
                scheduler_params=sch_params,
                model_save_dir=f'{log_dir}/checkpoints/{combo_label}',
                log_dir=f'{log_dir}/tensorboard/{combo_label}',
                use_class_weights=(mode == 'binary'),
                mode=mode,
                aniso_enabled=aniso_enabled)

            # 处理类别不平衡 (仅 binary 模式)
            if mode == 'binary':
                try:
                    all_y = []
                    for batch in train_loader:
                        all_y.append(batch[y_index].cpu().numpy())
                    y_data = np.concatenate(all_y)
                    n_pos = y_data.sum()
                    n_neg = len(y_data) - n_pos
                    if n_pos > 0 and n_neg > 0:
                        pos_weight = n_neg / n_pos
                        trainer.criterion = nn.BCEWithLogitsLoss(
                            pos_weight=torch.tensor([pos_weight]).to(device))
                except Exception:
                    pass

            # 训练
            t_start = datetime.datetime.now()
            try:
                history = trainer.train(
                    train_loader, val_loader,
                    n_epochs=n_epochs, early_stop_patience=early_stop,
                    print_freq=10)
                trainer.load_best_model()
            except Exception as e:
                print(f"  训练失败: {e}")
                continue

            t_end = datetime.datetime.now()
            duration = (t_end - t_start).total_seconds()

            # ── 评估: 仅用验证集选最佳 (测试集只在最后跑一次) ──
            val_preds = trainer.predict(val_loader)
            all_val_y = []
            for batch in val_loader:
                all_val_y.append(batch[y_index].cpu().numpy())
            val_y = np.concatenate(all_val_y)
            val_metrics = ProspectMetrics(val_y, val_preds, mode=mode)

            # 阈值校准 (验证集上找最优阈值)
            if mode == 'binary':
                trainer.calibrate_threshold(val_loader, metrics='f1')

            # 导出日志
            log_file = os.path.join(
                log_dir, f'training_{combo_label}_{timestamp}.txt')
            trainer.export_training_log(log_file)

            result = {
                'idx': idx + 1,
                'optimizer': opt_name,
                'scheduler': sch_name,
                'model': model,
                'trainer': trainer,
                'metrics': val_metrics,
                'log_file': log_file,
                'duration_sec': duration,
                'best_epoch': trainer.best_epoch + 1,
                'selection_metric': ('validation_AP' if mode == 'binary'
                                     else 'validation_RMSE'),
            }
            all_results.append(result)

            # 主日志记录
            if mode == 'regression':
                line = (f"{idx+1:>3} {opt_name:>10} {sch_name:>18} "
                        f"{val_metrics.rmse:>8.4f} {val_metrics.r2:>8.4f} "
                        f"{val_metrics.mae:>8.4f} "
                        f"{trainer.best_epoch+1:>7} {duration:>7.0f}s")
                master_f.write(line + '\n')
                print(f"  Val RMSE={val_metrics.rmse:.4f} R2={val_metrics.r2:.4f} "
                      f"MAE={val_metrics.mae:.4f} 最佳Epoch={trainer.best_epoch+1}")
                if val_metrics.rmse < best_score:
                    best_score = val_metrics.rmse
                    best_result = result
            else:
                val_ap = float(val_metrics.interval_pr_auc_ap)
                line = (f"{idx+1:>3} {opt_name:>10} {sch_name:>18} "
                        f"{val_ap:>8.4f} {val_metrics.auc:>8.4f} "
                        f"{val_metrics.f1:>8.4f} {val_metrics.precision:>8.4f} "
                        f"{val_metrics.recall:>8.4f} "
                        f"{trainer.best_epoch+1:>7} {duration:>7.0f}s")
                master_f.write(line + '\n')
                print(f"  Val AP={val_ap:.4f} AUC={val_metrics.auc:.4f} "
                      f"F1={val_metrics.f1:.4f} 最佳Epoch={trainer.best_epoch+1} "
                      f"耗时={duration:.0f}s")
                if np.isfinite(val_ap) and val_ap > best_score:
                    best_score = val_ap
                    best_result = result

        # ── 最终: 仅对最佳组合在测试集上评估一次 ──
        test_metrics = None
        if best_result is not None:
            best_trainer = best_result['trainer']
            best_trainer.load_best_model()
            if len(test_loader.dataset) == 0:
                print("\n  [最终测试] 测试集为空, 跳过测试集评估")
            else:
                test_preds = best_trainer.predict(test_loader)
                all_test_y = []
                for batch in test_loader:
                    all_test_y.append(batch[y_index].cpu().numpy())
                test_y = np.concatenate(all_test_y)
                test_metrics = ProspectMetrics(test_y, test_preds, mode=mode)
                best_result['test_metrics'] = test_metrics
                best_result['_best_threshold'] = getattr(best_trainer, '_best_threshold', 0.5)
                print(f"\n  [最终测试] {best_result['optimizer']}+{best_result['scheduler']}: "
                      f"{test_metrics.summary()} (阈值={best_result['_best_threshold']:.3f})")

        # 最终报告
        master_f.write(f"\n{'='*70}\n")
        if best_result:
            master_f.write(f"最佳组合: {best_result['optimizer']} + "
                           f"{best_result['scheduler']}\n")
            m = best_result['metrics']
            if mode == 'regression':
                master_f.write(f"Val RMSE={m.rmse:.4f} R2={m.r2:.4f} "
                               f"MAE={m.mae:.4f}\n")
            else:
                master_f.write(
                    f"Selection metric=validation_AP "
                    f"Val AP={m.interval_pr_auc_ap:.4f} AUC={m.auc:.4f} "
                    f"Brier={m.brier:.4f} F1={m.f1:.4f} "
                    f"Precision={m.precision:.4f} Recall={m.recall:.4f}\n")
            if test_metrics:
                tm = test_metrics
                if mode == 'regression':
                    master_f.write(f"Test RMSE={tm.rmse:.4f} R2={tm.r2:.4f} "
                                   f"MAE={tm.mae:.4f}\n")
                else:
                    master_f.write(
                        f"Test AP={tm.interval_pr_auc_ap:.4f} AUC={tm.auc:.4f} "
                        f"Brier={tm.brier:.4f} F1={tm.f1:.4f} "
                        f"Precision={tm.precision:.4f} Recall={tm.recall:.4f} "
                        f"(阈值={best_result['_best_threshold']:.3f}, source=validation)\n")
        master_f.write(f"训练结束: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 打印排序结果
    sort_key = ((lambda r: r['metrics'].rmse) if mode == 'regression'
                else (lambda r: r['metrics'].interval_pr_auc_ap))
    sort_reverse = (mode != 'regression')
    all_results.sort(key=sort_key, reverse=sort_reverse)
    metric_label = 'RMSE' if mode == 'regression' else 'validation AP'
    print(f"  对比结果 (按 {metric_label} 排序)")
    if mode == 'regression':
        print(f"{'Rank':>4} {'优化器':>10} {'调度器':>18} "
              f"{'RMSE':>8} {'R2':>8} {'MAE':>8} {'耗时':>8}")
    else:
        print(f"{'Rank':>4} {'优化器':>10} {'调度器':>18} "
              f"{'AP':>8} {'AUC':>8} {'F1':>8} {'耗时':>8}")
    print()
    for rank, r in enumerate(all_results):
        marker = ' <-- 最佳' if rank == 0 else ''
        m = r['metrics']
        if mode == 'regression':
            print(f"{rank+1:>4} {r['optimizer']:>10} {r['scheduler']:>18} "
                  f"{m.rmse:>8.4f} {m.r2:>8.4f} "
                  f"{m.mae:>8.4f} {r['duration_sec']:>7.0f}s{marker}")
        else:
            print(f"{rank+1:>4} {r['optimizer']:>10} {r['scheduler']:>18} "
                  f"{m.interval_pr_auc_ap:>8.4f} {m.auc:>8.4f} "
                  f"{m.f1:>8.4f} {r['duration_sec']:>7.0f}s{marker}")

    print(f"\n  主日志: {master_log}")
    if best_result:
        m = best_result['metrics']
        if mode == 'regression':
            print(f"  最佳模型: {best_result['optimizer']} + {best_result['scheduler']} "
                  f"(RMSE={m.rmse:.4f})")
        else:
            print(f"  最佳模型: {best_result['optimizer']} + {best_result['scheduler']} "
                  f"(validation AP={m.interval_pr_auc_ap:.4f}, AUC={m.auc:.4f})")

    # ── 导出对比结果到 Excel ──
    try:
        import pandas as pd
        excel_path = os.path.join(log_dir, f'comparison_results_{timestamp}.xlsx')
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # 对比结果表
            comp_data = []
            for rank, r in enumerate(all_results):
                m = r['metrics']
                entry = {
                    'Rank': rank + 1,
                    '优化器': r['optimizer'],
                    '调度器': r['scheduler'],
                    '最佳Epoch': r['best_epoch'],
                    '耗时_秒': r['duration_sec'],
                }
                if mode == 'regression':
                    entry['RMSE'] = m.rmse
                    entry['R2'] = m.r2
                    entry['MAE'] = m.mae
                else:
                    entry['SelectionMetric'] = 'validation_AP'
                    entry['AP'] = m.interval_pr_auc_ap
                    entry['AUC'] = m.auc
                    entry['Brier'] = m.brier
                    entry['F1'] = m.f1
                    entry['Precision'] = m.precision
                    entry['Recall'] = m.recall
                comp_data.append(entry)
            comp_df = pd.DataFrame(comp_data)
            comp_df.to_excel(writer, sheet_name='对比结果', index=False)

            # 最佳模型信息
            if best_result:
                bm = best_result['metrics']
                best_info = {
                    '最佳优化器': [best_result['optimizer']],
                    '最佳调度器': [best_result['scheduler']],
                    '最佳Epoch': [best_result['best_epoch']],
                    '训练耗时_秒': [best_result['duration_sec']],
                }
                if mode == 'regression':
                    best_info['RMSE'] = [bm.rmse]
                    best_info['R2'] = [bm.r2]
                    best_info['MAE'] = [bm.mae]
                else:
                    best_info['SelectionMetric'] = ['validation_AP']
                    best_info['AP'] = [bm.interval_pr_auc_ap]
                    best_info['AUC'] = [bm.auc]
                    best_info['Brier'] = [bm.brier]
                    best_info['F1'] = [bm.f1]
                    best_info['Precision'] = [bm.precision]
                    best_info['Recall'] = [bm.recall]
                pd.DataFrame(best_info).to_excel(writer, sheet_name='最佳模型', index=False)
        print(f"  对比结果已导出到 Excel: {excel_path}")
    except Exception as e:
        print(f"  Excel 导出失败 (可忽略): {e}")

    return best_result, all_results
