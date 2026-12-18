#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
量化准确性可视化模块

生成以下评估图表：
  - ROC 曲线 + AUC
  - Precision-Recall 曲线 (适合不平衡数据)
  - 混淆矩阵热力图 + 最佳阈值自动计算
  - 预测概率分布直方图 (正/负样本分别, top 20% 分析)
  - 阈值-性能分析
  - Reliability Diagram (可靠性图 / 校准曲线)
  - Probability Calibration (Platt / Isotonic 概率校准)
  - Spatial Performance Decomposition (分矿区/分空间区域性能分解)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, f1_score
)
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
import os

from ..cli_logging import vprint
from .threshold_reporting import threshold_scan, binary_plot_samples



def _add_equal_colorbar(fig, mappable, ax, width='3%', pad=0.05):
    """添加与 axes 等高的色标带."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    try:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size=width, pad=pad)
        return fig.colorbar(mappable, cax=cax)
    except Exception:
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + pad, pos.y0, 0.02, pos.height])
        return fig.colorbar(mappable, cax=cax)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_roc_pr_curve(y_true, y_pred, save_dir='./figures', prefix='',
                      metric_y_true=None, metric_y_pred=None):
    """
    ROC 曲线 + Precision-Recall 曲线 (并排).

    ``y_true``/``y_pred`` 控制曲线绘制；可选的 ``metric_*`` 用于在曲线
    下采样时保持图中 AUC/AP 标签与全量评价报告一致。

    参数:
      y_true: (N,) 真实标签 0/1
      y_pred: (N,) 预测概率
      save_dir: 保存目录
      prefix: 文件名前缀
      metric_y_true: (M,) 可选, 计算标签数值的全量真实标签
      metric_y_pred: (M,) 可选, 计算标签数值的全量预测概率
    """
    os.makedirs(save_dir, exist_ok=True)

    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    metric_y_true = y_true if metric_y_true is None else np.asarray(
        metric_y_true).flatten()
    metric_y_pred = y_pred if metric_y_pred is None else np.asarray(
        metric_y_pred).flatten()
    if len(y_true) != len(y_pred):
        raise ValueError('plot_roc_pr_curve: plotting arrays must have equal length')
    if len(metric_y_true) != len(metric_y_pred):
        raise ValueError('plot_roc_pr_curve: metric arrays must have equal length')
    if len(y_true) == 0 or len(metric_y_true) == 0:
        raise ValueError('plot_roc_pr_curve: arrays must not be empty')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ── ROC 曲线 ──
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    try:
        roc_auc = auc(*roc_curve(metric_y_true, metric_y_pred)[:2])
    except ValueError:
        roc_auc = float('nan')
    axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'ACAWLR (AUC = {roc_auc:.4f})')
    axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
    axes[0].set_xlabel('False Positive Rate', fontsize=12)
    axes[0].set_ylabel('True Positive Rate', fontsize=12)
    axes[0].set_title('ROC Curve', fontsize=14)
    axes[0].legend(loc='lower right', fontsize=10)
    axes[0].set_xlim([-0.02, 1.02])
    axes[0].set_ylim([-0.02, 1.02])
    axes[0].grid(True, alpha=0.3)

    # ── PR 曲线 (对不平衡数据更有信息量) ──
    precision, recall, _ = precision_recall_curve(y_true, y_pred)
    try:
        ap = average_precision_score(metric_y_true, metric_y_pred)
    except ValueError:
        ap = float('nan')
    axes[1].plot(recall, precision, 'r-', linewidth=2, label=f'ACAWLR (AP = {ap:.4f})')
    baseline = metric_y_true.sum() / len(metric_y_true)
    axes[1].axhline(y=baseline, color='k', linestyle='--', linewidth=1, alpha=0.5,
                    label=f'基准线 (样本比例 = {baseline:.3f})')
    axes[1].set_xlabel('Recall', fontsize=12)
    axes[1].set_ylabel('Precision', fontsize=12)
    axes[1].set_title('Precision-Recall Curve', fontsize=14)
    axes[1].legend(loc='upper right', fontsize=10)
    axes[1].set_xlim([-0.02, 1.02])
    axes[1].set_ylim([-0.02, 1.02])
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(save_dir, f'{prefix}roc_pr_curve.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [metrics_viz] ROC/PR 曲线已保存: {fname}")
    return roc_auc, ap


def plot_confusion_matrix(y_true, y_pred, threshold=0.5, save_dir='./figures', prefix='',
                          sample_split=None):
    """
    混淆矩阵热力图。

    参数:
      y_true: (N,) 真实标签
      y_pred: (N,) 预测概率
      threshold: 二值化阈值
      save_dir: 保存目录
      prefix: 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)

    y_true, y_pred = binary_plot_samples(y_true, y_pred)
    y_pred_bin = (y_pred >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred_bin, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(cm, cmap='YlOrRd', interpolation='nearest')

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    fontsize=18, fontweight='bold',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['非矿化 (0)', '矿化 (1)'], fontsize=11)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['非矿化 (0)', '矿化 (1)'], fontsize=11)
    ax.set_xlabel('预测标签', fontsize=12)
    ax.set_ylabel('真实标签', fontsize=12)
    split_note = f' | split={sample_split}' if sample_split else ''
    sample_unit = '观测体素' if prefix.startswith('voxel_') else '样本'
    ax.set_title(f'混淆矩阵（{sample_unit}） | n={len(y_true)}, 正={int((np.asarray(y_true)==1).sum())}, '
                 f'负={int((np.asarray(y_true)==0).sum())}, t={threshold:.2f}{split_note}', fontsize=10)

    tn, fp, fn, tp = cm.ravel()
    acc = (tp + tn) / (tp + tn + fp + fn)
    ax.set_xlabel(f'Predicted Label  |  Accuracy = {acc:.4f}', fontsize=12)

    _add_equal_colorbar(fig, im, ax)
    plt.tight_layout()
    fname = os.path.join(save_dir, f'{prefix}confusion_matrix.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [metrics_viz] 混淆矩阵已保存: {fname}")
    return cm


def plot_prediction_distribution(y_true, y_pred, save_dir='./figures', prefix='',
                                 frozen_threshold=None, sample_split=None):
    """
    预测概率分布直方图 (正/负样本分别绘制), 含 top 20% 分析。

    参数:
      y_true: (N,) 真实标签
      y_pred: (N,) 预测概率
      save_dir: 保存目录
      prefix: 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)

    y_true, y_pred = binary_plot_samples(y_true, y_pred)

    mask_pos = y_true == 1
    mask_neg = y_true == 0

    # ── top 20% 阈值 ──
    top20_thresh = np.percentile(y_pred, 80)
    top20_mask = y_pred >= top20_thresh
    top20_pos_rate = y_true[top20_mask].mean() if top20_mask.sum() > 0 else 0.0
    top20_recall = y_true[top20_mask].sum() / max(y_true.sum(), 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ── 直方图 ──
    bins = np.linspace(0, 1, 41)
    axes[0].hist(y_pred[mask_neg], bins=bins, alpha=0.6, color='blue',
                 label=f'非矿化 (n={mask_neg.sum()})', edgecolor='white')
    axes[0].hist(y_pred[mask_pos], bins=bins, alpha=0.6, color='red',
                 label=f'矿化 (n={mask_pos.sum()})', edgecolor='white')
    threshold = 0.5 if frozen_threshold is None else float(frozen_threshold)
    axes[0].axvline(x=threshold, color='k', linestyle='--', linewidth=1, alpha=0.5,
                    label=f'报告冻结阈值={threshold:.2f}')
    # top 20% 标记
    axes[0].axvline(x=top20_thresh, color='green', linestyle='-', linewidth=2, alpha=0.8,
                    label=f'top 20% ≥ {top20_thresh:.2f}')
    axes[0].axvspan(top20_thresh, 1.02, alpha=0.08, color='green')
    axes[0].set_xlabel('预测概率', fontsize=12)
    axes[0].set_ylabel('频数', fontsize=12)
    split_note = f' | split={sample_split}' if sample_split else ''
    axes[0].set_title(f'预测分布 | n={len(y_true)}, 正={int(mask_pos.sum())}, 负={int(mask_neg.sum())}{split_note}', fontsize=11)
    if sample_split is not None:
        axes[0].set_ylabel('观测体素数', fontsize=12)
    axes[0].legend(fontsize=9)
    axes[0].set_xlim([-0.02, 1.02])
    axes[0].grid(True, alpha=0.3, axis='y')

    # ── 累积分布 + top 20% 标注 ──
    sorted_pred = np.sort(y_pred)
    cdf = np.arange(1, len(sorted_pred) + 1) / len(sorted_pred)
    axes[1].plot(sorted_pred, cdf, 'b-', linewidth=2)
    axes[1].fill_between(sorted_pred, 0, cdf, alpha=0.2, color='blue')
    axes[1].axhline(y=0.5, color='k', linestyle='--', linewidth=1, alpha=0.5)
    axes[1].axhline(y=0.8, color='green', linestyle='--', linewidth=1, alpha=0.5)
    axes[1].axvline(x=threshold, color='k', linestyle='--', linewidth=1, alpha=0.5)
    axes[1].axvline(x=top20_thresh, color='green', linestyle='-', linewidth=1.5, alpha=0.7)
    # 标注
    high_prob = (y_pred > 0.7).mean() * 100
    axes[1].text(0.72, 0.15, f'高前景 (>0.7):\n占评价样本 {high_prob:.1f}%',
                 fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    axes[1].text(0.72, 0.40,
                 f'top 20% (≥{top20_thresh:.2f}):\n'
                 f'正样本率={top20_pos_rate:.1%}\n'
                 f'召回率={top20_recall:.1%}',
                 fontsize=10, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    axes[1].set_xlabel('预测概率', fontsize=12)
    axes[1].set_ylabel('累积比例', fontsize=12)
    axes[1].set_title(f'累积分布 | n={len(y_true)}', fontsize=12)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(save_dir, f'{prefix}prediction_distribution.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [metrics_viz] 预测分布图已保存: {fname}")
    return top20_thresh, top20_pos_rate, top20_recall


def plot_threshold_analysis(y_true, y_pred, save_dir='./figures', prefix='',
                            frozen_threshold=None, sample_split=None):
    """
    阈值-性能分析: F1, Precision, Recall vs 阈值.

    参数:
      y_true: (N,) 真实标签
      y_pred: (N,) 预测概率
      save_dir: 保存目录
      prefix: 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)

    scan = threshold_scan(y_true, y_pred)
    thresholds = np.array([record['threshold'] for record in scan])
    f1_scores = [record['f1'] for record in scan]
    precisions = [record['precision'] for record in scan]
    recalls = [record['recall'] for record in scan]
    accuracies = [record['accuracy'] for record in scan]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(thresholds, f1_scores, 'b-', linewidth=2, label='F1 Score')
    ax.plot(thresholds, precisions, 'g-', linewidth=2, label='Precision')
    ax.plot(thresholds, recalls, 'r-', linewidth=2, label='Recall')
    ax.plot(thresholds, accuracies, 'k--', linewidth=1.5, alpha=0.5, label='Accuracy')

    # 标记最优 F1 阈值
    best_idx = np.argmax(f1_scores)
    best_t = thresholds[best_idx]
    ax.axvline(x=best_t, color='blue', linestyle='--', linewidth=1, alpha=0.4)
    ax.text(best_t + 0.02, 0.05, f'扫描最优F1\n阈值={best_t:.2f}\nF1={f1_scores[best_idx]:.3f}',
            fontsize=9, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    if frozen_threshold is not None:
        frozen_threshold = float(frozen_threshold)
        ax.axvline(x=frozen_threshold, color='purple', linestyle=':',
                   linewidth=1.5, alpha=0.8,
                   label=f'报告冻结阈值={frozen_threshold:.2f}')

    ax.set_xlabel('决策阈值', fontsize=12)
    ax.set_ylabel('得分', fontsize=12)
    ax.set_title('阈值-性能分析（扫描曲线；紫色线为报告冻结阈值）' if frozen_threshold is not None else '阈值-性能分析', fontsize=14)
    if sample_split is not None:
        ax.set_title(f'阈值-性能分析（split={sample_split}；当前样本扫描仅作诊断）', fontsize=14)
    ax.legend(loc='center left', fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([-0.02, 1.02])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(save_dir, f'{prefix}threshold_analysis.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [metrics_viz] 阈值分析图已保存: {fname}")
    return best_t


# ==============================================================================
# 最佳阈值计算
# ==============================================================================

def compute_best_threshold(y_true, y_pred, metric='f1'):
    """
    搜索最佳决策阈值。

    参数:
      y_true: (N,) 真实标签
      y_pred: (N,) 预测概率
      metric: 'f1' | 'youden' (Youden's J = TPR - FPR) | 'precision' | 'recall'

    返回:
      best_threshold: float
      best_value: float (该阈值下的指标值)
    """
    if metric not in ('f1', 'youden', 'precision', 'recall'):
        raise ValueError(f'Unsupported threshold metric: {metric}')
    records = threshold_scan(y_true, y_pred)
    for record in records:
        record['youden'] = record['recall'] - record['fp'] / max(record['fp'] + record['tn'], 1)
    best = max(records, key=lambda record: record[metric])
    best_t, best_v = best['threshold'], best[metric]

    print(f"  最佳阈值 (max {metric}): {best_t:.2f} → {best_v:.4f}")
    return best_t, best_v


# ==============================================================================
# Reliability Diagram (可靠性图 / 校准曲线)
# ==============================================================================

def plot_reliability_diagram(y_true, y_pred, n_bins=10, save_dir='./figures', prefix=''):
    """
    Reliability Diagram — 预测概率 vs 真实频率, 评估概率校准质量。

    对角线 = 完美校准; 在对角线之上 = 低估; 在对角线之下 = 高估。

    参数:
      y_true: (N,) 真实标签
      y_pred: (N,) 预测概率
      n_bins: 分箱数
      save_dir: 保存目录
      prefix: 文件名前缀

    返回:
      ece: Expected Calibration Error (期望校准误差)
    """
    os.makedirs(save_dir, exist_ok=True)

    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    # ── 计算校准曲线 ──
    prob_true, prob_pred = calibration_curve(
        y_true, y_pred, n_bins=n_bins, strategy='uniform')

    # ── ECE (Expected Calibration Error) ──
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_counts = []
    for i in range(n_bins):
        mask = (y_pred >= bin_edges[i]) & (y_pred < bin_edges[i + 1])
        n_bin = mask.sum()
        bin_counts.append(n_bin)
        if n_bin > 0:
            acc = y_true[mask].mean()
            conf = y_pred[mask].mean()
            ece += (n_bin / len(y_true)) * abs(acc - conf)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ── 左: 校准曲线 ──
    ax = axes[0]
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='完美校准')
    ax.plot(prob_pred, prob_true, 's-', color='steelblue', linewidth=2,
            markersize=8, markerfacecolor='white', markeredgewidth=2,
            label=f'ACAWLR (ECE={ece:.4f})')
    # 分箱大小标注
    for i, (px, py) in enumerate(zip(prob_pred, prob_true)):
        if bin_counts[i] > 0:
            ax.annotate(f'n={bin_counts[i]}', (px, py),
                        textcoords='offset points', xytext=(0, 10),
                        fontsize=8, ha='center', color='gray')
    ax.set_xlabel('预测概率均值 (每箱)', fontsize=12)
    ax.set_ylabel('真实正样本比例', fontsize=12)
    ax.set_title('Reliability Diagram (校准曲线)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    # ── 右: 分箱内的预测分布 ──
    ax = axes[1]
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    # 各箱的正样本率
    bin_pos_rates = []
    for i in range(n_bins):
        mask = (y_pred >= bin_edges[i]) & (y_pred < bin_edges[i + 1])
        if mask.sum() > 0:
            bin_pos_rates.append(y_true[mask].mean())
        else:
            bin_pos_rates.append(0)
    bar_colors = plt.cm.RdYlGn(np.array(bin_pos_rates))
    ax.bar(bin_centers, bin_counts, width=0.08, color=bar_colors,
           edgecolor='gray', linewidth=0.5, alpha=0.85)
    ax.set_xlabel('预测概率分箱', fontsize=12)
    ax.set_ylabel('样本数', fontsize=12)
    ax.set_title(f'分箱样本分布 (ECE={ece:.4f})', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fname = os.path.join(save_dir, f'{prefix}reliability_diagram.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [metrics_viz] Reliability Diagram 已保存: {fname} (ECE={ece:.4f})")
    return ece


# ==============================================================================
# Spatial Performance Decomposition (分矿区模型效果评价)
# ==============================================================================

def plot_spatial_performance(y_true, y_pred, area_labels, sample_coords=None,
                              save_dir='./figures', prefix='', threshold=0.5,
                              threshold_source='validation'):
    """
    分空间区域模型效果评价 — 每矿区 AUC / F1 / 正样本率 分解。

    参数:
      y_true: (N,) 真实标签
      y_pred: (N,) 预测概率
      area_labels: (N,) 矿区/空间区域标签 (str 或 int)
      sample_coords: (N, 2) 可选, 样本 (x, y) 坐标, 用于空间散点着色
      save_dir: 保存目录
      prefix: 文件名前缀

    返回:
      area_metrics: dict {area: {'auc', 'f1', 'n_samples', 'pos_rate', 'threshold'}}
    """
    os.makedirs(save_dir, exist_ok=True)

    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    area_labels = np.asarray(area_labels)
    unique_areas = sorted(set(area_labels))

    area_metrics = {}
    for area in unique_areas:
        mask = area_labels == area
        yt = y_true[mask]
        yp = y_pred[mask]
        if len(yt) < 5 or yt.sum() == 0 or (yt == 0).all():
            area_metrics[area] = {
                'auc': np.nan, 'f1': np.nan,
                'n_samples': len(yt), 'pos_rate': yt.mean(),
                'threshold': float(threshold),
                'threshold_source': threshold_source,
            }
            continue
        fpr, tpr, _ = roc_curve(yt, yp)
        area_auc = auc(fpr, tpr)
        yb = (yp >= float(threshold)).astype(int)
        area_f1 = f1_score(yt, yb, zero_division=0)
        area_metrics[area] = {
            'auc': area_auc, 'f1': area_f1,
            'n_samples': len(yt), 'pos_rate': yt.mean(),
            'threshold': float(threshold),
            'threshold_source': threshold_source,
        }

    n_areas = len(unique_areas)
    fig = plt.figure(figsize=(max(14, 4 * n_areas), 11))

    # ── 子图 1: AUC + F1 柱状图 ──
    ax1 = plt.subplot(2, 3, (1, 3))
    x_pos = np.arange(n_areas)
    width = 0.35
    aucs = [area_metrics[a]['auc'] for a in unique_areas]
    f1s = [area_metrics[a]['f1'] for a in unique_areas]
    bars1 = ax1.bar(x_pos - width / 2, aucs, width, label='AUC',
                     color='steelblue', edgecolor='gray', linewidth=0.5)
    bars2 = ax1.bar(x_pos + width / 2, f1s, width,
                     label=f'F1 (冻结阈值={float(threshold):.2f})',
                     color='coral', edgecolor='gray', linewidth=0.5)
    for bar, v in zip(bars1, aucs):
        if not np.isnan(v):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')
    for bar, v in zip(bars2, f1s):
        if not np.isnan(v):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(a) for a in unique_areas])
    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_title('Spatial Performance Decomposition', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, 1.12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')

    # ── 子图 2: 样本量 + 正样本率 ──
    ax2 = plt.subplot(2, 3, 4)
    n_samples = [area_metrics[a]['n_samples'] for a in unique_areas]
    pos_rates = [area_metrics[a]['pos_rate'] for a in unique_areas]
    ax2.bar(x_pos, n_samples, color='lightgray', edgecolor='gray', linewidth=0.5,
             label='总样本')
    ax2_val = ax2.twinx()
    ax2_val.plot(x_pos, pos_rates, 'ro-', linewidth=2, markersize=8, label='正样本率')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([str(a) for a in unique_areas])
    ax2.set_ylabel('样本数', fontsize=12)
    ax2_val.set_ylabel('正样本率', fontsize=12, color='red')
    ax2.set_title('各区域数据量', fontsize=13)
    ax2.grid(True, alpha=0.3, axis='y')
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_val.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9)

    # ── 子图 3: validation 冻结阈值 ──
    ax3 = plt.subplot(2, 3, 5)
    thresholds = [area_metrics[a]['threshold'] for a in unique_areas]
    colors_t = plt.cm.RdYlGn(np.array(thresholds))
    ax3.bar(x_pos, thresholds, color=colors_t, edgecolor='gray', linewidth=0.5)
    for i, (t, v) in enumerate(zip(thresholds, f1s)):
        if not np.isnan(t):
            ax3.text(i, t + 0.02, f't={t:.2f}', ha='center', fontsize=9, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([str(a) for a in unique_areas])
    ax3.set_ylabel('决策阈值', fontsize=12)
    ax3.set_title(f'冻结阈值（来源: {threshold_source}）', fontsize=13)
    ax3.set_ylim(0, 1.1)
    ax3.grid(True, alpha=0.3, axis='y')

    # ── 子图 4: 空间散点着色 (如果有坐标) ──
    ax4 = plt.subplot(2, 3, 6)
    if sample_coords is not None:
        error = y_pred - y_true
        sc = ax4.scatter(sample_coords[:, 0], sample_coords[:, 1],
                          c=error, cmap='RdBu_r', s=12, edgecolors='none',
                          vmin=-1, vmax=1, alpha=0.7)
        _add_equal_colorbar(fig, sc, ax4).set_label('预测误差', fontsize=9)
        ax4.set_xlabel('X', fontsize=11)
        ax4.set_ylabel('Y', fontsize=11)
        ax4.ticklabel_format(style='plain', axis='both', useOffset=False)
        ax4.set_title('空间误差分布', fontsize=13)
        ax4.set_aspect('equal')
    else:
        # 无坐标时显示各区域的 F1 热力表
        table_data = [[f"{area_metrics[a]['auc']:.3f}",
                       f"{area_metrics[a]['f1']:.3f}",
                       f"{area_metrics[a]['n_samples']}"]
                      for a in unique_areas]
        ax4.axis('off')
        tbl = ax4.table(cellText=table_data,
                         rowLabels=[str(a) for a in unique_areas],
                         colLabels=['AUC', 'F1', 'N'],
                         cellLoc='center', loc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        tbl.scale(1.2, 1.5)
        ax4.set_title('各区域指标汇总', fontsize=13)

    plt.tight_layout()
    fname = os.path.join(save_dir, f'{prefix}spatial_performance.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [metrics_viz] Spatial Performance 已保存: {fname}")

    return area_metrics


# ==============================================================================
# Probability Calibration (概率校准)
# ==============================================================================

def plot_probability_calibration(y_true, y_pred, n_bins=10,
                                   save_dir='./figures', prefix=''):
    """
    Probability Calibration — 对预测概率进行 Platting / Isotonic 校准。

    对比校准前 vs 校准后的 Reliability Diagram 和 ECE。

    参数:
      y_true: (N,) 真实标签
      y_pred: (N,) 预测概率
      n_bins: 分箱数
      save_dir: 保存目录
      prefix: 文件名前缀

    返回:
      y_calibrated: 校准后的预测概率
      ece_before: 校准前 ECE
      ece_after: 校准后 ECE
    """
    os.makedirs(save_dir, exist_ok=True)

    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten().clip(1e-6, 1 - 1e-6)

    # ── Isotonic 校准 ──
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds='clip')
    y_calibrated = iso.fit_transform(y_pred, y_true)

    # ── 校准前 Reliability ──
    prob_true_before, prob_pred_before = calibration_curve(
        y_true, y_pred, n_bins=n_bins, strategy='uniform')

    # ── 校准后 Reliability ──
    prob_true_after, prob_pred_after = calibration_curve(
        y_true, y_calibrated, n_bins=n_bins, strategy='uniform')

    # ── ECE ──
    def _ece(yt, yp, bins):
        edges = np.linspace(0, 1, bins + 1)
        e = 0.0
        for i in range(bins):
            mask = (yp >= edges[i]) & (yp < edges[i + 1])
            n_b = mask.sum()
            if n_b > 0:
                e += (n_b / len(yt)) * abs(yt[mask].mean() - yp[mask].mean())
        return e

    ece_before = _ece(y_true, y_pred, n_bins)
    ece_after = _ece(y_true, y_calibrated, n_bins)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ── 左: 对比校准曲线 ──
    ax = axes[0]
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.4, label='完美校准')
    ax.plot(prob_pred_before, prob_true_before, 's-', color='#d73027', linewidth=2,
            markersize=7, markerfacecolor='white', markeredgewidth=2,
            label=f'校准前 (ECE={ece_before:.4f})')
    ax.plot(prob_pred_after, prob_true_after, 'o-', color='#4575b4', linewidth=2,
            markersize=7, markerfacecolor='white', markeredgewidth=2,
            label=f'校准后 (ECE={ece_after:.4f})')
    ax.set_xlabel('预测概率均值 (每箱)', fontsize=12)
    ax.set_ylabel('真实正样本比例', fontsize=12)
    ax.set_title('Probability Calibration (Isotonic)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    # ── 右: 直方图对比校准前后分布 ──
    ax = axes[1]
    bins = np.linspace(0, 1, 31)
    ax.hist(y_pred, bins=bins, alpha=0.5, color='#d73027',
            label=f'校准前 (mean={y_pred.mean():.3f})', edgecolor='white')
    ax.hist(y_calibrated, bins=bins, alpha=0.5, color='#4575b4',
            label=f'校准后 (mean={y_calibrated.mean():.3f})', edgecolor='white')
    ax.axvline(x=0.5, color='k', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('预测概率', fontsize=12)
    ax.set_ylabel('频数', fontsize=12)
    ax.set_title(f'校准前后分布对比\nECE: {ece_before:.4f} → {ece_after:.4f}',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fname = os.path.join(save_dir, f'{prefix}probability_calibration.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [metrics_viz] Probability Calibration 已保存: {fname} "
          f"(ECE: {ece_before:.4f} → {ece_after:.4f})")

    return y_calibrated, ece_before, ece_after


def plot_all_quantitative(y_true, y_pred, save_dir='./figures', prefix='',
                           area_labels=None, sample_coords=None,
                           threshold=0.5, threshold_source='validation',
                           calibrator=None, calibration_fit_split=None):
    """
    一键生成所有量化评估图 (含新模块)。

    参数:
      y_true: (N,) 真实标签
      y_pred: (N,) 预测概率
      save_dir: 保存目录
      prefix: 文件名前缀
      area_labels: (N,) 可选, 矿区标签, 用于 Spatial Performance
      sample_coords: (N, 2) 可选, 样本坐标, 用于空间着色
    """
    vprint("\n[metrics_viz] 生成量化评估图表...")
    os.makedirs(save_dir, exist_ok=True)

    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    figure_count = 0

    # ── 基础模块 ──
    roc_auc_val, ap = plot_roc_pr_curve(y_true, y_pred, save_dir, prefix)
    figure_count += 1
    # 正式测试图使用 validation 冻结阈值；test 不参与阈值拟合。
    best_t = float(threshold)
    y_bin = (y_pred >= best_t).astype(int)
    best_f1 = f1_score(y_true, y_bin, zero_division=0)
    cm = plot_confusion_matrix(y_true, y_pred, threshold=best_t,
                                save_dir=save_dir, prefix=prefix)
    figure_count += 1
    top20_thresh, top20_pos, top20_recall = plot_prediction_distribution(
        y_true, y_pred, save_dir, prefix)
    figure_count += 1
    plot_threshold_analysis(y_true, y_pred, save_dir=save_dir, prefix=prefix)
    figure_count += 1

    # ── 新模块: Reliability Diagram ──
    try:
        ece = plot_reliability_diagram(y_true, y_pred, n_bins=10,
                                         save_dir=save_dir, prefix=prefix)
        figure_count += 1
    except Exception as e:
        print(f"  [metrics_viz] Reliability Diagram 失败: {e}")
        ece = np.nan

    # ── 新模块: Spatial Performance ──
    area_metrics = None
    if area_labels is not None:
        try:
            area_metrics = plot_spatial_performance(
                y_true, y_pred, area_labels, sample_coords=sample_coords,
                save_dir=save_dir, prefix=prefix, threshold=best_t,
                threshold_source=threshold_source)
            figure_count += 1
        except Exception as e:
            print(f"  [metrics_viz] Spatial Performance 失败: {e}")

    # ── Probability Calibration: test 只 transform，不允许 fit ──
    if calibrator is not None:
        try:
            if calibration_fit_split not in ('validation', 'oof'):
                raise ValueError('正式校准器必须在 validation 或 OOF 上拟合')
            y_calib = np.asarray(calibrator.transform(y_pred)).reshape(-1)
            ece_before = plot_reliability_diagram(
                y_true, y_pred, n_bins=10, save_dir=save_dir,
                prefix=f'{prefix}raw_')
            figure_count += 1
            ece_after = plot_reliability_diagram(
                y_true, y_calib, n_bins=10, save_dir=save_dir,
                prefix=f'{prefix}calibrated_')
            figure_count += 1
        except Exception as e:
            print(f"  [metrics_viz] 冻结校准器 transform 失败: {e}")
            y_calib, ece_before, ece_after = y_pred, np.nan, np.nan
    else:
        y_calib, ece_before, ece_after = y_pred, ece, ece

    # ── 汇总 ──
    vprint(f"\n  定量评估汇总:")
    vprint(f"    ROC AUC:              {roc_auc_val:.4f}")
    vprint(f"    平均精度 (AP):         {ap:.4f}")
    vprint(f"    冻结阈值 ({threshold_source}): {best_t:.2f} (F1={best_f1:.4f})")
    vprint(f"    ECE (校准误差):        {ece_before:.4f} → {ece_after:.4f}")
    vprint(f"    混淆矩阵: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")
    vprint(f"    Top 20%: 阈值≥{top20_thresh:.2f} 正样本率={top20_pos:.1%} 召回={top20_recall:.1%}")

    if area_metrics:
        for a, m in area_metrics.items():
            vprint(f"    {a}: AUC={m['auc']:.4f} F1={m['f1']:.4f} N={m['n_samples']}")

    print(f"  metrics 图表 {figure_count} 张 → {save_dir}")

    return {
        'roc_auc': roc_auc_val,
        'average_precision': ap,
        'best_threshold': best_t,
        'threshold_source': threshold_source,
        'calibration_fit_split': calibration_fit_split,
        'best_f1': best_f1,
        'confusion_matrix': cm,
        'ece': ece,
        'ece_before': ece_before,
        'ece_after': ece_after,
        'top20_threshold': top20_thresh,
        'top20_pos_rate': top20_pos,
        'top20_recall': top20_recall,
        'area_metrics': area_metrics,
        'y_calibrated': y_calib,
    }
