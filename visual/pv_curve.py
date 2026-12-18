#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
P-V 曲线分析 (Prediction-Volume Curve)

矿产前景预测的标准评估方法:
  以不同概率阈值遍历预测结果, 统计每个阈值下:
    - Volume fraction: 预测为"远景区"的体素占比
    - Capture rate: 被捕获的已知矿化体素占比

理想模型: 在小范围 (低 Volume) 内捕获大比例矿床 (高 Capture)。
P-V 曲线下面积 (AUC_PV) 作为综合诊断指标, 值域 [0,1], 越接近 1 越好。

参考: 3D_WofE-master/3DWofE_PV.py 的 P-V 图生成流程
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os


plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ==============================================================================
# P-V 曲线计算
# ==============================================================================

def compute_pv_curve(y_true, y_pred, n_thresholds=100, min_vol_frac=0.001):
    """
    计算预测-体积 (P-V) 曲线数据。

    参数:
      y_true: (N,) 二元矿化标签 (0/1) 或连续值 (品位)
      y_pred: (N,) 预测概率 [0, 1]
      n_thresholds: 采样阈值数量
      min_vol_frac: 最小体积分数 (避免曲线末端噪声)

    返回:
      pv_data: dict {
        'thresholds': (n_thresholds,) 概率阈值 (降序)
        'volume_fraction': (n_thresholds,) 预测异常体素占比
        'capture_rate': (n_thresholds,) 被捕获的已知矿化体素占比
        'n_anomaly': (n_thresholds,) 各阈值异常体素数
        'n_captured': (n_thresholds,) 各阈值捕获矿化体素数
        'auc_pv': float P-V 曲线下面积
        'capture_at_10pct': float 10%体积时的捕获率
        'capture_at_20pct': float 20%体积时的捕获率
        'capture_at_50pct': float 50%体积时的捕获率
        'n_total': int 总体素数
        'n_mineralized': int 已知矿化体素数
      }
    """
    y_true = np.asarray(y_true).flatten().astype(np.float32)
    y_pred = np.asarray(y_pred).flatten().astype(np.float32)

    # 去除 NaN
    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    n_total = len(y_pred)
    if n_total == 0:
        raise ValueError('y_true/y_pred 清洗后没有有效样本，无法计算 P-V 曲线')
    n_mineralized = int((y_true > 0.5).sum())

    if n_mineralized == 0:
        raise ValueError("y_true 中没有矿化样本 (target>0.5), 无法计算 P-V 曲线")

    # 按预测概率降序排列
    sort_idx = np.argsort(y_pred)[::-1]
    y_true_sorted = y_true[sort_idx]
    y_pred_sorted = y_pred[sort_idx]

    # 生成阈值序列: 从最大预测值覆盖到真实最小值。
    max_pred = y_pred_sorted[0]
    min_pred = y_pred_sorted[-1]
    thresholds = np.linspace(max_pred, min_pred, n_thresholds)

    volume_fraction = np.zeros(n_thresholds)
    capture_rate = np.zeros(n_thresholds)
    n_anomaly = np.zeros(n_thresholds, dtype=np.int32)
    n_captured = np.zeros(n_thresholds, dtype=np.int32)

    for i, thresh in enumerate(thresholds):
        mask = y_pred_sorted >= thresh
        n_anomaly[i] = mask.sum()
        n_captured[i] = int((y_true_sorted[mask] > 0.5).sum())
        volume_fraction[i] = n_anomaly[i] / n_total
        capture_rate[i] = n_captured[i] / n_mineralized if n_mineralized > 0 else 0.0

    # ── 清理末端噪声: 体积分数 < min_vol_frac 的点截断 ──
    keep = volume_fraction >= min_vol_frac
    if keep.sum() < 5:
        keep[:] = True  # 样本太少, 保留全部

    # ── P-V 曲线下面积 (梯形积分) ──
    # 面积 ═ ∫₀¹ capture_rate d(volume_fraction)
    trapezoid = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    auc_pv = trapezoid(capture_rate[keep], volume_fraction[keep])

    # ── 关键诊断指标 ──
    def _capture_at(frac):
        """插值计算给定体积分数处的捕获率。"""
        idx = np.searchsorted(volume_fraction[keep], frac)
        if idx >= len(capture_rate[keep]):
            return capture_rate[keep][-1]
        if idx == 0:
            return capture_rate[keep][0]
        # 线性插值
        v0, v1 = volume_fraction[keep][idx - 1], volume_fraction[keep][idx]
        c0, c1 = capture_rate[keep][idx - 1], capture_rate[keep][idx]
        if v1 - v0 < 1e-10:
            return c0
        return c0 + (c1 - c0) * (frac - v0) / (v1 - v0)

    ca10 = _capture_at(0.10)
    ca20 = _capture_at(0.20)
    ca50 = _capture_at(0.50)

    return {
        'thresholds': thresholds,
        'volume_fraction': volume_fraction,
        'capture_rate': capture_rate,
        'n_anomaly': n_anomaly,
        'n_captured': n_captured,
        'auc_pv': float(auc_pv),
        'capture_at_10pct': float(ca10),
        'capture_at_20pct': float(ca20),
        'capture_at_50pct': float(ca50),
        'n_total': n_total,
        'n_mineralized': n_mineralized,
    }


def compute_pv_curve_3d(prospect_volume, target_volume, n_thresholds=100,
                        mask=None):
    """
    从 3D 体素数据计算 P-V 曲线。

    参数:
      prospect_volume: (D, H, W) 预测概率体
      target_volume: (D, H, W) 二元矿化标签体
      n_thresholds: 采样阈值数
      mask: (D, H, W) bool 有效区域 (可选)

    返回:
      pv_data: 与 compute_pv_curve 相同的 dict
    """
    prospect = np.asarray(prospect_volume, dtype=np.float32)
    target = np.asarray(target_volume, dtype=np.float32)

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        prospect = prospect[mask]
        target = target[mask]
    else:
        prospect = prospect.flatten()
        target = target.flatten()

    return compute_pv_curve(target, prospect, n_thresholds=n_thresholds)


# ==============================================================================
# P-V 曲线绘图
# ==============================================================================

def plot_pv_curve(pv_data, title='P-V 曲线 (Prediction-Volume)',
                  save_path=None, figsize=(8, 7),
                  show_random_baseline=True, show_diagonal=True):
    """
    绘制 P-V (预测-体积) 曲线。

    参数:
      pv_data: compute_pv_curve() 返回的 dict
      title: 图表标题
      save_path: 保存路径 (None 则仅显示)
      figsize: 图尺寸
      show_random_baseline: 是否绘制随机模型基线 (y=x)
      show_diagonal: 是否绘制对角线参考线

    返回:
      fig, ax
    """
    fig, ax = plt.subplots(figsize=figsize)

    vol = pv_data['volume_fraction']
    cap = pv_data['capture_rate']
    auc_pv = pv_data['auc_pv']
    ca10 = pv_data['capture_at_10pct']
    ca20 = pv_data['capture_at_20pct']

    # ── P-V 曲线 ──
    ax.plot(vol * 100, cap * 100, 'b-', linewidth=2.0, label='P-V 曲线')
    ax.fill_between(vol * 100, 0, cap * 100, alpha=0.12, color='blue')

    # ── 参考线 ──
    if show_random_baseline:
        ax.plot([0, 100], [0, 100], 'k--', linewidth=0.8, alpha=0.5,
                label='随机模型 (y=x)')
    if show_diagonal:
        ax.plot([0, 100], [100, 0], 'gray', linewidth=0.5, alpha=0.3,
                linestyle='dotted', label='_nolegend_')

    # ── 关键标注 ──
    for frac, label_fmt in [(0.10, '10%体积'), (0.20, '20%体积')]:
        cap_at = pv_data.get(f'capture_at_{int(frac*100)}pct', None)
        if cap_at is not None:
            ax.axvline(x=frac * 100, color='red', linestyle=':', alpha=0.5,
                      linewidth=1.0)
            ax.axhline(y=cap_at * 100, color='red', linestyle=':', alpha=0.5,
                      linewidth=1.0)
            ax.plot(frac * 100, cap_at * 100, 'ro', markersize=5)
            ax.annotate(f'{cap_at*100:.1f}%',
                       xy=(frac * 100, cap_at * 100),
                       xytext=(frac * 100 + 5, cap_at * 100 + 2),
                       fontsize=9, color='darkred',
                       arrowprops=dict(arrowstyle='->', color='darkred', lw=0.8))

    # ── 统计信息文本框 ──
    textstr = (
        f"10% 体积捕获率 = {ca10*100:.1f}%\n"
        f"20% 体积捕获率 = {ca20*100:.1f}%\n"
        f"总体素数 = {pv_data['n_total']:,}\n"
        f"矿化体素数 = {pv_data['n_mineralized']:,}"
    )
    props = dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.8)
    ax.text(0.97, 0.13, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=props)

    ax.set_xlabel('预测异常体积占比 (%)', fontsize=12)
    ax.set_ylabel('已知矿化捕获率 (%)', fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(20))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_aspect('equal')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"  P-V 曲线已保存: {save_path}")
    return fig, ax


# ==============================================================================
# 多模型 P-V 比较
# ==============================================================================

def plot_pv_comparison(pv_data_dict, title='P-V 曲线对比',
                       save_path=None, figsize=(9, 7)):
    """
    绘制多个模型的 P-V 曲线对比图。

    参数:
      pv_data_dict: dict {model_label: pv_data}
      title: 图标题
      save_path: 保存路径
      figsize: 图尺寸

    返回:
      fig, ax
    """
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(pv_data_dict), 3)))

    fig, ax = plt.subplots(figsize=figsize)

    # 随机基线
    ax.plot([0, 100], [0, 100], 'k--', linewidth=0.8, alpha=0.4,
            label='随机模型')

    for idx, (label, pv_data) in enumerate(pv_data_dict.items()):
        vol = pv_data['volume_fraction']
        cap = pv_data['capture_rate']
        auc_pv = pv_data['auc_pv']
        color = colors[idx % len(colors)]

        ax.plot(vol * 100, cap * 100, '-', color=color, linewidth=2.0,
                alpha=0.85, label=f'{label} (AUC={auc_pv:.3f})')

    ax.set_xlabel('预测异常体积占比 (%)', fontsize=12)
    ax.set_ylabel('已知矿化捕获率 (%)', fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=8.5)
    ax.set_aspect('equal')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"  P-V 对比图已保存: {save_path}")
    return fig, ax


# ==============================================================================
# 便捷函数: 一步生成 P-V 曲线
# ==============================================================================

def generate_pv_curve(y_true, y_pred, title='P-V 曲线',
                      save_path=None, figsize=(8, 7)):
    """
    一步式 P-V 曲线生成: 计算 + 绘图。

    参数:
      y_true, y_pred: 同 compute_pv_curve
      title, save_path, figsize: 同 plot_pv_curve

    返回:
      pv_data, fig, ax
    """
    pv_data = compute_pv_curve(y_true, y_pred)
    fig, ax = plot_pv_curve(pv_data, title=title, save_path=save_path,
                           figsize=figsize)
    return pv_data, fig, ax
