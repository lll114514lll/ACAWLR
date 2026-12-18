#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
厚度对矿化贡献的独立分析 (v0.9.4)

完全独立于 ACAWLR 主模型运行, 直接从钻孔编录 Excel 读取数据,
分岩性统计厚度→矿化概率, 并用逻辑回归量化厚度独立贡献。

用法:
  python thickness_mineralization_analysis.py
  python thickness_mineralization_analysis.py --excel "D:/data/drillhole.xlsx"
  python thickness_mineralization_analysis.py --excel data/drillhole.xlsx --output ./figure/thickness

输出:
  ./figure/ore_thickness_mineralization.png  — 四方格综合分析图
  ./figure/ore_thickness_logreg.csv         — 逻辑回归结果表
"""

import os, sys, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from matplotlib.ticker import ScalarFormatter, FormatStrFormatter
from scipy.stats import spearmanr

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 配置
# ============================================================================

GRAIN_MAP = {
    'mudstone':  {'泥岩', '泥质', '炭质泥岩', '碳质泥岩'},
    'siltstone': {'粉砂', '粉砂岩'},
    'sandstone': {'砂岩', '粗砂', '中砂', '细砂', '砂砾', '砾岩', '砂质'},
}

BAR_COLORS = {
    'mudstone':  '#7f8c8d',
    'siltstone': '#d4ac0d',
    'sandstone': '#e67e22',
}

LITH_LABELS = {
    'mudstone':  '泥岩',
    'siltstone': '粉砂岩',
    'sandstone': '砂岩',
}

# 默认 Excel 路径
DEFAULT_EXCEL = r"B:\课题组\基于地质约束的人工智能找矿\drillhole.xlsx"


# ============================================================================
# 数据加载
# ============================================================================

def load_data(excel_path):
    """从 Excel 加载钻孔段数据, 使用与 run_example.py 完全一致的解析管道."""
    import sys as _sys
    _mod_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _mod_dir not in _sys.path:
        _sys.path.insert(0, _mod_dir)

    from ACAWLR.data_utils import read_drillhole_data, DRILLHOLE_PATH

    path = excel_path if excel_path else DRILLHOLE_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Excel 文件不存在: {path}")

    df = read_drillhole_data(path)

    # ── 计算段厚度 ──
    df['thickness'] = (df['depth_to'] - df['depth_from']).abs()

    # 过滤异常厚度
    df = df[df['thickness'] > 0].copy()
    df = df[df['thickness'] < 200].copy()

    # ── 岩性分类 (基于 parse_rock_types 输出的 grain_size 列) ──
    grain_col = 'grain_size' if 'grain_size' in df.columns else 'rock_type'

    # 与 run_example.py _compress_lithology / lithology_mapper 一致
    from ACAWLR.visual.lithology_mapper import (
        SANDSTONE_GRAINS, MUDSTONE_GRAINS, SILTSTONE_GRAINS)
    _LITH_GRAINS = {
        'mudstone': MUDSTONE_GRAINS,
        'siltstone': SILTSTONE_GRAINS,
        'sandstone': SANDSTONE_GRAINS,
    }

    def classify(g):
        g = str(g)
        for lk, pats in _LITH_GRAINS.items():
            for p in pats:
                if p in g:
                    return lk
        return None

    df['lith_class'] = df[grain_col].apply(classify)
    df = df[df['lith_class'].notna()].copy()

    # ── 矿化标签 ──
    if 'target' not in df.columns:
        for c in df.columns:
            if c.lower() in ('mineralized', '矿化', 'target', '含矿'):
                df['target'] = (pd.to_numeric(df[c], errors='coerce').fillna(0) > 0).astype(int)
                break
    if 'target' not in df.columns:
        df['target'] = 0

    print(f"有效段数: {len(df)}, 钻孔数: {df['hole_id'].nunique()}")
    print(f"正样本率: {df['target'].mean():.2%}")
    print(f"厚度范围: [{df['thickness'].min():.1f}, {df['thickness'].max():.1f}] m")
    for lk in ['mudstone', 'siltstone', 'sandstone']:
        sub = df[df['lith_class'] == lk]
        if len(sub) > 0:
            print(f"  {LITH_LABELS[lk]}: {len(sub)} 段, 矿化率={sub['target'].mean():.2%}, "
                  f"总厚={sub['thickness'].sum():.0f}m")

    return df


# ============================================================================
# 绘制
# ============================================================================

def make_figure(df, output_dir='./figure'):
    """生成四方格综合分析图."""
    os.makedirs(output_dir, exist_ok=True)

    max_t = df['thickness'].max()
    bins = np.arange(0, min(max_t + 2, 102), 2)

    fig, axes = plt.subplots(2, 2, figsize=(20, 16))

    # ── 左上/右上/左下: 分岩性厚度→矿化率 ──
    positions = [(0, 0, 'mudstone'), (0, 1, 'siltstone'), (1, 0, 'sandstone')]
    for row, col, lk in positions:
        ax = axes[row, col]
        label = LITH_LABELS[lk]
        sub = df[df['lith_class'] == lk].copy()
        if len(sub) < 10:
            ax.text(0.5, 0.5, f'{label}\n(数据不足)', ha='center', va='center',
                    transform=ax.transAxes, fontsize=14)
            continue

        sub['bin'] = pd.cut(sub['thickness'], bins=bins,
                            labels=[f'{bins[i]}-{bins[i+1]}m'
                                    for i in range(len(bins)-1)])
        grouped = sub.groupby('bin', observed=False).agg(
            n=('target', 'count'),
            mineralization_rate=('target', 'mean'),
        ).reset_index()

        ax.bar(range(len(grouped)), grouped['mineralization_rate'] * 100,
               color=BAR_COLORS[lk], edgecolor='white', linewidth=0.3)
        y_max = float((grouped['mineralization_rate'] * 100).max()) if len(grouped) > 0 else 1.0
        for bi, (_, r) in enumerate(grouped.iterrows()):
            val = r['mineralization_rate'] * 100
            n = int(r['n'])
            y_text = max(val + 0.5, 0.3)
            ax.text(bi, y_text, str(n), ha='center', fontsize=8,
                    fontweight='bold', color='#333333')
        ax.set_xticks(range(len(grouped)))
        ax.set_xticklabels(grouped['bin'], rotation=90, fontsize=6)
        ax.set_ylabel('矿化率 (%)', fontsize=11)
        ax.set_title(f'{label} — 厚度→矿化\n(总厚={sub["thickness"].sum():.0f}m, '
                     f'n={len(sub)}段)', fontsize=12)
        ax.set_ylim(bottom=0, top=max(y_max * 1.3, 5))

    # ── 右下: 厚度独立贡献 (逻辑回归) ──
    ax = axes[1, 1]
    _draw_logreg_panel(df, bins, ax, output_dir)

    fig.suptitle('岩性段厚度对矿化的影响 (独立分析)', fontsize=14, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(output_dir, 'ore_thickness_mineralization.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n图表已保存: {path}")
    return path


def _draw_logreg_panel(df, bins, ax, output_dir):
    """
    右下角面板: 厚度→矿体的独立逻辑回归.

    完全独立于 ACAWLR 主模型, 仅使用钻孔段厚度和矿化标签。
    """
    from sklearn.linear_model import LogisticRegression

    X_thick = df['thickness'].values.reshape(-1, 1)
    y = df['target'].values

    # 1) 逻辑回归
    lr = LogisticRegression(penalty=None, solver='lbfgs', max_iter=500)
    lr.fit(X_thick, y)
    coef = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    # Pseudo R² (McFadden)
    log_likelihood = -np.sum(y * np.log(np.clip(lr.predict_proba(X_thick)[:, 1], 1e-10, 1))
                             + (1 - y) * np.log(np.clip(1 - lr.predict_proba(X_thick)[:, 1], 1e-10, 1)))
    null_prob = y.mean()
    null_ll = -np.sum(y * np.log(null_prob) + (1 - y) * np.log(1 - null_prob))
    pseudo_r2 = 1 - log_likelihood / null_ll if null_ll != 0 else 0

    # 2) Spearman
    rho, rho_p = spearmanr(df['thickness'], df['target'])

    # 3) 预测曲线
    q_points = np.linspace(0, df['thickness'].max(), 80)
    prob_q = lr.predict_proba(q_points.reshape(-1, 1))[:, 1]

    # 4) Bootstrap 95% CI
    n_boot = 200
    boot_probs = []
    rng = np.random.RandomState(42)
    for _ in range(n_boot):
        idx = rng.choice(len(X_thick), len(X_thick), replace=True)
        try:
            lr_b = LogisticRegression(penalty=None, solver='lbfgs', max_iter=500)
            lr_b.fit(X_thick[idx], y[idx])
            boot_probs.append(lr_b.predict_proba(q_points.reshape(-1, 1))[:, 1])
        except Exception:
            pass

    if len(boot_probs) >= 10:
        boot_arr = np.array(boot_probs)
        ci_low = np.percentile(boot_arr, 2.5, axis=0)
        ci_high = np.percentile(boot_arr, 97.5, axis=0)
        ax.fill_between(q_points, ci_low * 100, ci_high * 100,
                        color='#2c3e50', alpha=0.12, label='95% CI (bootstrap)')

    ax.plot(q_points, prob_q * 100, color='#2c3e50', lw=2.5,
            label=f'逻辑回归\nlogit(P)={intercept:+.3f}{coef:+.4f}·厚度')
    ax.axhline(y=y.mean() * 100, color='gray', linestyle=':', alpha=0.6,
               label=f'基准矿化率 ({y.mean()*100:.1f}%)')

    # 5) 叠加实际分箱散点
    sub = df.copy()
    bin_mids = [(bins[i] + bins[i+1]) / 2 for i in range(len(bins)-1)]
    sub['bin'] = pd.cut(sub['thickness'], bins=bins,
                        labels=bin_mids)
    sub['bin_mid'] = sub['bin'].astype(float)
    grouped = sub.groupby('bin_mid').agg(
        rate=('target', 'mean'), n=('target', 'count')).reset_index()
    valid = grouped[grouped['n'] >= 5]
    if len(valid) > 0:
        ax.scatter(valid['bin_mid'], valid['rate'] * 100,
                   c='#e74c3c', s=np.clip(valid['n'] * 3, 15, 200),
                   alpha=0.7, edgecolors='darkred', linewidth=0.3, zorder=5,
                   label='分箱矿化率 (点大小∝n)')

    ax.set_xlabel('段厚度 (m)', fontsize=11)
    ax.set_ylabel('矿化概率 (%)', fontsize=11)
    ax.set_title('厚度对矿体的独立贡献 (逻辑回归)\n'
                 f'[Spearman ρ={rho:.3f} p={rho_p:.2e}  '
                 f'pseudo-R2={pseudo_r2:.3f}  n={len(df)}段]',
                 fontsize=12)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))

    # ── 导出逻辑回归结果 CSV ──
    _export_logreg_csv(df, coef, intercept, rho, rho_p, pseudo_r2, output_dir)


def _export_logreg_csv(df, coef, intercept, rho, rho_p, pseudo_r2, output_dir):
    """导出逻辑回归详细结果."""

    # 分位数上的预测概率
    percentiles = [10, 25, 50, 75, 90, 95]
    rows = []
    for pct in percentiles:
        t_val = np.percentile(df['thickness'], pct)
        prob = 1 / (1 + np.exp(-(intercept + coef * t_val)))
        rows.append({
            'percentile': pct,
            'thickness_m': round(t_val, 2),
            'predicted_probability': round(prob, 4),
        })

    # 汇总统计
    summary = {
        'n_segments': len(df),
        'n_holes': df['hole_id'].nunique(),
        'mean_thickness_m': round(df['thickness'].mean(), 2),
        'median_thickness_m': round(df['thickness'].median(), 2),
        'overall_mineralization_rate': round(df['target'].mean(), 4),
        'logreg_coef': round(coef, 6),
        'logreg_intercept': round(intercept, 6),
        'spearman_rho': round(rho, 4),
        'spearman_p': f'{rho_p:.2e}',
        'mcfadden_pseudo_r2': round(pseudo_r2, 4),
    }

    csv_path = os.path.join(output_dir, 'ore_thickness_logreg.csv')
    with open(csv_path, 'w', encoding='utf-8-sig') as f:
        f.write('# 厚度→矿化 逻辑回归结果\n')
        f.write(f'# {"="*60}\n')
        for k, v in summary.items():
            f.write(f'# {k}: {v}\n')
        f.write(f'# {"="*60}\n')
        pd.DataFrame(rows).to_csv(f, index=False)
    print(f"逻辑回归结果已导出: {csv_path}")

    # 打印摘要
    print(f"\n{'='*55}")
    print(f"  厚度→矿化 独立逻辑回归")
    print(f"{'='*55}")
    print(f"  样本: {summary['n_segments']} 段 ({summary['n_holes']} 孔)")
    print(f"  厚度: mean={summary['mean_thickness_m']}m  "
          f"median={summary['median_thickness_m']}m")
    print(f"  矿化率: {summary['overall_mineralization_rate']*100:.1f}%")
    print(f"  逻辑回归: β₀={intercept:+.4f}  β₁={coef:+.4f}")
    print(f"    厚度每增加 1m → odds ratio = {np.exp(coef):.4f}")
    print(f"    厚度每增加 5m → odds ratio = {np.exp(coef*5):.4f}")
    print(f"  Spearman ρ = {rho:.4f}  (p={rho_p:.2e})")
    print(f"  McFadden R² = {pseudo_r2:.4f}")
    print(f"{'='*55}")


# ============================================================================
# 入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='厚度→矿化贡献独立分析 (不依赖 ACAWLR 主模型)')
    parser.add_argument('--excel', type=str, default=DEFAULT_EXCEL,
                        help=f'钻孔编录 Excel 路径 (默认: {DEFAULT_EXCEL})')
    parser.add_argument('--output', type=str, default='./figure',
                        help='输出目录 (默认: ./figure)')
    args = parser.parse_args()

    print(f"\n{'='*55}")
    print(f"  厚度→矿化独立分析")
    print(f"{'='*55}")
    print(f"  Excel: {args.excel}")
    print(f"  输出:  {args.output}")

    df = load_data(args.excel)
    make_figure(df, args.output)

    print(f"\n完成.")


if __name__ == '__main__':
    main()
