#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR v0.9.3 — 数据源统计分析独立脚本

统计内容:
  1. 钻井基本信息 — 孔数/段数/深度/标高/矿区分布
  2. 铁染数据 — 异常点数/分布/距离统计
  3. 氡气数据 — 测点数/值分布/距离统计
  4. 铀矿接受量 — Sheet7 网格统计/分类/分布
  5. 岩性/矿化 — 岩性比例/矿化段统计

输出: 终端统计报告 + PNG 图表

用法:
  python ACAWLR/data_statistics.py
  python ACAWLR/data_statistics.py --excel "path/to/drillhole.xlsx" --out "./stats"
"""

import os, sys, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from matplotlib.ticker import ScalarFormatter, FormatStrFormatter
from scipy.interpolate import griddata
from collections import Counter

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ── 路径 ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EXCEL = r"B:\课题组\基于地质约束的人工智能找矿\drillhole.xlsx"
OUT_DIR = os.path.join(SCRIPT_DIR, "data_stats")
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. 钻井基本信息统计
# ==============================================================================

def _detect_columns(s1):
    """智能检测 Sheet1 列名, 返回统一命名的 DataFrame."""
    col_map = {}
    for c in s1.columns:
        cs = str(c).strip()
        cl = cs.lower()
        # 钻孔ID
        if '钻孔' in cs or 'hole' in cl or '编录' in cs:
            col_map[cs] = 'hole_id'
        # 矿区
        elif '矿区' in cs or '矿段' in cs:
            col_map[cs] = 'mining_area'
        # X坐标
        elif cl == 'x' or 'x坐标' in cs or cl.endswith('_x'):
            col_map[cs] = 'x'
        # Y坐标
        elif cl == 'y' or 'y坐标' in cs or cl.endswith('_y'):
            col_map[cs] = 'y'
        # 深度从
        elif ('深度' in cs and '从' in cs) or cl == 'from' or cl == 'depth_from':
            col_map[cs] = 'depth_from'
        # 深度至
        elif ('深度' in cs and '至' in cs) or cl == 'to' or cl == 'depth_to':
            col_map[cs] = 'depth_to'
        # 标高
        elif '标高' in cs or cl in ('elevation', 'elev', 'z'):
            col_map[cs] = 'elevation'
        # 颜色
        elif '颜色' in cs or cl in ('color', 'colour'):
            col_map[cs] = 'color'
        # 粒度
        elif '粒度' in cs or 'grain' in cl:
            col_map[cs] = 'grain_size'
        # 岩性
        elif '岩性' in cs or cl in ('rock_type', 'lithology', 'rock'):
            col_map[cs] = 'rock_type'
        # 矿化
        elif '矿化' in cs or 'mineral' in cl:
            col_map[cs] = 'mineralized'
        # 见底
        elif '见底' in cs or 'gone' in cl:
            col_map[cs] = 'gone'
    # 重命名
    s1_out = s1.rename(columns=col_map)
    return s1_out, col_map


# 岩性分类映射
_LITH_CLASS_MAP = {
    'sandstone': {'砂岩', '粗砂', '中砂', '细砂', '砂砾', '砾岩', '砂质', '含砾'},
    'mudstone':  {'泥岩', '泥质', '泥'},
    'siltstone': {'粉砂', '粉砂岩'},
}


def _classify_lith(grain_str, rock_str=None):
    """综合粒度和岩性字段分类."""
    s = str(grain_str) if pd.notna(grain_str) else ''
    if not s and rock_str is not None:
        s = str(rock_str) if pd.notna(rock_str) else ''
    for lk, grains in _LITH_CLASS_MAP.items():
        if any(g in s for g in grains):
            return lk
    return None


def stats_drillhole(excel_path):
    """统计钻井基础信息."""
    print("  1. 钻井基本信息统计")

    s1_raw = pd.read_excel(excel_path, sheet_name='Sheet1')
    print(f"  数据源: {excel_path}")
    print(f"  Sheet1 原始列名:")
    for i, c in enumerate(s1_raw.columns):
        print(f"    [{i}] {repr(c)}")

    s1, col_map = _detect_columns(s1_raw)
    print(f"\n  列名映射: {col_map}")

    # ── 基本统计 ──
    n_rows = len(s1)
    n_holes = s1['hole_id'].nunique() if 'hole_id' in s1.columns else 0
    print(f"\n  总行数(段): {n_rows}")
    print(f"  总钻孔数: {n_holes}")

    # 矿区
    if 'mining_area' in s1.columns:
        areas = s1['mining_area'].value_counts().sort_index()
        print(f"\n  --- 矿区分布 ---")
        for a, c in areas.items():
            holes_in_area = s1[s1['mining_area'] == a]['hole_id'].nunique()
            print(f"    矿区{a}: {c} 段, {holes_in_area} 孔")

    # 深度
    if 'depth_from' in s1.columns and 'depth_to' in s1.columns:
        seg_thick = (s1['depth_to'] - s1['depth_from']).abs()
        print(f"\n  --- 深度/厚度 ---")
        print(f"    段深度范围: {s1['depth_from'].min():.1f} ~ {s1['depth_to'].max():.1f} m")
        print(f"    段厚: min={seg_thick.min():.2f}m, max={seg_thick.max():.2f}m, "
              f"mean={seg_thick.mean():.2f}m, median={seg_thick.median():.2f}m")

        # 按孔统计总深度
        hole_depth = s1.groupby('hole_id').apply(
            lambda g: (g['depth_to'].max() - g['depth_from'].min()), include_groups=False)
        print(f"    钻孔深度: min={hole_depth.min():.1f}m, max={hole_depth.max():.1f}m, "
              f"mean={hole_depth.mean():.1f}m")

    # 标高
    if 'elevation' in s1.columns:
        print(f"\n  --- 标高 ---")
        print(f"    范围: {s1['elevation'].min():.1f} ~ {s1['elevation'].max():.1f} m")
        print(f"    均值: {s1['elevation'].mean():.1f} m")

    # 见底
    if 'gone' in s1.columns:
        gone_counts = s1['gone'].value_counts()
        print(f"\n  --- 见底状态 ---")
        print(f"    已见底(gone=1): {gone_counts.get(1, 0)} 段")
        print(f"    未见底(gone=0): {gone_counts.get(0, 0)} 段")

    # 颜色
    if 'color' in s1.columns:
        color_counts = s1['color'].value_counts()
        print(f"\n  --- 颜色分布 (Top 10) ---")
        for c, v in color_counts.head(10).items():
            print(f"    {c}: {v} 段 ({100*v/n_rows:.1f}%)")

    # 粒度
    if 'grain_size' in s1.columns:
        grain_counts = s1['grain_size'].value_counts()
        print(f"\n  --- 粒度分布 ---")
        for g, v in grain_counts.items():
            print(f"    {g}: {v} 段 ({100*v/n_rows:.1f}%)")

    # 矿化
    if 'mineralized' in s1.columns:
        min_mask = s1['mineralized'] > 0
        n_min_seg = int(min_mask.sum())
        n_min_holes = s1[min_mask]['hole_id'].nunique()
        total_min = s1['mineralized'].sum()
        print(f"\n  --- 矿化统计 ---")
        print(f"    矿化段数: {n_min_seg}/{n_rows} ({100*n_min_seg/n_rows:.1f}%)")
        print(f"    含矿钻孔: {n_min_holes}/{n_holes} ({100*n_min_holes/n_holes:.1f}%)")
        print(f"    总矿化厚度: {total_min:.2f} m")
        if n_min_seg > 0:
            min_vals = s1.loc[min_mask, 'mineralized']
            print(f"    矿化厚度: min={min_vals.min():.2f}m, max={min_vals.max():.2f}m, "
                  f"mean={min_vals.mean():.2f}m, median={min_vals.median():.2f}m")

    # ── 岩性分类统计 ──
    lith_class = None
    if 'grain_size' in s1.columns or 'rock_type' in s1.columns:
        grain_col = 'grain_size' if 'grain_size' in s1.columns else 'rock_type'
        rock_col = 'rock_type' if 'rock_type' in s1.columns else None
        s1['_lith_class'] = s1.apply(
            lambda r: _classify_lith(r.get(grain_col), r.get(rock_col)), axis=1)
        s1 = s1[s1['_lith_class'].notna()].copy()
        lith_class = s1['_lith_class'].value_counts()
        print(f"\n  --- 岩性分类 ---")
        for lk in ['sandstone', 'mudstone', 'siltstone']:
            cnt = lith_class.get(lk, 0)
            print(f"    {lk}: {cnt} 段 ({100*cnt/max(n_rows,1):.1f}%)")

    # ── 矿化厚度统计 ──
    min_thick_stats = None
    if 'mineralized' in s1.columns and 'depth_from' in s1.columns:
        min_mask = s1['mineralized'] > 0
        if min_mask.any():
            min_thicks = s1.loc[min_mask, 'mineralized']
            # 厚度分级: <2m 薄, 2-5m 中, >5m 厚
            thin = (min_thicks < 2).sum()
            mid = ((min_thicks >= 2) & (min_thicks < 5)).sum()
            thick_n = (min_thicks >= 5).sum()
            min_thick_stats = {'薄(<2m)': thin, '中(2-5m)': mid, '厚(>5m)': thick_n}
            print(f"\n  --- 矿化厚度分级 ---")
            for k, v in min_thick_stats.items():
                print(f"    {k}: {v} 段")

    # ── 出图: 2×2 面板 ──
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    def _add_labels(ax, rects, fmt='d'):
        for r in rects:
            w = r.get_width()
            if w > 0:
                label = f'{int(w)}' if fmt == 'd' else f'{w:.1f}'
                ax.annotate(label, xy=(w, r.get_y() + r.get_height()/2),
                            xytext=(3, 0), textcoords='offset points',
                            ha='left', va='center', fontsize=8)

    # 图1: 矿区段数+钻孔数 (带数值标注)
    ax = axes[0, 0]
    if 'mining_area' in s1.columns:
        areas_s = s1['mining_area'].value_counts().sort_index()
        hole_per_area = s1.groupby('mining_area')['hole_id'].nunique()
        x = np.arange(len(areas_s))
        w = 0.35
        b1 = ax.bar(x - w/2, areas_s.values, w, label='段数', color='#3498db',
                     edgecolor='black', linewidth=0.3)
        ax_twin = ax.twinx()
        b2 = ax_twin.bar(x + w/2, [hole_per_area.get(a, 0) for a in areas_s.index], w,
                          label='钻孔数', color='#e74c3c', edgecolor='black', linewidth=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels([f'矿区{a}' for a in areas_s.index])
        ax.set_ylabel('段数', fontsize=11)
        ax_twin.set_ylabel('钻孔数', fontsize=11)
        ax.set_title('矿区段数与钻孔数', fontsize=13)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax_twin.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9)
    else:
        ax.text(0.5, 0.5, '无矿区列', ha='center', va='center', transform=ax.transAxes)

    # 图2: 岩性分类+颜色分布 (堆叠)
    ax = axes[0, 1]
    plot_items = []
    if lith_class is not None and len(lith_class) > 0:
        lith_labels = {'sandstone': '砂岩', 'mudstone': '泥岩', 'siltstone': '粉砂岩'}
        names = [lith_labels.get(lk, lk) for lk in lith_class.index]
        vals = lith_class.values
        colors_bar = ['#f1c40f', '#95a5a6', '#3498db', '#bdc3c7']
        b = ax.bar(names, vals, color=colors_bar[:len(names)], edgecolor='black', linewidth=0.3)
        plot_items.append('岩性')
    elif 'color' in s1.columns:
        top_colors = s1['color'].value_counts().head(8)
        b = ax.bar(top_colors.index.astype(str), top_colors.values,
                    color=plt.cm.tab10(np.linspace(0, 1, 8)), edgecolor='black', linewidth=0.3)
        plot_items.append('颜色')
    ax.set_ylabel('段数', fontsize=11)
    ax.set_title('岩性分类统计' if '岩性' in plot_items else '颜色分布', fontsize=13)
    ax.tick_params(axis='x', rotation=30)

    # 图3: 颜色+矿化厚度 (合并到左下)
    ax = axes[1, 0]
    if 'color' in s1.columns:
        top_colors = s1['color'].value_counts().head(10)
        b = ax.barh(range(len(top_colors)), top_colors.values,
                     color=plt.cm.tab10(np.linspace(0, 1, 10)),
                     edgecolor='black', linewidth=0.3)
        for i, (r, v) in enumerate(zip(b, top_colors.values)):
            ax.annotate(str(v), xy=(v, i), xytext=(3, 0),
                        textcoords='offset points', ha='left', va='center', fontsize=8)
        ax.set_yticks(range(len(top_colors)))
        ax.set_yticklabels([str(c)[:8] for c in top_colors.index])
        ax.set_xlabel('段数', fontsize=11)
        ax.set_title(f'颜色分布 Top 10 (共{len(s1["color"].unique())}种)', fontsize=13)
        ax.invert_yaxis()
    elif min_thick_stats is not None:
        names = list(min_thick_stats.keys())
        vals = list(min_thick_stats.values())
        b = ax.bar(names, vals, color=['#f39c12', '#e67e22', '#e74c3c'],
                    edgecolor='black', linewidth=0.3)
        ax.set_ylabel('段数', fontsize=11)
        ax.set_title('矿化厚度分级', fontsize=13)
    else:
        ax.text(0.5, 0.5, '无颜色/矿化数据', ha='center', va='center', transform=ax.transAxes)

    # 图4: 矿化厚度分布 (直方图) 或 矿化深度分布
    ax = axes[1, 1]
    if 'mineralized' in s1.columns and min_mask.any():
        min_vals = s1.loc[min_mask, 'mineralized']
        min_vals_plot = min_vals[min_vals < min_vals.quantile(0.95)]
        ax.hist(min_vals_plot, bins=30, color='#e74c3c', edgecolor='black', linewidth=0.3, alpha=0.8)
        ax.axvline(min_vals.median(), color='blue', linestyle='--', linewidth=1.5,
                    label=f'中位数={min_vals.median():.2f}m')
        ax.axvline(min_vals.mean(), color='green', linestyle='--', linewidth=1.5,
                    label=f'均值={min_vals.mean():.2f}m')
        ax.set_xlabel('矿化厚度 (m)', fontsize=11)
        ax.set_ylabel('频数', fontsize=11)
        ax.set_title(f'矿化厚度分布 (n={int(min_mask.sum())})', fontsize=13)
        ax.legend(fontsize=9)
    elif 'depth_from' in s1.columns and 'depth_to' in s1.columns:
        thick = seg_thick[seg_thick < seg_thick.quantile(0.99)]
        ax.hist(thick, bins=50, color='#2ecc71', edgecolor='black', linewidth=0.3, alpha=0.8)
        ax.set_xlabel('段厚度 (m)', fontsize=11)
        ax.set_ylabel('频数', fontsize=11)
        ax.set_title('岩性段厚度分布 (去尾1%)', fontsize=13)
    else:
        ax.text(0.5, 0.5, '无数据', ha='center', va='center', transform=ax.transAxes)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'drillhole_stats.png'), dpi=150)
    plt.close(fig)
    print(f"  钻井统计图 → {OUT_DIR}/drillhole_stats.png")

    # ── 单独: 钻孔位置图 ──
    if 'x' in s1.columns and 'y' in s1.columns:
        fig2, ax2 = plt.subplots(figsize=(12, 10))
        hole_coords = s1.groupby('hole_id')[['x', 'y']].first()
        has_ore = np.zeros(len(hole_coords), dtype=bool)
        if 'mineralized' in s1.columns:
            ore_holes = set(s1[s1['mineralized'] > 0]['hole_id'].unique())
            has_ore = np.array([h in ore_holes for h in hole_coords.index])
        colors_loc = ['#e74c3c' if ore else '#3498db' for ore in has_ore]
        ax2.scatter(hole_coords['x'], hole_coords['y'], c=colors_loc, s=80,
                    edgecolors='black', linewidth=0.5, alpha=0.85)
        # 标注矿区
        if 'mining_area' in s1.columns:
            hole_area = s1.groupby('hole_id')['mining_area'].first()
            for hid in hole_coords.index:
                ax2.annotate(f'A{hole_area[hid]}', (hole_coords.loc[hid, 'x'],
                             hole_coords.loc[hid, 'y']), fontsize=7, alpha=0.7,
                             textcoords="offset points", xytext=(5, 5))
        ax2.set_xlabel('X', fontsize=12)
        ax2.set_ylabel('Y', fontsize=12)
        ax2.set_title(f'钻孔位置分布 (n={len(hole_coords)}, '
                      f'红=含矿{has_ore.sum()}, 蓝=无矿{(~has_ore).sum()})', fontsize=13)
        ax2.xaxis.set_major_formatter(FormatStrFormatter('%d'))
        ax2.yaxis.set_major_formatter(FormatStrFormatter('%d'))
        from matplotlib.lines import Line2D
        ax2.legend(handles=[
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c',
                    markersize=10, label=f'含矿 ({has_ore.sum()})'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498db',
                    markersize=10, label=f'无矿 ({(~has_ore).sum()})'),
        ], fontsize=10, loc='upper right')
        fig2.savefig(os.path.join(OUT_DIR, 'drillhole_locations.png'), dpi=150)
        plt.close(fig2)
        print(f"  钻孔位置图 → {OUT_DIR}/drillhole_locations.png")

    return s1


# ==============================================================================
# 2. 铁染数据统计
# ==============================================================================

def stats_iron(excel_path):
    """统计铁染异常数据."""
    print("  2. 铁染数据统计 (Sheet4)")

    try:
        s4 = pd.read_excel(excel_path, sheet_name='Sheet4')
    except Exception as e:
        print(f"  Sheet4 读取失败: {e}")
        return None

    print(f"  Sheet4 列: {list(s4.columns)}")
    print(f"  总行数: {len(s4)}")

    # 智能检测数值列: 跳过非数值列
    numeric_cols = [c for c in s4.columns if pd.api.types.is_numeric_dtype(s4[c])]
    x_col, y_col, val_col = None, None, None
    for c in numeric_cols:
        cl = str(c).strip().lower()
        if x_col is None and 'x' in cl:
            x_col = c
        elif y_col is None and 'y' in cl:
            y_col = c
        elif val_col is None and ('value' in cl or '值' in c or '异常' in c or '铁' in c or 'grid' in cl):
            val_col = c
    if x_col is None and len(numeric_cols) >= 1:
        x_col = numeric_cols[0]
    if y_col is None and len(numeric_cols) >= 2:
        y_col = numeric_cols[1]
    if val_col is None and len(numeric_cols) >= 3:
        val_col = numeric_cols[2]

    print(f"  数值列: {numeric_cols}")
    print(f"  坐标列: X='{x_col}', Y='{y_col}', 值='{val_col}'")
    if x_col:
        print(f"    X 范围: {s4[x_col].min():.1f} ~ {s4[x_col].max():.1f}")
    if y_col:
        print(f"    Y 范围: {s4[y_col].min():.1f} ~ {s4[y_col].max():.1f}")
    if val_col:
        vals = s4[val_col].dropna()
        print(f"    值统计: min={vals.min():.4f}, max={vals.max():.4f}, "
              f"mean={vals.mean():.4f}, std={vals.std():.4f}")
        # 分级: 2=低异常, 3=中异常, 4=高异常
        low_v = (vals < vals.quantile(0.33)).sum()
        mid_v = ((vals >= vals.quantile(0.33)) & (vals < vals.quantile(0.67))).sum()
        high_v = (vals >= vals.quantile(0.67)).sum()
        print(f"    分类: 低异常(2)={low_v}, 中异常(3)={mid_v}, 高异常(4)={high_v}")

    # ── 出图 ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    if x_col and y_col:
        ax = axes[0]
        if val_col and len(s4[val_col].dropna()) > 0:
            vv = s4[val_col].fillna(s4[val_col].median())
            q33, q67 = vv.quantile(0.33), vv.quantile(0.67)
            cat = np.select([vv < q33, vv < q67], [2, 3], default=4)
            cmap = matplotlib.colors.ListedColormap(['#f1c40f', '#e67e22', '#e74c3c'])
            sc = ax.scatter(s4[x_col], s4[y_col], c=cat, s=15, cmap=cmap,
                             edgecolors='black', linewidth=0.2, alpha=0.8, vmin=2, vmax=4)
        else:
            sc = ax.scatter(s4[x_col], s4[y_col], c='red', s=15,
                             edgecolors='black', linewidth=0.2, alpha=0.8)
        ax.set_xlabel('X', fontsize=11)
        ax.set_ylabel('Y', fontsize=11)
        ax.set_title(f'铁染异常点分布 (n={len(s4)})', fontsize=13)
        # UTM 坐标: 纯数字, 无科学计数法
        ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))
        if val_col:
            cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, ticks=[2, 3, 4])
            cbar.ax.set_yticklabels(['低(2)', '中(3)', '高(4)'])
            cbar.set_label('异常等级', fontsize=9)

    ax = axes[1]
    if val_col and len(s4[val_col].dropna()) > 0:
        vals_clean = s4[val_col].dropna()
        print(f"    铁染值有效数据: {len(vals_clean)} 点, range=[{vals_clean.min():.4f}, {vals_clean.max():.4f}]")
        # 分级柱状图
        q33_v, q67_v = vals_clean.quantile(0.33), vals_clean.quantile(0.67)
        cat_counts = [
            (vals_clean < q33_v).sum(),
            ((vals_clean >= q33_v) & (vals_clean < q67_v)).sum(),
            (vals_clean >= q67_v).sum(),
        ]
        cat_labels = [f'低异常(2)\n<{q33_v:.2f}', f'中异常(3)\n{q33_v:.2f}-{q67_v:.2f}',
                       f'高异常(4)\n>{q67_v:.2f}']
        colors_bar = ['#f1c40f', '#e67e22', '#e74c3c']
        b = ax.bar(cat_labels, cat_counts, color=colors_bar, edgecolor='black', linewidth=0.3)
        for r, v in zip(b, cat_counts):
            ax.annotate(str(v), xy=(r.get_x() + r.get_width()/2, r.get_height()),
                        xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)
        ax.set_ylabel('点数', fontsize=11)
        ax.set_title(f'铁染异常分级 (n={len(vals_clean)})', fontsize=13)
    else:
        ax.text(0.5, 0.5, '无数值列', ha='center', va='center', transform=ax.transAxes)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'iron_stats.png'), dpi=150)
    plt.close(fig)
    print(f"  铁染统计图 → {OUT_DIR}/iron_stats.png")

    return s4


# ==============================================================================
# 3. 氡气数据统计
# ==============================================================================

def stats_radon(excel_path):
    """统计氡气数据."""
    print("  3. 氡气数据统计 (Sheet5)")

    try:
        s5 = pd.read_excel(excel_path, sheet_name='Sheet5')
    except Exception as e:
        print(f"  Sheet5 读取失败: {e}")
        return None

    print(f"  Sheet5 列: {list(s5.columns)}")
    print(f"  总行数: {len(s5)}")

    # 智能检测数值列: 跳过非数值列
    numeric_cols = [c for c in s5.columns if pd.api.types.is_numeric_dtype(s5[c])]
    x_col, y_col, val_col = None, None, None
    for c in numeric_cols:
        cl = str(c).strip().lower()
        if x_col is None and 'x' in cl:
            x_col = c
        elif y_col is None and 'y' in cl:
            y_col = c
        elif val_col is None and ('value' in cl or '值' in c or '氡' in c or 'radon' in cl or 'grid' in cl):
            val_col = c
    # 兜底: 按位置取数值列
    if x_col is None and len(numeric_cols) >= 1:
        x_col = numeric_cols[0]
    if y_col is None and len(numeric_cols) >= 2:
        y_col = numeric_cols[1]
    if val_col is None and len(numeric_cols) >= 3:
        val_col = numeric_cols[2]

    print(f"  数值列: {numeric_cols}")
    print(f"  坐标列: X='{x_col}', Y='{y_col}', 值='{val_col}'")
    if x_col:
        print(f"    X 范围: {s5[x_col].min():.1f} ~ {s5[x_col].max():.1f}")
    if y_col:
        print(f"    Y 范围: {s5[y_col].min():.1f} ~ {s5[y_col].max():.1f}")
    if val_col:
        vals = s5[val_col].dropna()
        print(f"    值统计: min={vals.min():.4f}, max={vals.max():.4f}, "
              f"mean={vals.mean():.4f}, std={vals.std():.4f}")
        print(f"    P10={np.percentile(vals, 10):.4f}, P50={np.percentile(vals, 50):.4f}, "
              f"P90={np.percentile(vals, 90):.4f}")
        low_v = (vals < vals.quantile(0.33)).sum()
        mid_v = ((vals >= vals.quantile(0.33)) & (vals < vals.quantile(0.67))).sum()
        high_v = (vals >= vals.quantile(0.67)).sum()
        print(f"    分类: 低(2)={low_v}, 中(3)={mid_v}, 高(4)={high_v}")

    # ── 出图 ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    if x_col and y_col:
        ax = axes[0]
        sc = ax.scatter(s5[x_col], s5[y_col], c=s5[val_col] if val_col else 'purple',
                         s=15, cmap='plasma', edgecolors='black', linewidth=0.2, alpha=0.8)
        ax.set_xlabel('X', fontsize=11)
        ax.set_ylabel('Y', fontsize=11)
        ax.set_title(f'氡气测点分布 (n={len(s5)})', fontsize=13)
        ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))
        if val_col:
            plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04).set_label('氡气值', fontsize=10)

    ax = axes[1]
    if val_col:
        vals_clean = s5[val_col].dropna()
        q33_v, q67_v = vals_clean.quantile(0.33), vals_clean.quantile(0.67)
        cat_counts = [
            (vals_clean < q33_v).sum(),
            ((vals_clean >= q33_v) & (vals_clean < q67_v)).sum(),
            (vals_clean >= q67_v).sum(),
        ]
        cat_labels = [f'低(2)\n<{q33_v:.2f}', f'中(3)\n{q33_v:.2f}-{q67_v:.2f}',
                       f'高(4)\n>{q67_v:.2f}']
        b = ax.bar(cat_labels, cat_counts, color=['#d5b8d5', '#9b59b6', '#6c3483'],
                    edgecolor='black', linewidth=0.3)
        for r, v in zip(b, cat_counts):
            ax.annotate(str(v), xy=(r.get_x() + r.get_width()/2, r.get_height()),
                        xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)
        ax.set_ylabel('点数', fontsize=11)
        ax.set_title(f'氡气分级 (n={len(vals_clean)})', fontsize=13)
    else:
        ax.text(0.5, 0.5, '无数值列', ha='center', va='center', transform=ax.transAxes)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'radon_stats.png'), dpi=150)
    plt.close(fig)
    print(f"  氡气统计图 → {OUT_DIR}/radon_stats.png")

    return s5


# ==============================================================================
# 4. 铀矿接受量统计 (Sheet7)
# ==============================================================================

def stats_uranium_ref(excel_path):
    """统计铀矿接受量参考网格."""
    print("  4. 铀矿接受量统计 (Sheet7)")

    try:
        s7 = pd.read_excel(excel_path, sheet_name='Sheet7')
    except Exception as e:
        print(f"  Sheet7 读取失败: {e}")
        return None

    print(f"  Sheet7 列: {list(s7.columns)}")
    print(f"  总点数: {len(s7)}")

    x_col, y_col, val_col = None, None, None
    for c in s7.columns:
        cl = str(c).strip().upper()
        if cl == 'X':
            x_col = c
        elif cl == 'Y':
            y_col = c
        elif 'grid' in cl.lower() or 'code' in cl.lower() or '接受' in c or '值' in c:
            val_col = c
    if x_col is None and len(s7.columns) >= 1:
        x_col = s7.columns[0]
    if y_col is None and len(s7.columns) >= 2:
        y_col = s7.columns[1]
    if val_col is None and len(s7.columns) >= 3:
        val_col = s7.columns[2]

    print(f"  坐标列: X={x_col}, Y={y_col}, 值={val_col}")
    n_points = len(s7)

    if val_col:
        vals = s7[val_col].dropna()
        print(f"\n  --- 铀矿接受量分布 ---")
        print(f"    有效点数: {len(vals)}/{n_points}")
        print(f"    min={vals.min():.6f}, max={vals.max():.6f}")
        print(f"    mean={vals.mean():.6f}, std={vals.std():.6f}")
        print(f"    P50={np.percentile(vals, 50):.6f}, P90={np.percentile(vals, 90):.6f}")

        # 分类统计
        low = (vals >= 0.02) & (vals < 0.20)
        mid = (vals >= 0.20) & (vals < 0.44)
        high = (vals >= 0.44) & (vals < 0.6765)
        top = (vals >= 0.6765)
        total = len(vals)
        print(f"\n  --- 分类统计 ---")
        print(f"    低概率  (0.02-0.20):    {low.sum():,} ({100*low.sum()/total:.1f}%)")
        print(f"    中等    (0.20-0.44):    {mid.sum():,} ({100*mid.sum()/total:.1f}%)")
        print(f"    较高    (0.44-0.6765):  {high.sum():,} ({100*high.sum()/total:.1f}%)")
        print(f"    高概率  (>0.6765):      {top.sum():,} ({100*top.sum()/total:.1f}%)")

    # ── 出图 ──
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 空间分布 (栅格化)
    if x_col and y_col and val_col:
        ax = axes[0, 0]
        nx, ny = 150, 150
        xv = np.linspace(s7[x_col].min(), s7[x_col].max(), nx)
        yv = np.linspace(s7[y_col].min(), s7[y_col].max(), ny)
        gx, gy = np.meshgrid(xv, yv)
        grid = griddata(s7[[x_col, y_col]].values, s7[val_col].values,
                        (gx, gy), method='linear')
        grid = np.nan_to_num(grid, nan=0.0)
        im = ax.imshow(grid, cmap='YlOrRd', aspect='equal', origin='lower',
                        extent=[s7[x_col].min(), s7[x_col].max(),
                                s7[y_col].min(), s7[y_col].max()])
        ax.set_xlabel('X', fontsize=10)
        ax.set_ylabel('Y', fontsize=10)
        ax.set_title(f'铀矿接受量空间分布 (n={n_points:,})', fontsize=12)
        ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label('grid_code', fontsize=9)

    # 直方图
    if val_col:
        ax = axes[0, 1]
        vals_clean = s7[val_col].dropna()
        vals_plot = vals_clean[vals_clean > 0]
        ax.hist(vals_plot, bins=80, color='#e74c3c', edgecolor='black', linewidth=0.2, alpha=0.8)
        for th, ls, label in [(0.02, '--', '0.02'), (0.20, '--', '0.20'),
                                (0.44, '--', '0.44'), (0.6765, '-', '0.6765')]:
            ax.axvline(th, color='blue', linestyle=ls, linewidth=1, alpha=0.7)
        ax.set_xlabel('grid_code', fontsize=11)
        ax.set_ylabel('频数', fontsize=11)
        ax.set_title(f'铀矿接受量分布 (n={len(vals_plot):,})', fontsize=12)

        # 分类饼图
        ax = axes[1, 0]
        cat_labels = ['低 (0.02-0.20)', '中 (0.20-0.44)', '较高 (0.44-0.68)', '高 (>0.68)']
        cat_vals = [low.sum(), mid.sum(), high.sum(), top.sum()]
        colors_pie = ['#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
        ax.pie(cat_vals, labels=cat_labels, autopct='%1.1f%%', colors=colors_pie,
                explode=(0, 0, 0, 0.05), startangle=90, textprops={'fontsize': 9})
        ax.set_title(f'铀矿接受量分类占比', fontsize=12)

        # 累计分布
        ax = axes[1, 1]
        sorted_vals = np.sort(vals_plot)
        cumulative = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
        ax.plot(sorted_vals, cumulative * 100, 'b-', linewidth=2)
        ax.set_xlabel('grid_code', fontsize=11)
        ax.set_ylabel('累计百分比 (%)', fontsize=11)
        ax.set_title('铀矿接受量累计分布', fontsize=12)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'uranium_stats.png'), dpi=150)
    plt.close(fig)
    print(f"  铀矿统计图 → {OUT_DIR}/uranium_stats.png")

    return s7


# ==============================================================================
# 5. 综合汇总
# ==============================================================================

def print_summary(stats):
    """打印综合汇总."""
    print("  数据源综合汇总")
    for k, v in stats.items():
        print(f"  {k}: {v}")


# ==============================================================================
# 主入口
# ==============================================================================

def main(excel_path=None, out_dir=None):
    global OUT_DIR
    if out_dir:
        OUT_DIR = out_dir
    os.makedirs(OUT_DIR, exist_ok=True)

    if excel_path is None:
        excel_path = DEFAULT_EXCEL

    if not os.path.exists(excel_path):
        alt_paths = [
            os.path.join(SCRIPT_DIR, "data", "drillhole.xlsx"),
            os.path.join(SCRIPT_DIR, "drillhole.xlsx"),
        ]
        for ap in alt_paths:
            if os.path.exists(ap):
                excel_path = ap
                break
        else:
            print(f"错误: 找不到数据文件 {excel_path}")
            print("请用 --excel 指定路径")
            return

    print("  ACAWLR 数据源统计分析")
    print(f"  文件: {excel_path}")

    # Sheet 列表
    xl = pd.ExcelFile(excel_path)
    print(f"\n  Excel Sheets: {xl.sheet_names}")

    summary = {}

    # 1. 钻井
    s1 = stats_drillhole(excel_path)
    if s1 is not None:
        n_holes = s1['hole_id'].nunique() if 'hole_id' in s1.columns else 0
        n_segs = len(s1)
        summary['钻井数'] = n_holes
        summary['岩性段数'] = n_segs
        if 'mineralized' in s1.columns:
            summary['含矿孔'] = s1[s1['mineralized'] > 0]['hole_id'].nunique()
            summary['矿化段数'] = int((s1['mineralized'] > 0).sum())
            summary['总矿化厚度(m)'] = f"{s1['mineralized'].sum():.2f}"

    # 2. 铁染
    s4 = stats_iron(excel_path)
    summary['铁染异常点数'] = len(s4) if s4 is not None else 'N/A'

    # 3. 氡气
    s5 = stats_radon(excel_path)
    summary['氡气测点数'] = len(s5) if s5 is not None else 'N/A'

    # 4. 铀接受量
    s7 = stats_uranium_ref(excel_path)
    summary['铀矿接受量(Sheet7)'] = f"{len(s7):,}点" if s7 is not None else 'N/A'

    print_summary(summary)
    print(f"\n  所有图表 → {OUT_DIR}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ACAWLR 数据源统计分析')
    parser.add_argument('--excel', type=str, default=None, help='钻孔编录 Excel 路径')
    parser.add_argument('--out', type=str, default=None, help='输出目录')
    args = parser.parse_args()
    main(excel_path=args.excel, out_dir=args.out)
