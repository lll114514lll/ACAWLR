"""
ACAWLR 地层/断层/矿区可视化模块

新增:
  - 标高感知的3D钻井轨迹可视化 (z_absolute = elevation - depth)
  - 3D断层平面渲染
  - 矿区对比分析
  - 断层距离分布
  - 岩性段-断层距离量化图
"""

import numpy as np
import pandas as pd
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.ticker import ScalarFormatter


def _format_axes_utm(ax):
    """统一 3D 坐标轴格式: UTM 米, 无科学计数法."""
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.ticklabel_format(style='plain', axis='both', useOffset=False)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ==============================================================================
# 标高感知的3D钻井轨迹可视化
# ==============================================================================

def plot_elevation_drillholes(drillhole_df,
                               save_path=None, elev=30, azim=-60,
                               title=None):
    """
    标高感知的3D钻井轨迹图 — 使用 z_absolute = elevation - depth。

    参数:
      drillhole_df: DataFrame, 需含 hole_id, x, y, z_absolute, mineralized
      save_path: 保存路径
      elev, azim: 3D视角
      title: 图标题
    """
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制每口钻井
    hole_ids = drillhole_df['hole_id'].unique()
    colors = plt.cm.tab20(np.linspace(0, 1, len(hole_ids)))

    for i, hid in enumerate(hole_ids):
        hole_data = drillhole_df[drillhole_df['hole_id'] == hid].sort_values('z_absolute')
        if len(hole_data) < 2:
            continue

        x = hole_data['x'].values
        y = hole_data['y'].values
        z = hole_data['z_absolute'].values
        min_flag = hole_data['mineralized'].values if 'mineralized' in hole_data else np.zeros(len(hole_data))

        # 钻井轨迹线
        ax.plot(x, y, z, color=colors[i], linewidth=1.5, alpha=0.7, label=f'{hid}')

        # 矿化段高亮
        if min_flag.sum() > 0:
            ax.scatter(x[min_flag > 0], y[min_flag > 0], z[min_flag > 0],
                       color='red', s=40, marker='^', edgecolors='darkred',
                       linewidth=0.5, zorder=5)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)\n(标高感知: z_absolute = elevation - depth)')
    ax.set_title(title or '钻井轨迹')

    _format_axes_utm(ax)
    ax.set_xlabel('X'); ax.set_ylabel('Y')

    if len(hole_ids) <= 10:
        ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))

    ax.view_init(elev=elev, azim=azim)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"  标高钻井图已保存: {save_path}")

    return fig



# ==============================================================================
# 矿区对比分析
# ==============================================================================

def plot_mining_area_comparison(area_results, save_path=None, title=None):
    """
    矿区对比分析 — 各矿区预测指标对比。

    参数:
      area_results: dict {area_name: {'metrics': ProspectMetrics, ...}}
      save_path: 保存路径
    """
    if not area_results:
        print("  没有矿区结果用于对比")
        return None

    area_names = list(area_results.keys())
    n_areas = len(area_names)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. AUC 对比
    ax = axes[0, 0]
    aucs = [area_results[a]['metrics'].auc for a in area_names]
    colors = plt.cm.Set2(np.linspace(0, 1, n_areas))
    bars = ax.bar(area_names, aucs, color=colors, edgecolor='gray')
    for bar, v in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{v:.3f}', ha='center', fontsize=10, fontweight='bold')
    ax.set_ylabel('AUC')
    ax.set_title('各矿区 AUC 对比')
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis='y')

    # 2. F1 对比
    ax = axes[0, 1]
    f1s = [area_results[a]['metrics'].f1 for a in area_names]
    bars = ax.bar(area_names, f1s, color=colors, edgecolor='gray')
    for bar, v in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{v:.3f}', ha='center', fontsize=10, fontweight='bold')
    ax.set_ylabel('F1 Score')
    ax.set_title('各矿区 F1 对比')
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis='y')

    # 3. Precision/Recall 双柱
    ax = axes[1, 0]
    x_pos = np.arange(n_areas)
    width = 0.35
    precisions = [area_results[a]['metrics'].precision for a in area_names]
    recalls = [area_results[a]['metrics'].recall for a in area_names]
    ax.bar(x_pos - width / 2, precisions, width, label='Precision',
           color='steelblue', edgecolor='gray')
    ax.bar(x_pos + width / 2, recalls, width, label='Recall',
           color='coral', edgecolor='gray')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(area_names)
    ax.set_ylabel('Score')
    ax.set_title('Precision vs Recall')
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # 4. 样本量对比
    ax = axes[1, 1]
    n_samples = []
    n_positive = []
    for a in area_names:
        r = area_results[a]
        # 多种数据源兼容: y_pred/y_true 直接存在, 或从 test_df_viz 获取
        if 'y_pred' in r:
            n_samples.append(len(r['y_pred']))
        elif 'test_df_viz' in r and 'prediction' in r['test_df_viz'].columns:
            n_samples.append(len(r['test_df_viz']))
        else:
            n_samples.append(0)
        if 'y_true' in r:
            n_pos_val = int(r['y_true'].sum()) if hasattr(r['y_true'], 'sum') else 0
        elif 'test_df_viz' in r and 'target' in r['test_df_viz'].columns:
            n_pos_val = int(r['test_df_viz']['target'].sum())
        else:
            n_pos_val = 0
        n_positive.append(n_pos_val)
    ax.bar(area_names, n_samples, color='lightgray', edgecolor='gray', label='总样本')
    ax.bar(area_names, n_positive, color='gold', edgecolor='darkorange', label='正样本')
    ax.set_ylabel('样本数')
    ax.set_title('各矿区数据量')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle(title or '矿区对比分析', fontweight='bold', fontsize=14)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"  矿区对比图已保存: {save_path}")

    return fig


# ==============================================================================
# 地层柱状图 (单井)
# ==============================================================================

def plot_stratigraphic_column(strat_column, save_path=None):
    """
    绘制单口钻井的地层柱状图 — 标高感知。

    参数:
      strat_column: StratigraphicColumn 实例
      save_path: 保存路径
    """
    if not strat_column.segments:
        return None

    segments = strat_column.segments

    fig, ax = plt.subplots(figsize=(6, 10))

    for i, seg in enumerate(segments):
        z_top = seg['z_top']
        z_bottom = seg['z_bottom']
        thickness = seg['thickness']
        lith = seg['lithology']
        mineralized = seg['mineralized']

        # 岩性颜色映射
        if mineralized:
            color = 'red'
            hatch = '//'
        else:
            color_map = {
                '砂岩': 'gold', '粗砂岩': 'darkgoldenrod', '中砂岩': 'goldenrod',
                '细砂岩': 'khaki', '粉砂岩': 'darkkhaki', '泥岩': 'gray',
                '砾岩': 'saddlebrown', '炭': 'black', '碳质泥岩': 'dimgray',
                '砂砾岩': 'peru', '粗砾岩': 'sienna',
            }
            color = color_map.get(lith, 'lightblue')
            hatch = ''

        ax.bar(0, thickness, bottom=z_bottom, width=0.6, color=color,
               edgecolor='black', linewidth=0.5, hatch=hatch)

        # 岩性标签
        ax.text(0.35, (z_top + z_bottom) / 2, lith,
                fontsize=8, verticalalignment='center')

    ax.set_ylabel('绝对高程 Z (m)')
    ax.set_title(f'地层柱状: {strat_column.hole_id}\n'
                 f'孔口标高={strat_column.elevation:.1f}m, '
                 f'总深度={strat_column.total_depth:.1f}m')
    ax.set_xlim(-0.5, 0.8)
    ax.set_xticks([])
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150)

    return fig


def plot_multi_column_comparison(strat_columns, save_path=None, title=None):
    """
    多口钻井地层柱状对比 — 标高对齐。

    参数:
      strat_columns: list of StratigraphicColumn
      save_path: 保存路径
    """
    if not strat_columns:
        return None

    n_cols = min(len(strat_columns), 8)
    fig, axes = plt.subplots(1, n_cols, figsize=(3 * n_cols, 10),
                             sharey=True, squeeze=False)

    for idx, col in enumerate(strat_columns[:n_cols]):
        ax = axes[0, idx]
        for seg in col.segments:
            z_top = seg['z_top']
            z_bottom = seg['z_bottom']
            thickness = seg['thickness']
            mineralized = seg['mineralized']
            color = 'red' if mineralized else 'steelblue'
            ax.bar(0, thickness, bottom=z_bottom, width=0.5, color=color,
                   edgecolor='black', linewidth=0.3)
        ax.set_title(f'{col.hole_id}\n({col.elevation:.0f}m)', fontsize=8)
        ax.set_xticks([])
        ax.grid(True, alpha=0.3, axis='y')

    axes[0, 0].set_ylabel('绝对高程 Z (m)')
    fig.suptitle(title or '多井地层柱状对比 (标高对齐)', fontweight='bold')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150)

    return fig


# ==============================================================================
# 断层平面+钻井综合可视化
# ==============================================================================

