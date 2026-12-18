import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter, FormatStrFormatter
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from ..cli_logging import vprint

# Per-subdivision thickness diagnostics are noisy when run_example probes many
# groups in one pass.  They are hidden by default and only shown for debugging
# when ACAWLR_VERBOSE_THICKNESS=1 is set.
_THICK_LOGGING = os.environ.get(
    'ACAWLR_VERBOSE_THICKNESS', '0').strip().lower() in {'1', 'true', 'yes'}


def _format_axes_utm(ax):
    """统一坐标轴格式: UTM 米, 无科学计数法 (2D/3D通用)."""
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_formatter(ScalarFormatter(useOffset=False))
    if hasattr(ax, 'zaxis'):
        ax.zaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.ticklabel_format(style='plain', axis='both', useOffset=False)


def _add_equal_colorbar(fig, mappable, ax, width='3%', pad=0.05):
    """添加与 axes 等高的色标带 (替代 shrink 参数)."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    try:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size=width, pad=pad)
        return fig.colorbar(mappable, cax=cax)
    except Exception:
        # 3D axes 回退
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + pad, pos.y0, 0.02, pos.height])
        return fig.colorbar(mappable, cax=cax)
from scipy.ndimage import gaussian_filter
import os

import warnings

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# v0.8.2: 统一厚度色标体系 — 四条路径角色分工 + 同名不同义对照
#
#   路径 1 = 经验/插值基线 (IDW/KDE, 钻孔实测或密度归一化)
#   路径 2 = 纯数学守恒基准 (T=IDW+锚点, softmax比例, 无学习参数)
#   路径 3 = 深度学习主模型 (ASPNN + ThreeLayerConservation, 学习守恒)
#   路径 4 = 精化后处理 (GNNWR 高值体素投影)
#
#   术语对照:
#     thickness              = 实测/守恒重建的物理厚度 (m)
#     equivalent_thickness   = 归一化密度 × 参考厚度 (路径1前景图)
#     conserved_thickness    = T × softmax(r_l) 守恒重建厚度 (路径2/3)
#     model_potential        = 模型概率 × 中位厚度 (路径3矿体潜势)
#     refined_potential      = Σ(dz × gnnwr_pred) GNNWR精化结果 (路径4)
# ==============================================================================

# ── 路径 1 基线色系: 经验/实测数据 (暖大地色) ──
# 氧化: 白→黄→橙→棕 (YlOrBr-like)
_CMAP_PATH1_OXIDIZED = LinearSegmentedColormap.from_list(
    'path1_oxidized',
    ['#ffffff', '#fff7bc', '#fec44f', '#d95f0e', '#993404'], N=256)

# 还原: 白→浅绿→蓝 (GnBu-like)
_CMAP_PATH1_REDUCED = LinearSegmentedColormap.from_list(
    'path1_reduced',
    ['#ffffff', '#e0f3db', '#a8ddb5', '#43a2ca', '#0868ac'], N=256)

# 默认/等效厚度: 白→黄绿→绿
_CMAP_PATH1_DEFAULT = LinearSegmentedColormap.from_list(
    'path1_default',
    ['#ffffff', '#ffffcc', '#c2e699', '#78c679', '#238443'], N=256)

# ── 路径 2/3 守恒厚度色系: 数据→模型 (蓝灰色) ──
# 总厚度场 + 守恒重建厚度: 浅蓝→深蓝
_CMAP_CONSERVED_TOTAL = LinearSegmentedColormap.from_list(
    'conserved_total',
    ['#f7fbff', '#deebf7', '#c6dbef', '#9ecae1', '#6baed6',
     '#4292c6', '#2171b5', '#08519c'], N=256)

# ── 路径 3 模型潜势色系: 深度学习输出 (青→珊瑚, 区别于基线大地色) ──
_CMAP_MODEL_POTENTIAL = LinearSegmentedColormap.from_list(
    'model_potential',
    ['#ffffff', '#e0f3f8', '#a6dcea', '#4eb3d3', '#f46d43',
     '#d73027', '#a50026'], N=256)

# ── 路径 4 GNNWR精化色系: 后处理 (紫红色) ──
_CMAP_REFINED_POTENTIAL = LinearSegmentedColormap.from_list(
    'refined_potential',
    ['#ffffff', '#edf8fb', '#b3cde3', '#8c96c6', '#8856a7',
     '#810f7c'], N=256)

# ── 比例图色系 (0-1) ──
_CMAP_PROPORTION = LinearSegmentedColormap.from_list(
    'proportion',
    ['#ffffff', '#edf8fb', '#b3cde3', '#8c96c6', '#8856a7',
     '#810f7c'], N=256)



# ==============================================================================
# 常量定义
# ==============================================================================

_THICKNESS_KIND_CONFIG = {
    'measured': {
        'label': '实测厚度 (m)',
        'cmap': _CMAP_PATH1_DEFAULT,
        'vmax_round': 5.0,
        'vmax_extra': 0,
        'role': '路径1 数据基底 — 钻孔实测厚度 IDW 插值',
    },
    'equivalent': {
        'label': '等效厚度 (m)',
        'cmap': _CMAP_PATH1_DEFAULT,
        'vmax_round': 5.0,
        'vmax_extra': 0,
        'role': '路径1 经验基线 — 密度归一化 × 参考厚度',
    },
    'conserved_total': {
        'label': '总厚度 (m)',
        'cmap': _CMAP_CONSERVED_TOTAL,
        'vmax_round': 5.0,
        'vmax_extra': 0,
        'role': '路径2/3 守恒基准 — IDW + 锚点修正总厚度场',
    },
    'conserved_lith': {
        'label': '守恒厚度 (m)',
        'cmap': _CMAP_CONSERVED_TOTAL,
        'vmax_round': 5.0,
        'vmax_extra': 0,
        'role': '路径2/3 守恒重建 — t_l = T × softmax(r_l)',
    },
    'model_potential': {
        'label': '模型潜势厚度 (m)',
        'cmap': _CMAP_MODEL_POTENTIAL,
        'vmax_round': 5.0,
        'vmax_extra': 5,
        'role': '路径3 模型输出 — 概率 × 中位厚度',
    },
    'refined_potential': {
        'label': 'GNNWR 精化潜势厚度 (m)',
        'cmap': _CMAP_REFINED_POTENTIAL,
        'vmax_round': 5.0,
        'vmax_extra': 5,
        'role': '路径4 后处理 — Σ(dz × gnnwr_prob)',
    },
    'proportion': {
        'label': '岩性比例',
        'cmap': _CMAP_PROPORTION,
        'vmax_round': None,
        'vmax_extra': 0,
        'role': '路径2/3 比例图 — softmax(p_l), Σ=1',
    },
    # ── 氧化还原子型 (路径1专用) ──
    'measured_oxidized': {
        'label': '实测厚度 (m)',
        'cmap': _CMAP_PATH1_OXIDIZED,
        'vmax_round': 5.0,
        'vmax_extra': 0,
        'role': '路径1 数据基底 — 氧化色岩性实测厚度',
    },
    'measured_reduced': {
        'label': '实测厚度 (m)',
        'cmap': _CMAP_PATH1_REDUCED,
        'vmax_round': 5.0,
        'vmax_extra': 0,
        'role': '路径1 数据基底 — 还原色岩性实测厚度',
    },
}


def make_thickness_cmap_and_norm(kind, values=None, vmax=None):
    """
    统一厚度/等效厚度色标生成器 — 确保四条路径色标逻辑一致。

    参数:
      kind: str — 厚度种类 (见 _THICKNESS_KIND_CONFIG 的 key)
        'measured'          — 钻孔实测厚度 (路径1 IDW)
        'measured_oxidized' — 氧化色实测厚度 (路径1)
        'measured_reduced'  — 还原色实测厚度 (路径1)
        'equivalent'        — 等效厚度 = 密度归一化 × 参考厚度 (路径1前景)
        'conserved_total'   — 守恒总厚度场 T(x,y) (路径2/3)
        'conserved_lith'    — 守恒单岩性厚度 t_l = T × p_l (路径2/3)
        'model_potential'   — 模型潜势厚度 = 概率 × 中位厚度 (路径3)
        'refined_potential' — GNNWR 精化潜势 = Σ(dz × prob) (路径4)
        'proportion'        — 比例图 [0, 1] (路径2/3)
      values: ndarray 或 None — 用于自动计算 vmax
      vmax: float 或 None — 手动指定 vmax (覆盖自动计算)

    返回:
      cmap: matplotlib colormap
      vmin: float (始终为 0)
      vmax: float (自动取整或手动指定)
      label: str — 色条标签
    """
    cfg = _THICKNESS_KIND_CONFIG.get(kind)
    if cfg is None:
        raise ValueError(
            f"未知厚度种类: '{kind}'。可选: {list(_THICKNESS_KIND_CONFIG.keys())}")

    cmap = cfg['cmap']

    # 比例图固定 [0, 1]
    if kind == 'proportion':
        return cmap, 0.0, 1.0, cfg['label']

    # 自动 vmax
    if vmax is None and values is not None:
        raw_max = float(np.nanmax(values))
        if raw_max <= 0:
            vmax = 5.0
        else:
            rnd = cfg['vmax_round']
            vmax = int(np.ceil(raw_max / rnd) * rnd) + cfg['vmax_extra']
    elif vmax is None:
        vmax = 10.0  # fallback

    vmin = 0.0
    return cmap, vmin, vmax, cfg['label']


def get_thickness_kind_role(kind):
    """获取厚度种类的角色说明 (用于图注/文档)。"""
    cfg = _THICKNESS_KIND_CONFIG.get(kind, {})
    return cfg.get('role', kind)


# ==============================================================================
# 同名不同义对照表 (模块级文档)
# ==============================================================================
"""
ACAWLR 厚度图 — 同名不同义对照表
══════════════════════════════════════════════════════════════════

 thickness            实测厚度        钻孔 seg_to - seg_from 直接测量值 (m)
 equivalent_thickness 等效厚度        密度归一化 × 参考厚度, 非物理厚度
 conserved_thickness  守恒重建厚度    t_l = T × softmax(r_l), 加和等于T
 model_potential      模型潜势厚度    模型概率 × 中位厚度, 代表成矿可能性
 refined_potential    GNNWR精化潜势   Σ(dz × gnnwr_prob), 体素概率加权累加

 路径  输出名称           厚度种类              角色定位
 ────  ──────────────────  ────────────────────  ──────────────────
  1    IDW 厚度图          measured             经验/插值基线
  1    岩性前景图          equivalent           经验密度基线
  2    守恒总厚度场        conserved_total      纯数学守恒基准
  2    守恒岩性厚度        conserved_lith       纯数学守恒基准
  3    模型岩性厚度        conserved_lith       深度学习主模型
  3    矿体潜势图          model_potential      深度学习主模型
  4    GNNWR精化潜势图     refined_potential    精化后处理
"""

# ==============================================================================
# 常量定义
# ==============================================================================

# 氧化色 (红色系、褐色系、黄色系)
OXIDIZED_COLORS = {'红色', '褐色', '紫红色', '黄色', '黄褐色', '灰褐色', '褐红色', '红棕色'}

# 还原色 (灰色系、绿色系、黑色系)
REDUCED_COLORS = {'灰色', '灰白色', '黑色', '深灰色', '浅灰色', '绿色', '灰绿色'}

# 砂岩粒度 (排除粉砂岩、泥岩)
SANDSTONE_GRAINS = {'粗砂岩', '中砂岩', '细砂岩', '砂岩', '砂砾岩', '粗砾岩', '砾岩'}

# 泥岩（含碳质/炭质泥岩；碳质还原属性仍由 CARBON_TYPES 单独保留）
MUDSTONE_GRAINS = {'泥岩', '碳质泥岩', '炭质泥岩'}

# 粉砂岩
SILTSTONE_GRAINS = {'粉砂岩'}

# 碳质 (作为还原物质)
CARBON_TYPES = {'炭', '碳质泥岩', '炭质泥岩'}

# ==============================================================================
# 粒度标准化 + 岩性配置表
# ==============================================================================

# 粒度→标准类别映射 (精确匹配，先长后短)
_GRAIN_STANDARD_MAP = [
    ('碳质泥岩', 'mudstone'),
    ('粗砾岩',   'sandstone'),
    ('砂砾岩',   'sandstone'),
    ('粗砂岩',   'sandstone'),
    ('中砂岩',   'sandstone'),
    ('细砂岩',   'sandstone'),
    ('粉砂岩',   'siltstone'),
    ('砂岩',     'sandstone'),
    ('砾岩',     'sandstone'),
    ('砾石',     'sandstone'),
    ('泥岩',     'mudstone'),
]

def classify_grain_size(grain_str):
    """使用全项目统一契约将粒度字符串映射为三类岩性。"""
    try:
        from ..thickness_conservation import classify_lithology_grain
    except ImportError:  # 兼容直接运行 visual/*.py
        from thickness_conservation import classify_lithology_grain
    return classify_lithology_grain(grain_str)

# 岩性绘图统一配置
LITHOLOGY_CONFIG = {
    'mudstone':  {'bandwidth_floor_ratio': 200, 'ellip_cutoff': 0.8, 'grain_set': MUDSTONE_GRAINS},
    'siltstone': {'bandwidth_floor_ratio': 200, 'ellip_cutoff': 0.8, 'grain_set': SILTSTONE_GRAINS},
    'sandstone': {'bandwidth_floor_ratio': 40,  'ellip_cutoff': None, 'grain_set': SANDSTONE_GRAINS},
    'ore':       {'bandwidth_floor_ratio': 200, 'ellip_cutoff': None, 'grain_set': None},
}

# ==============================================================================
# 辅助函数: 颜色分类与岩性过滤
# ==============================================================================

def classify_oxidation(color):
    """
    根据颜色判断氧化/还原类型 (子串匹配, 兼容'浅紫红色'等修饰前缀).

    返回:
      'oxidized' — 氧化色
      'reduced'  — 还原色
      'carbon'   — 碳质 (还原物质)
      'unknown'  — 未知
    """
    if not isinstance(color, str):
        return 'unknown'
    for c in CARBON_TYPES:
        if c in color:
            return 'carbon'
    if any(ox in color for ox in OXIDIZED_COLORS):
        return 'oxidized'
    if any(red in color for red in REDUCED_COLORS):
        return 'reduced'
    return 'unknown'


def filter_lithology(df, grain_types, oxidation=None):
    """
    按粒度和氧化类型筛选样本。

    参数:
      df: 含 color, grain_size 列的 DataFrame
      grain_types: set, 目标粒度集合
      oxidation: None=全部, 'oxidized'=仅氧化, 'reduced'=仅还原+碳质

    返回:
      筛选后的 DataFrame
    """
    mask = df['grain_size'].isin(grain_types)
    if oxidation == 'oxidized':
        mask &= df['color'].apply(lambda c: classify_oxidation(c) == 'oxidized')
    elif oxidation == 'reduced':
        mask &= df['color'].apply(
            lambda c: classify_oxidation(c) in ('reduced', 'carbon'))
    return df[mask].copy()


# ==============================================================================
# 空间插值
# ==============================================================================

def _interpolate_2d(points, values, xi, yi, method='idw', power=2.0, radius=None,
                    sample_weights=None):
    """
    对散点数据进行二维插值。

    参数:
      points: (N, 2) xy 坐标
      values: (N,) 值
      xi, yi: 1D 网格坐标
      method: 'idw' 或 'griddata'
      power: IDW 的幂次
      radius: IDW 搜索半径
      sample_weights: (N,) 每个样本点的额外权重 (None=等权)

    返回:
      grid: (ny, nx) 插值网格
    """
    Xq, Yq = np.meshgrid(xi, yi)
    grid = np.full(Xq.shape, np.nan, dtype=np.float32)

    if sample_weights is None:
        sample_weights = np.ones(len(points), dtype=np.float32)

    if method == 'idw':
        tree = cKDTree(points)
        for i in range(Xq.shape[0]):
            for j in range(Xq.shape[1]):
                xq, yq = Xq[i, j], Yq[i, j]
                if radius is None:
                    dists, idxs = tree.query([xq, yq], k=min(16, len(points)))
                    if np.isscalar(dists):
                        dists = np.array([dists]); idxs = np.array([idxs])
                else:
                    idxs = tree.query_ball_point([xq, yq], r=radius)
                    if len(idxs) == 0:
                        continue
                    dists = np.linalg.norm(points[idxs] - np.array([xq, yq]), axis=1)
                dists = np.maximum(dists, 1e-6)
                w = (1.0 / (dists ** power)) * sample_weights[idxs]
                grid[i, j] = np.sum(w * values[idxs]) / np.sum(w)
    else:
        grid = griddata(points, values, (Xq, Yq), method='linear')
        nan_mask = np.isnan(grid)
        if np.any(nan_mask):
            grid_nn = griddata(points, values, (Xq, Yq), method='nearest')
            grid[nan_mask] = grid_nn[nan_mask]

    return grid


def _interpolate_dispatch(points, values, xi, yi, method='idw', radius=None,
                          sample_weights=None):
    """插值调度器 — 透传 method 参数到 _interpolate_2d。"""
    return _interpolate_2d(points, values, xi, yi, method=method, radius=radius,
                           sample_weights=sample_weights)


# ==============================================================================
# v0.8.3: 直接使用岩性段划分绘制厚度图 — 绕过采样步骤
# ==============================================================================

# ── 岩性解析 (与 build_drillhole_data.py 保持一致) ──
_KNOWN_COLORS = [
    '紫红色', '红色', '灰色', '绿色', '褐色', '灰白色', '黄色', '黑色',
    '黄褐色', '灰褐色', '紫灰色', '褐红色',
]
_KNOWN_GRAINS = [
    '泥岩', '粉砂岩', '细砂岩', '中砂岩', '粗砂岩', '砾岩',
    '砂砾岩', '粗砾岩', '砂岩', '砾石',
]
_SPECIAL_LITH = ['炭', '碳质泥岩']


def _parse_rock_type(rock_type):
    """解析 rock_type → (color, grain_size)。"""
    if not isinstance(rock_type, str):
        return ('未知', '未知')
    for sp in _SPECIAL_LITH:
        if sp in rock_type:
            return (rock_type, None)
    for color in sorted(_KNOWN_COLORS, key=len, reverse=True):
        if rock_type.startswith(color):
            grain = rock_type[len(color):]
            if grain in _KNOWN_GRAINS or any(g in grain for g in _KNOWN_GRAINS):
                return (color, grain)
            return (color, grain if grain else '未识别')
    for grain in sorted(_KNOWN_GRAINS, key=len, reverse=True):
        if rock_type.endswith(grain):
            return (rock_type[:-len(grain)] if rock_type[:-len(grain)] else '未识别', grain)
    return (rock_type, None)


def _normalize_area_key(area_key):
    """Normalize numeric/string mining-area identifiers without guessing."""
    if area_key is None:
        return None
    try:
        value = int(area_key)
    except (TypeError, ValueError, OverflowError):
        return str(area_key).strip()
    return value


def _resolve_area_key(interval_df, area_key=None):
    """Resolve an explicit area key, or a unique frame mining_area."""
    if area_key is not None:
        return _normalize_area_key(area_key)
    if 'mining_area' not in interval_df.columns:
        return None
    values = pd.Series(interval_df['mining_area']).dropna().unique()
    if len(values) == 1:
        return _normalize_area_key(values[0])
    return None


def _sandstone_influence_radius(interval_df, lithology_type, oxidation,
                                area_key=None, influence_radius_m=None):
    """Return the scoped open-IDW radius; preserve legacy defaults elsewhere."""
    resolved = _resolve_area_key(interval_df, area_key)
    if influence_radius_m is not None:
        return float(influence_radius_m) if lithology_type == 'sandstone' else None
    if resolved == 2 and lithology_type == 'sandstone' and oxidation in (None, 'oxidized', 'reduced'):
        return 600.0
    return None


def draw_lithology_thickness_direct(interval_df, sp,
                                    lithology_type='mudstone',
                                    oxidation=None,
                                    save_path=None, title=None,
                                    interp_method='idw',
                                    closed_contour=None,
                                    fixed_vmax=None,
                                    area_key=None,
                                    influence_radius_m=None,
                                    bandwidth_floor_ratio=None,
                                    smooth_sigma=None,
                                    render=True, idw_radius_m=None,
                                    contour_style='black'):
    """
    直接使用原始岩性段划分绘制厚度图 — 完全绕过采样步骤。

    输入 DataFrame 应为原始钻孔编录, 每行 = 一个岩性段:
      hole_id, x, y, depth_from, depth_to, rock_type, [mineralized], [mining_area]

    与 draw_lithology_thickness (需要采样后的 seg_from/seg_to) 不同,
    本函数直接在段级别工作: 每个唯一岩性段计一次厚度, 天然避免重复。

    参数:
      interval_df: DataFrame — 原始钻孔段数据 (未采样)
      sp: 空间参数字典
      lithology_type: 'sandstone' | 'mudstone' | 'siltstone' | 'ore'
      oxidation: 'oxidized' | 'reduced' | None
      save_path, title: 渲染参数
      interp_method: 'idw' | 'kriging'
      closed_contour: bool 或 None — None 自动选择:
        mudstone/siltstone → True  (厚度加权椭球核, 封闭曲线)
        sandstone/ore      → False (IDW 连续场, 开放扩散)

    返回:
      grid: (ny, nx) 厚度网格 (米)
    """
    # 自动选择封闭/开放模式
    # 泥岩/粉砂岩 → 椭球核封闭 (透镜状不连续)
    # 砂岩/矿体 → 沿物源方向开放, 不在物源侧用零线封闭
    if closed_contour is None:
        closed_contour = (lithology_type in ('mudstone', 'siltstone'))

    df = interval_df.copy()

    # ── Step 1: 解析岩性 (若尚无 color / grain_size 列) ──
    if 'color' not in df.columns or 'grain_size' not in df.columns:
        parsed = df['rock_type'].apply(_parse_rock_type)
        df['color'] = parsed.apply(lambda x: x[0])
        df['grain_size'] = parsed.apply(lambda x: x[1] if x[1] else x[0])

    # ── Step 2: 深度列适配 ──
    depth_from_col = 'depth_from' if 'depth_from' in df.columns else 'seg_from'
    depth_to_col = 'depth_to' if 'depth_to' in df.columns else 'seg_to'

    # ── Step 3: 筛选目标岩性 ──
    grain_map = {
        'sandstone': SANDSTONE_GRAINS,
        'mudstone': MUDSTONE_GRAINS,
        'siltstone': SILTSTONE_GRAINS,
    }
    if lithology_type == 'ore':
        target_col = 'mineralized' if 'mineralized' in df.columns else 'target'
        if target_col not in df.columns:
            return np.zeros((len(sp['grid_y']), len(sp['grid_x'])))
        mask = df[target_col] > 0
        oxidation = None
    elif oxidation in ('oxidized', 'reduced') and lithology_type in ('mudstone', 'siltstone'):
        # ═══════════════════════════════════════════════════════════
        # v0.9.3: 氧化色→"红色泥岩"(泥岩+粉砂岩), 还原色→"暗色泥岩"
        # 细粒沉积物(泥岩+粉砂岩)统一按氧化还原状态归类, 不再区分粒度
        # ═══════════════════════════════════════════════════════════
        grain_std = df['grain_size'].apply(classify_grain_size)
        mask = grain_std.isin(['mudstone', 'siltstone'])
        if oxidation == 'oxidized':
            mask &= df['color'].apply(lambda c: classify_oxidation(c) == 'oxidized')
            lithology_type = 'red_mudstone'
        else:
            mask &= df['color'].apply(lambda c: classify_oxidation(c) in ('reduced', 'carbon'))
            lithology_type = 'dark_mudstone'
    else:
        grain_std = df['grain_size'].apply(classify_grain_size)
        mask = grain_std.eq(lithology_type)
        if oxidation == 'oxidized':
            mask &= df['color'].apply(lambda c: classify_oxidation(c) == 'oxidized')
        elif oxidation == 'reduced':
            mask &= df['color'].apply(lambda c: classify_oxidation(c) in ('reduced', 'carbon'))

    subset = df[mask].copy()
    if len(subset) == 0:
        if _THICK_LOGGING:
            vprint(f"  [direct] {lithology_type}/{oxidation}: 无匹配段")
        return np.zeros((len(sp['grid_y']), len(sp['grid_x'])))

    # ── Step 4: 每段厚度 = |depth_to - depth_from| ──
    subset['thickness'] = (
        subset[depth_to_col] - subset[depth_from_col]).abs()

    # ── Step 5: 唯一定义 — 每段天然唯一, 无需额外去重 ──
    hole_col = 'hole_id' if 'hole_id' in subset.columns else None
    if hole_col:
        # Whole-study maps must not merge identically named holes across areas.
        group_cols = (['mining_area', hole_col]
                      if 'mining_area' in subset.columns else [hole_col])
        grouped = subset.groupby(group_cols, sort=False).agg(
            thickness=('thickness', 'sum'),
            x=('x', 'first'), y=('y', 'first')).reset_index()
    else:
        grouped = subset.groupby(['x', 'y'])['thickness'].sum().reset_index()

    points = grouped[['x', 'y']].values
    values = grouped['thickness'].values
    n_holes = len(grouped)

    if n_holes < 3:
        if _THICK_LOGGING:
            vprint(f"  [direct] {lithology_type}: 有效钻孔不足 ({n_holes}<3)")
        return np.zeros((len(sp['grid_y']), len(sp['grid_x'])))

    # ── Step 6: 平滑参数 ──
    nx, ny = len(sp['grid_x']), len(sp['grid_y'])
    if smooth_sigma is None:
        if lithology_type in ('mudstone', 'siltstone'):
            adapt_sigma = max(0.6, min(1.5, 100.0 / max(nx, ny, 1)))
        else:
            adapt_sigma = max(1.0, min(3.5, 200.0 / max(nx, ny, 1)))
    else:
        adapt_sigma = max(0.0, float(smooth_sigma))

    # ── Step 7: 插值 ──
    if closed_contour:
        # ═══════════════════════════════════════════════════════════════
        # 封闭椭球核模式 (泥岩/粉砂岩): 厚度加权各向异性椭球密度
        #
        # 泥岩和粉砂岩空间分布不连续 (薄层、透镜状), IDW 会把少量厚层钻孔的
        # 厚度扩散到全图, 违反地质实际。改用厚度加权椭球核密度:
        #   - 以每孔厚度为权重, 在钻孔周围形成各向异性高斯核
        #   - 自然产生封闭曲线围成的局部高值区
        #   - 远离钻孔区域自然衰减至零, 不需要人工截断
        # ═══════════════════════════════════════════════════════════════
        if lithology_type in ('mudstone', 'siltstone'):
            theta = _estimate_structure_direction(subset, points)
        else:
            theta = _get_provenance_theta(subset)
        # 厚度作为样本权重
        sample_w = values.astype(np.float64)
        sample_w = sample_w / max(sample_w.max(), 0.01)  # 归一化到[0,1]
        # 各向异性带宽: 构造方向长轴2×, 垂直短轴0.5× (比IDW更紧致)
        bw_ratio = (float(bandwidth_floor_ratio)
                    if bandwidth_floor_ratio is not None else 30)
        grid = _ellipsoidal_density(
            points, sp, a_ratio=2.0, theta_deg=theta,
            bandwidth_floor_ratio=bw_ratio, sample_weights=sample_w)
        if grid.max() > 0:
            grid = grid / grid.max()  # 归一化到[0,1]
        # 还原为物理厚度: max_value × 归一化密度
        grid = grid * values.max()
    elif interp_method == 'kriging':
        grid = _ordinary_kriging(points, values, sp['grid_x'], sp['grid_y'])
    else:
        # 开放 IDW 模式 (砂岩): 连续扩散
        radius = (float(idw_radius_m) if idw_radius_m is not None else
                  _sandstone_influence_radius(
                      df, lithology_type, oxidation, area_key,
                      influence_radius_m))
        if radius is None:
            radius = sp['x_span'] / 4
        grid = _interpolate_2d(points, values, sp['grid_x'], sp['grid_y'],
                               method='idw', radius=radius)
    grid = np.nan_to_num(grid, nan=0.0)

    # Area 2 sandstone uses a strict finite-support mask.  Save the IDW
    # support before smoothing because Gaussian kernels otherwise refill the
    # zero-valued exterior.
    support_mask = None
    support_radius = _sandstone_influence_radius(
        df, lithology_type, oxidation, area_key, influence_radius_m)
    if (not closed_contour and interp_method != 'kriging'
            and lithology_type == 'sandstone' and support_radius is not None):
        support_mask = np.zeros_like(grid, dtype=bool)
        qx, qy = np.meshgrid(sp['grid_x'], sp['grid_y'])
        nearest = cKDTree(points).query(
            np.column_stack([qx.ravel(), qy.ravel()]), k=1)[0]
        support_mask = (nearest.reshape(grid.shape) <= support_radius)
        grid = np.where(support_mask, grid, 0.0)

    if closed_contour:
        # 封闭模式: 椭球核已自带各向异性, 仅轻量各向同性平滑消除网格伪影
        grid = gaussian_filter(grid, sigma=max(0.5, adapt_sigma * 0.5))
    else:
        # 开放模式: IDW 后各向同性平滑 + 各向异性方向引导
        grid = gaussian_filter(grid, sigma=adapt_sigma)
        if lithology_type in ('mudstone', 'siltstone'):
            theta = _estimate_structure_direction(subset, points)
        elif lithology_type == 'sandstone':
            theta = _get_provenance_theta(subset)
        elif lithology_type == 'ore':
            theta = _get_provenance_theta(subset)
        else:
            theta = 30.0
        sigma_long = adapt_sigma
        sigma_short = max(0.6, adapt_sigma * 0.4)
        grid = _anisotropic_gaussian_smooth(
            grid, sigma_long=sigma_long, sigma_short=sigma_short,
            theta_deg=theta)
    if support_mask is not None:
        grid = np.where(support_mask, grid, 0.0)

    # ── Step 9: 渲染 ──
    vmin = 0
    raw_max = values.max() if len(values) > 0 else 0
    vmax = (float(fixed_vmax) if fixed_vmax is not None else
            (int(np.ceil(raw_max / 5.0) * 5) if raw_max > 0 else 5))
    if lithology_type == 'red_mudstone':
        tkind = 'measured_oxidized'
        label = '红色泥岩'
    elif lithology_type == 'dark_mudstone':
        tkind = 'measured_reduced'
        label = '暗色泥岩'
    elif lithology_type == 'ore':
        tkind = 'model_potential'
        label = '矿体'
    elif oxidation == 'oxidized':
        tkind = 'measured_oxidized'
        label = {'mudstone': '红色泥岩', 'siltstone': '红色粉砂岩', 'sandstone': '氧化砂岩'}.get(lithology_type, lithology_type)
    elif oxidation == 'reduced':
        tkind = 'measured_reduced'
        label = {'mudstone': '暗色泥岩', 'siltstone': '暗色粉砂岩', 'sandstone': '还原砂岩'}.get(lithology_type, lithology_type)
    else:
        tkind = 'measured'
        label = {'mudstone': '泥岩', 'siltstone': '粉砂岩', 'sandstone': '砂岩'}.get(lithology_type, lithology_type)

    # 显示全部钻孔 (df 含矿区所有钻孔, 非 subset)
    all_holes = df.drop_duplicates('hole_id')[['hole_id', 'x', 'y']].copy()
    if len(all_holes) == 0:
        all_holes = None

    if render:
        _render_lithology_map(grid, sp, all_holes, lithology_type, oxidation,
                              save_path, title if title else f'{label} 实测厚度 [m]',
                              vmin, vmax, thickness_kind=tkind,
                              provenance_direction=_get_provenance_vector(subset),
                              open_to_provenance=not closed_contour,
                              support_mask=support_mask,
                              contour_style=contour_style)

    if save_path:
        vprint(f"  [direct] {lithology_type}/{oxidation}: {n_holes} 钻孔, "
              f"厚度 [{values.min():.1f}, {values.max():.1f}] m "
              f"→ {os.path.basename(save_path)}")
    elif _THICK_LOGGING:
        vprint(f"  [direct] {lithology_type}/{oxidation}: {n_holes} 钻孔, "
              f"厚度 [{values.min():.1f}, {values.max():.1f}] m "
              f"(grid returned, no save)")
    return grid


# v0.8.3: 直接从钻孔段数据聚合真实厚度 (绕过采样点重复)
# ==============================================================================

def _build_direct_thickness(df, lithology_type, grain_map, oxidation=None):
    """
    从 DataFrame 的唯一段直接聚合各钻孔的真实厚度。

    与旧版从采样点 DataFrame 提取厚度不同, 本函数直接在段级别去重,
    绕过 build_samples_from_drillholes 的密集采样导致的重复计数问题。

    参数:
      df: DataFrame, 含 hole_id, x, y, seg_from, seg_to, grain_size, target
      lithology_type: 'sandstone' | 'mudstone' | 'siltstone' | 'ore'
      grain_map: dict, 岩性→粒度集合映射
      oxidation: 'oxidized' | 'reduced' | None

    返回:
      points: (N, 2) 钻孔 xy 坐标
      values: (N,) 各钻孔该岩性总厚度 (米)
      n_holes: int — 有效钻孔数
    """
    if lithology_type == 'ore':
        mask = df['target'] == 1
    else:
        # 精确匹配: 先标准化粒度, 再与目标类别比较
        grain_std = df['grain_size'].apply(classify_grain_size)
        mask = grain_std.eq(lithology_type)
        if oxidation == 'oxidized':
            mask &= df['color'].apply(
                lambda c: classify_oxidation(c) == 'oxidized')
        elif oxidation == 'reduced':
            mask &= df['color'].apply(
                lambda c: classify_oxidation(c) in ('reduced', 'carbon'))

    subset = df[mask].copy()
    if len(subset) == 0:
        return np.zeros((0, 2)), np.zeros(0), 0

    # 段级去重: 优先 depth, 回退 seg
    from_col = 'depth_from' if 'depth_from' in subset.columns else 'seg_from'
    to_col = 'depth_to' if 'depth_to' in subset.columns else 'seg_to'
    seg_keys = ['hole_id', from_col, to_col]
    has_cols = [c for c in seg_keys if c in subset.columns]
    if len(has_cols) >= 3:
        unique_segs = subset.drop_duplicates(subset=has_cols)
    elif 'hole_id' in subset.columns:
        unique_segs = subset.drop_duplicates(subset=['hole_id'])
    else:
        unique_segs = subset

    unique_segs = unique_segs.copy()
    if from_col in unique_segs.columns and to_col in unique_segs.columns:
        unique_segs['thickness'] = (
            unique_segs[to_col] - unique_segs[from_col]).abs()
    else:
        unique_segs['thickness'] = 10.0  # fallback

    # 按钻孔聚合
    if 'hole_id' in unique_segs.columns:
        grouped = unique_segs.groupby('hole_id').agg(
            thickness=('thickness', 'sum'),
            x=('x', 'first'), y=('y', 'first')).reset_index()
    else:
        grouped = unique_segs.groupby(['x', 'y'])['thickness'].sum().reset_index()
        grouped['x'] = grouped['x']; grouped['y'] = grouped['y']

    # 未见底修正 (非矿体)
    gone_col = 'gone'
    if gone_col in unique_segs.columns and lithology_type != 'ore':
        gone_vals = unique_segs.groupby('hole_id')[gone_col].first()
        for hid in grouped['hole_id']:
            if hid in gone_vals.index and gone_vals[hid] == 0:
                # 简化修正: ×1.15
                idx = grouped[grouped['hole_id'] == hid].index
                grouped.loc[idx, 'thickness'] *= 1.15

    points = grouped[['x', 'y']].values
    values = grouped['thickness'].values
    return points, values, len(grouped)


# ==============================================================================
# v0.8.3: 普通克里金插值 (球状变异函数)
# ==============================================================================

def _ordinary_kriging(points, values, grid_x, grid_y,
                      variogram_range=None, variogram_sill=None,
                      nugget=0.0):
    """
    普通克里金插值 — 球状变异函数模型。

    参数:
      points: (N, 2) 已知点坐标
      values: (N,) 已知点值
      grid_x, grid_y: 目标网格坐标
      variogram_range: 变程 (None → 自动: 点间距中位数的 3 倍)
      variogram_sill: 基台值 (None → 自动: 值的方差)
      nugget: 块金效应 (默认 0)

    返回:
      grid: (ny, nx) 克里金预测值
    """
    from scipy.spatial.distance import cdist

    n = len(points)
    if n < 3:
        # 回退到 IDW
        return _interpolate_2d(points, values, grid_x, grid_y,
                               method='idw', radius=None)

    # 自动变异函数参数
    dists = cdist(points, points)
    triu_idx = np.triu_indices(n, k=1)
    pair_dists = dists[triu_idx]
    if variogram_range is None:
        variogram_range = np.median(pair_dists) * 3.0
    if variogram_sill is None:
        variogram_sill = np.var(values) * 1.1
    if variogram_sill < 1e-8:
        variogram_sill = 1.0

    # 球状变异函数: γ(h) = sill * (1.5*h/r - 0.5*(h/r)^3) for h < r, else sill
    def spherical_variogram(h):
        h = np.asarray(h, dtype=np.float64)
        ratio = h / variogram_range
        gamma = np.where(
            h < variogram_range,
            variogram_sill * (1.5 * ratio - 0.5 * ratio**3),
            variogram_sill)
        return gamma + nugget

    # 构建克里金矩阵: [A 1; 1^T 0] [w; μ] = [b; 1]
    cov_dists = dists
    gamma_dists = spherical_variogram(cov_dists)
    A = variogram_sill + nugget - gamma_dists  # 协方差 = sill - variogram
    A += np.eye(n) * 1e-10  # 数值稳定

    krig_matrix = np.zeros((n + 1, n + 1))
    krig_matrix[:n, :n] = A
    krig_matrix[:n, n] = 1.0
    krig_matrix[n, :n] = 1.0
    krig_matrix[n, n] = 0.0

    # 预求解克里金权重的公共部分
    try:
        krig_inv = np.linalg.inv(krig_matrix)
    except np.linalg.LinAlgError:
        krig_inv = np.linalg.pinv(krig_matrix)

    # 逐格点预测
    nx, ny = len(grid_x), len(grid_y)
    grid = np.zeros((ny, nx))

    for iy in range(ny):
        for ix in range(nx):
            q = np.array([[grid_x[ix], grid_y[iy]]])
            h = cdist(q, points).ravel()
            gamma_h = spherical_variogram(h)
            b = variogram_sill + nugget - gamma_h  # 协方差向量
            rhs = np.append(b, 1.0)
            weights_lagrange = krig_inv @ rhs
            w = weights_lagrange[:n]
            grid[iy, ix] = np.dot(w, values)

    grid = np.nan_to_num(grid, nan=0.0)
    return grid


# ==============================================================================
# v0.8.3: 恒定厚度渲染 — ACAWLR 模型输出专用
# ==============================================================================

def draw_constant_thickness_map(probability_map, grid_x, grid_y,
                                ref_thickness, sp,
                                lithology_type='sandstone',
                                oxidation=None,
                                save_path=None, title=None):
    """
    使用恒定参考厚度渲染 ACAWLR 模型输出概率图。

    与 draw_lithology_thickness (使用钻孔实测厚度 IDW 插值) 不同,
    本函数将模型预测概率 × 恒定参考厚度, 输出的是"模型潜势厚度",
    而非物理测量厚度。色标使用 model_potential 色系 (青→珊瑚→红)。

    参数:
      probability_map: (ny, nx) 模型预测概率 [0, 1]
      grid_x, grid_y: 网格坐标
      ref_thickness: float — 恒定参考厚度 (米), 如中位厚度
      sp: 空间参数字典
      lithology_type: 岩性类型 (用于标题)
      oxidation: 氧化类型 (用于配色变体)
      save_path, title: 渲染参数

    返回:
      grid: (ny, nx) 恒定厚度网格 (米)
    """
    prob = np.asarray(probability_map).squeeze()
    thickness_map = prob * ref_thickness

    raw_max = np.nanmax(thickness_map)
    vmax = int(np.ceil(raw_max / 5.0) * 5) + 5 if raw_max > 0 else 5

    lith_names = {'sandstone': '砂岩', 'mudstone': '泥岩',
                  'siltstone': '粉砂岩', 'ore': '矿体'}
    lith_name = lith_names.get(lithology_type, lithology_type)

    _render_lithology_map(thickness_map, sp, None, lithology_type, oxidation,
                          save_path,
                          title or (f'{lith_name} 模型潜势厚度\n'
                                    f'[ACAWLR 输出: 概率 × {ref_thickness:.0f}m 恒定参考厚度]'),
                          0, vmax,
                          thickness_kind='model_potential',
                          contour_style='none')
    return thickness_map


# ==============================================================================
# 岩性前景图绘制
# ==============================================================================

def draw_lithology_prospectivity(df, sp, lithology_type='sandstone',
                                  oxidation='oxidized',
                                  save_path=None, title=None,
                                  interp_method='idw'):
    """
    绘制指定岩性的矿产前景风格分布图。

    插值方法: 'idw' | 'kriging' | 'bezier'

    参数:
      df: 含 x, y, color, grain_size, lithology 列的 DataFrame
      sp: compute_spatial_params 返回的空间参数字典
      lithology_type: 'sandstone' | 'mudstone' | 'siltstone'
      oxidation: 'oxidized' | 'reduced' | None (全部)
      save_path: 保存路径
      title: 图标题

    返回:
      grid: (ny, nx) 等效厚度网格 (米)
    """
    # ── 选择粒度 ──
    grain_map = {
        'sandstone': SANDSTONE_GRAINS,
        'mudstone': MUDSTONE_GRAINS,
        'siltstone': SILTSTONE_GRAINS,
    }
    grains = grain_map.get(lithology_type, SANDSTONE_GRAINS)
    
    # ── 筛选数据 ──
    subset = filter_lithology(df, grains, oxidation)
    if len(subset) < 3:
        print(f"  [lithology_mapper] {lithology_type}/{oxidation}: 样本不足 ({len(subset)}), 生成空白图")
        grid = np.zeros((len(sp['grid_y']), len(sp['grid_x'])))
        _save_empty_map(grid, sp, save_path, title or f'{lithology_type}_{oxidation}')
        return grid

    # ── 构建存在性标签 (1=该岩性存在) ──
    points = subset[['x', 'y']].values

    # ── 未见底样本权重: gone=0 的样本在密度场中影响更强 ──
    gone_col = 'gone'
    sample_w = None
    if gone_col in subset.columns and lithology_type != 'ore':
        gone_vals = subset[gone_col].values
        n_gone0 = int((gone_vals == 0).sum())
        if n_gone0 > 0:
            sample_w = np.where(gone_vals == 0, 1.5, 1.0).astype(np.float32)
            print(f"  [prospectivity] {lithology_type}: {n_gone0} 个未见底样本 "
                  f"施加 ×1.5 权重")

    # ── 前景图: 核密度 → 归一化 → 换算为等效厚度 (米) ──
    if lithology_type in ('mudstone', 'siltstone'):
        theta = _estimate_structure_direction(subset, points)
        grid = _ellipsoidal_density(points, sp, theta_deg=theta,
                                    sample_weights=sample_w,
                                    bandwidth_floor_ratio=200)
    else:
        values = np.ones(len(subset))
        grid_raw = _interpolate_dispatch(
            points, values,
            sp['grid_x'], sp['grid_y'],
            method=interp_method, radius=sp['x_span'] / 4,
            sample_weights=sample_w)
        grid_raw = np.nan_to_num(grid_raw, nan=0.0)
        grid = gaussian_filter(grid_raw, sigma=1.5)

    # ── 归一化到 0-1, 再换算为等效厚度 (米) ──
    grid_max = np.nanmax(grid)
    if grid_max > 0:
        grid = grid / grid_max

    # 参考厚度: 从 seg 列提取该岩性的中位厚度 (m)
    ref_thickness = _estimate_reference_thickness(subset)
    grid = grid * ref_thickness

    # 统计范围: 向上取整到 5m
    raw_max = np.nanmax(grid)
    vmin = 0
    vmax = int(np.ceil(raw_max / 5.0) * 5) if raw_max > 0 else 5

    _render_lithology_map(grid, sp, subset, lithology_type, oxidation,
                          save_path, title, vmin, vmax,
                          thickness_kind='equivalent',
                          contour_style='black')
    return grid


# ==============================================================================
# 厚度图 — 使用真实厚度数据 (seg_from / seg_to)
# ==============================================================================

def draw_lithology_thickness(df, sp, lithology_type='mudstone',
                              oxidation='reduced',
                              save_path=None, title=None,
                              interp_method='idw'):
    """
    使用钻孔真实厚度数据绘制岩性厚度图 (v0.8.3: 直接段级聚合)。

    厚度来源: 从 DataFrame 的唯一段 (hole_id, seg_from, seg_to)
    直接聚合 seg_to - seg_from, 绕过采样点重复。

    插值方法:
      'idw'    — 反距离加权 (默认, k=16 近邻或 radius=span/4)
      'kriging' — 普通克里金 (球状变异函数, 自动拟合变程/基台)
      'bezier'  — Clough-Tocher 曲面插值（分片三次，C¹ 连续）
      'compare' — 三种方法对比面板

    支持所有岩性类型: sandstone, mudstone, siltstone, ore

    参数:
      df: 含 x, y, seg_from, seg_to, color, grain_size, target 列的 DataFrame
      sp: 空间参数字典
      lithology_type: 'sandstone' | 'mudstone' | 'siltstone' | 'ore'
      oxidation: 'oxidized' | 'reduced' | None (全部)
      save_path: 保存路径
      title: 图标题

    返回:
      grid: (ny, nx) 厚度网格 (米)
    """
    grain_map = {
        'sandstone': SANDSTONE_GRAINS,
        'mudstone': MUDSTONE_GRAINS,
        'siltstone': SILTSTONE_GRAINS,
    }

    # ── v0.8.3: 直接从段级别聚合真实厚度, 绕过采样重复 ──
    points, values, n_holes = _build_direct_thickness(
        df, lithology_type, grain_map, oxidation)

    if n_holes < 3:
        if _THICK_LOGGING:
            print(f"  [thickness] {lithology_type}/{oxidation}: 有效钻孔不足 ({n_holes}<3)")
        grid = np.zeros((len(sp['grid_y']), len(sp['grid_x'])))
        _save_empty_map(grid, sp, save_path,
                        title or f'{lithology_type}_{oxidation}_thickness')
        return grid

    # ── 自适应平滑 ──
    nx, ny = len(sp['grid_x']), len(sp['grid_y'])
    if lithology_type in ('mudstone', 'siltstone'):
        adapt_sigma = max(0.6, min(1.5, 100.0 / max(nx, ny, 1)))
    else:
        adapt_sigma = max(1.0, min(3.5, 200.0 / max(nx, ny, 1)))

    # ── 插值: IDW (默认) / Kriging / Bezier ──
    if interp_method == 'kriging':
        grid = _ordinary_kriging(points, values, sp['grid_x'], sp['grid_y'])
    elif lithology_type in ('mudstone', 'siltstone'):
        grid = _interpolate_dispatch(points, values,
                                     sp['grid_x'], sp['grid_y'],
                                     method=interp_method, radius=None)
    else:
        grid = _interpolate_dispatch(points, values,
                                     sp['grid_x'], sp['grid_y'],
                                     method=interp_method,
                                     radius=sp['x_span'] / 4)
    grid = np.nan_to_num(grid, nan=0.0)
    grid = gaussian_filter(grid, sigma=adapt_sigma)

    # ── 椭球形状约束 ──
    if lithology_type in ('mudstone', 'siltstone'):
        theta = _estimate_structure_direction(df, points)
        ellip = _ellipsoidal_density(points, sp, theta_deg=theta,
                                     bandwidth_floor_ratio=40)  # v0.9.2 D4: 200→40 对称化
        if ellip.max() > 0:
            ellip = ellip / ellip.max()
        ellip = np.clip(ellip, 0, 1)
        decay = ellip  # v0.9.2 D5: 取消平方衰减 (原 ellip**2 系统性压低泥岩/粉砂岩)
        grid = grid * decay
    elif lithology_type == 'sandstone':
        theta = _get_provenance_theta(df)
        ellip = _ellipsoidal_density(points, sp, theta_deg=theta,
                                     bandwidth_floor_ratio=40)
        if ellip.max() > 0:
            ellip = ellip / ellip.max()
        grid = grid * ellip
    elif lithology_type == 'ore':
        theta = _get_provenance_theta(df)
        ellip = _ellipsoidal_density(points, sp, theta_deg=theta,
                                     bandwidth_floor_ratio=80)
        if ellip.max() > 0:
            ellip = ellip / ellip.max()
        grid = grid * ellip

    # ── vmax & thickness_kind ──
    raw_max = np.nanmax(grid)
    vmin = 0
    vmax = int(np.ceil(raw_max / 5.0) * 5) if raw_max > 0 else 5
    if lithology_type == 'ore':
        tkind = 'model_potential'
    elif oxidation == 'oxidized':
        tkind = 'measured_oxidized'
    elif oxidation == 'reduced':
        tkind = 'measured_reduced'
    else:
        tkind = 'measured'

    _render_lithology_map(grid, sp, df, lithology_type, oxidation,
                          save_path, title, vmin, vmax,
                          thickness_kind=tkind)

    return grid


# ==============================================================================
# 矿体前景图 — 不规则环形
# ==============================================================================

def draw_ore_potential(df, sp, save_path=None, title=None):
    """
    绘制矿体潜势密度图 — 椭球核密度估计, 非物理厚度。
    输出为 ore_potential_score (0-1 密度), 非米制厚度。

    矿化样品周围使用椭球状核密度估计, 环形形态受以下因素影响:
      - 物源方向 → 约束环形长轴方向
      - 密度场 → 进一步修正方向

    参数:
      df: 含 x, y, target 列的 DataFrame
      sp: 空间参数字典
      save_path: 保存路径
      title: 图标题

    返回:
      grid: (ny, nx) 等效厚度网格 (米)
    """
    ore_samples = df[df['target'] == 1].copy()
    if len(ore_samples) < 3:
        print(f"  [ore_body] 矿化样本不足 ({len(ore_samples)}), 生成空白图")
        grid = np.zeros((len(sp['grid_y']), len(sp['grid_x'])))
        _save_empty_map(grid, sp, save_path, title or 'ore_body')
        return grid

    points = ore_samples[['x', 'y']].values

    # ── 估算构造方向 ──
    theta = _estimate_structure_direction(df, points)

    # ── 多角度核密度混合 → 不规则环形 ──
    angles = [theta, (theta + 45) % 180, (theta + 90) % 180]
    grids = []
    for ang in angles:
        g = _ellipsoidal_density(points, sp, a_ratio=1.5, theta_deg=ang,
                                 bandwidth_floor_ratio=200)
        g_max = g.max()
        if g_max > 0:
            g = g / g_max
        grids.append(g)
    grid = np.maximum.reduce(grids)

    # ── 归一化 + 换算为等效厚度 (米) ──
    grid_max = grid.max()
    if grid_max > 0:
        grid = grid / grid_max

    ref_thickness = _estimate_reference_thickness(ore_samples)
    grid = grid * ref_thickness
    # 更平滑的边界
    grid = gaussian_filter(grid, sigma=1.5)

    raw_max = np.nanmax(grid)
    vmin = 0
    vmax = int(np.ceil(raw_max / 5.0) * 5) if raw_max > 0 else 5

    _render_lithology_map(grid, sp, ore_samples, 'ore', 'ore',
                          save_path,
                          title or '矿体前景图',
                          vmin, vmax,
                          thickness_kind='equivalent',
                          contour_style='none')

    return grid


def _estimate_structure_direction(df, points):
    """
    根据可用的构造信息估计椭球主轴方向。

    优先级:
      1. 断层距离场梯度 → 断层走向方向
      2. 水系/铁染/氡气栅格特征的加权 PCA 主方向
      3. 无法识别时回退到固定 30°

    参数:
      df: DataFrame (v0.5.0: 可选列 density_*, 断层/水系/铁染/氡气/铀矿已移除)
      points: (N, 2) 样本点坐标

    返回:
      theta_deg: 椭球主轴方向 (度)
    """
    # ── v0.5.0: 断层/水系/铁染/氡气方向估计已移除 ──
    # ── 尝试1: 基于物源方向 (来自 PROVENANCE_CONFIG) ──

    # ── 尝试2: 密度场加权 PCA ──
    structure_prefixes = ('density_',)
    struct_cols = [c for c in df.columns
                   if any(c.startswith(p) for p in structure_prefixes)
                   and df[c].dtype.name in ('float64', 'float32', 'int64', 'int32')
                   and df[c].notna().any()]
    if struct_cols:
        # 确保 weights 长度与 points 匹配 (df 可能已聚合)
        if len(df) != len(points):
            points = df[['x', 'y']].values
        weights = np.zeros(len(points))
        for col in struct_cols:
            w = np.nan_to_num(np.abs(df[col].values), nan=0.0)
            if w.max() > 0:
                weights += w / (w.max() + 1e-8)
        if weights.max() > 1e-6:
            # 加权 PCA: 计算加权协方差的主方向
            pm = points - np.average(points, axis=0, weights=weights)
            cov = (pm.T * weights) @ pm / weights.sum()
            # 最大特征值对应的特征向量 = 主轴方向
            eigvals, eigvecs = np.linalg.eigh(cov)
            principal = eigvecs[:, -1]  # 最大特征值
            theta_deg = np.degrees(np.arctan2(principal[1], principal[0])) % 180
            return theta_deg

    # ── 回退: 固定 30° ──
    return 30.0


def _get_provenance_vector(subset=None, area=None):
    """Return signed provenance flow vector (source → distal) for an area."""
    area_key = area
    if area_key is None and subset is not None and 'mining_area' in subset.columns:
        vals = pd.Series(subset['mining_area']).dropna().unique()
        if len(vals) > 0:
            try:
                area_key = int(vals[0])
            except Exception:
                area_key = vals[0]
    try:
        from ACAWLR.data_utils import PROVENANCE_CONFIG
        direction = PROVENANCE_CONFIG.get(area_key, {}).get('direction')
    except Exception:
        direction = None
    if direction is None:
        direction = (-1.0, 0.0) if area_key == 3 else (0.0, -1.0)
    vec = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.array([0.0, -1.0], dtype=np.float64)
    return vec / norm


def _get_provenance_theta(subset):
    """根据矿区确定物源方向主轴角度；内部保留 signed direction。"""
    vec = _get_provenance_vector(subset)
    return float(np.degrees(np.arctan2(vec[1], vec[0])) % 180)


def _make_contour_levels(grid, vmin, vmax, n_levels=12, include_zero=False):
    """Generate positive contour levels; zero is opt-in only."""
    arr = np.asarray(grid, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    positive = finite[finite > 0]
    if positive.size == 0 or vmax <= 0:
        return np.array([], dtype=np.float64)
    min_positive = float(np.nanpercentile(positive, 5))
    floor = max(float(vmax) * 0.05, 0.1 if vmax > 1.0 else 0.01)
    level_start = max(min_positive, floor, float(vmin) if include_zero else 0.0)
    if level_start >= vmax:
        level_start = max(float(np.nanmin(positive)), float(vmax) * 0.5)
    levels = np.linspace(level_start, float(vmax), max(int(n_levels), 2))
    levels = levels[levels > 0]
    return np.unique(np.round(levels, 6))


def _far_provenance_mask(gx, gy, provenance_direction):
    """Mask distal half of grid; zero contours are allowed only there."""
    vec = np.asarray(provenance_direction, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.ones_like(gx, dtype=bool)
    vec = vec / norm
    x0 = 0.5 * (np.nanmin(gx) + np.nanmax(gx))
    y0 = 0.5 * (np.nanmin(gy) + np.nanmax(gy))
    axis = (gx - x0) * vec[0] + (gy - y0) * vec[1]
    return axis >= np.nanpercentile(axis, 70)


def _estimate_reference_thickness(subset):
    """从 seg_from/seg_to 估算该岩性的中位厚度 (米), 用于前景图厚度换算。"""
    if 'seg_from' in subset.columns and 'seg_to' in subset.columns:
        t = (subset['seg_to'] - subset['seg_from']).abs()
        t = t[t > 0]
        if len(t) >= 3:
            return float(np.median(t))
    return 10.0  # 默认 10m



def _ellipsoidal_density(points, sp, a_ratio=2.0, theta_deg=30,
                         sample_weights=None, bandwidth_floor_ratio=80):
    """
    使用椭球状核密度估计生成岩性空间分布密度场。

    泥岩/粉砂岩以椭球状赋存 (沉积透镜体), 使用各向异性高斯核
    模拟其空间分布形态。砂岩类更连续, 用较宽的带宽底线。

    参数:
      points: (N, 2) 样本点
      sp: 空间参数字典
      a_ratio: 长轴/短轴比 (默认 2.0)
      theta_deg: 椭球主轴旋转角 (度)
      sample_weights: (N,) 每个样本的权重 (None=等权)
      bandwidth_floor_ratio: 带宽底线 = span / ratio (默认 80, 泥岩/粉砂岩;
                             砂岩用 40 更宽的连续分布)

    返回:
      grid: (ny, nx) 密度估计网格
    """
    xi, yi = sp['grid_x'], sp['grid_y']
    nx, ny = len(xi), len(yi)
    grid = np.zeros((ny, nx))

    if len(points) == 0:
        return grid

    if sample_weights is None:
        sample_weights = np.ones(len(points), dtype=np.float32)

    # 带宽: Scott 规则 (基于数据实际范围, 非绘图范围)
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=min(5, len(points)))
    if dists.ndim == 1:
        dists = dists[:, np.newaxis]
    bandwidth = np.median(dists[:, -1]) * 2.0
    x_span_data = points[:,0].max() - points[:,0].min() if len(points) > 1 else 1.0
    y_span_data = points[:,1].max() - points[:,1].min() if len(points) > 1 else 1.0
    data_span = max(x_span_data, y_span_data, 1.0)
    bandwidth = min(bandwidth, data_span / max(bandwidth_floor_ratio, 1))  # cap_ratio越大→带宽越窄

    theta = np.radians(theta_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    # 协方差矩阵 (椭球核)
    cov_xx = (bandwidth * a_ratio * cos_t)**2 + (bandwidth * sin_t)**2
    cov_yy = (bandwidth * cos_t)**2 + (bandwidth * a_ratio * sin_t)**2
    cov_xy = (bandwidth**2 * (a_ratio**2 - 1)) * sin_t * cos_t
    det = cov_xx * cov_yy - cov_xy**2
    if det <= 0:
        det = 1e-10

    for wi, (px, py) in enumerate(points):
        dx = xi[np.newaxis, :] - px
        dy = yi[:, np.newaxis] - py
        # 马氏距离
        mahal = (cov_yy * dx**2 - 2 * cov_xy * dx * dy + cov_xx * dy**2) / det
        grid += sample_weights[wi] * np.exp(-0.5 * mahal)

    return grid


def _anisotropic_gaussian_smooth(grid, sigma_long=2.0, sigma_short=0.8, theta_deg=30.0):
    """
    各向异性高斯平滑 — 沿地质构造方向保持连续性, 垂直方向收紧。

    用于替代旧版 grid * ellip 后乘, 不改变厚度的物理量级:
      - 沿物源/构造方向 (theta): σ_long → 保留延伸趋势
      - 垂直方向: σ_short = σ_long × 0.4 → 限制跨构造扩散

    参数:
      grid: (H, W) ndarray — 待平滑的厚度网格
      sigma_long: float — 长轴方向 σ (像素单位)
      sigma_short: float — 短轴方向 σ
      theta_deg: float — 长轴方向与 X 轴夹角 (度)

    返回:
      smoothed: (H, W) ndarray
    """
    from scipy.ndimage import gaussian_filter

    theta = np.deg2rad(theta_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    if abs(sin_t) < 0.05:
        # 近乎水平 — 直接用可分离高斯
        smoothed = gaussian_filter(grid, sigma=(sigma_short, sigma_long))
    elif abs(cos_t) < 0.05:
        # 近乎垂直
        smoothed = gaussian_filter(grid, sigma=(sigma_long, sigma_short))
    else:
        # 通用方向: 用标量高斯平滑后沿两个轴向补偿
        sigma_avg = (sigma_long + sigma_short) / 2
        smoothed = gaussian_filter(grid, sigma=sigma_avg)
        from scipy.ndimage import convolve1d
        ksize = max(3, int(sigma_long * 2) | 1)
        x_axis = np.arange(-ksize // 2, ksize // 2 + 1)
        kernel_1d = np.exp(-0.5 * (x_axis / sigma_long) ** 2)
        kernel_1d /= kernel_1d.sum()
        smoothed = convolve1d(smoothed, kernel_1d, axis=1)
        smoothed = convolve1d(smoothed, kernel_1d, axis=0)
        smoothed = 0.3 * grid + 0.7 * smoothed  # 保留原值, 不过度平滑

    # 保持零值区域 + 非负
    zero_mask = (np.abs(grid) < 1e-6)
    smoothed[zero_mask] = 0.0
    smoothed = np.maximum(smoothed, 0.0)

    return smoothed.astype(grid.dtype)


# ==============================================================================
# 统一渲染函数
# ==============================================================================
def _render_lithology_map(grid, sp, subset,
                          lithology_type,
                          oxidation,
                          save_path,
                          title,
                          vmin=0,
                          vmax=1,
                          thickness_kind='measured',
                          contour_style='black',
                          zero_contour_policy='none',
                          provenance_direction=None,
                          open_to_provenance=True,
                          support_mask=None):
    """
    统一岩性/厚度图渲染 — v0.8.2 重构。

    参数:
      thickness_kind: str — 厚度种类 (传给 make_thickness_cmap_and_norm)
        'measured' / 'measured_oxidized' / 'measured_reduced' /
        'equivalent' / 'conserved_total' / 'conserved_lith' /
        'model_potential' / 'refined_potential' / 'proportion'
      contour_style: str — 等值线颜色风格
        'black' (默认) / 'darkred' (矿体) / 'none' (无等值线)
      zero_contour_policy: str — 'none' 默认不画零线；'far_provenance' 仅远物源端弱化零线
    """
    fig, ax = plt.subplots(
        figsize=(sp['fig_width'], sp['fig_height'])
    )

    # ═══════════════════════════════════════════════════════════════
    # 统一色标: 通过 make_thickness_cmap_and_norm 保证四条路径一致
    # ═══════════════════════════════════════════════════════════════
    cmap_name, _vmin, _vmax, colorbar_label = make_thickness_cmap_and_norm(
        thickness_kind, values=grid, vmax=vmax if vmax > 1.0 else None)
    vmin = _vmin
    vmax = _vmax

    xi = sp['grid_x']
    yi = sp['grid_y']
    gx, gy = np.meshgrid(xi, yi)

    if vmax <= vmin:
        vmax = vmin + 1.0

    # ── 自适应平滑 ──
    nx, ny = len(sp['grid_x']), len(sp['grid_y'])
    adapt_sigma = max(0.8, min(2.5, 150.0 / max(nx, ny, 1)))

    grid_arr = np.asarray(grid, dtype=np.float64)
    finite_grid = np.nan_to_num(grid_arr, nan=0.0, posinf=0.0, neginf=0.0)
    zero_mask = (~np.isfinite(grid_arr)) | (finite_grid <= 0)
    grid_render = gaussian_filter(finite_grid, sigma=adapt_sigma)
    grid_render[zero_mask] = 0.0
    if support_mask is not None:
        support_mask = np.asarray(support_mask, dtype=bool)
        if support_mask.shape != grid_render.shape:
            raise ValueError(
                f'support_mask shape {support_mask.shape} != grid shape {grid_render.shape}')
        grid_render = np.where(support_mask, grid_render, 0.0)

    # ── 等值线 ──
    # 默认不绘制 0 线；零线只作为显式策略下的远物源端渲染层，不修改厚度网格。
    is_thickness = (vmax > 1.0 and thickness_kind != 'proportion')
    n_levels = 18 if is_thickness else 10
    levels = _make_contour_levels(grid_render, vmin, vmax, n_levels=n_levels,
                                  include_zero=(zero_contour_policy == 'all'))

    im = ax.pcolormesh(gx, gy, grid_render,
                       cmap=cmap_name, vmin=vmin, vmax=vmax,
                       shading='gouraud', alpha=0.90)

    if contour_style != 'none' and len(levels) > 0:
        cs = ax.contour(gx, gy, grid_render, levels=levels,
                        colors=contour_style, linewidths=0.4, alpha=0.55)
        contour_fmt = '%d' if vmax >= 10 else '%.1f'
        ax.clabel(cs, inline=True, fontsize=7, fmt=contour_fmt)

    if contour_style != 'none' and zero_contour_policy in ('all', 'far_provenance'):
        zero_field = grid_render.copy()
        if zero_contour_policy == 'far_provenance':
            if provenance_direction is None:
                provenance_direction = _get_provenance_vector(subset)
            distal_mask = _far_provenance_mask(gx, gy, provenance_direction)
            zero_field = np.where(distal_mask, zero_field, np.nan)
        try:
            ax.contour(gx, gy, zero_field, levels=[max(vmax * 0.005, 1e-6)],
                       colors='0.55', linewidths=0.35, linestyles='dashed', alpha=0.45)
        except Exception:
            pass

    classified_holes = sp.get('classified_holes')
    marker_handles = []
    if (classified_holes is not None and len(classified_holes) and
            'hole_class' in classified_holes.columns and
            classified_holes['hole_class'].notna().any()):
        from .hole_markers import draw_classified_holes_2d
        marker_handles = draw_classified_holes_2d(
            ax, classified_holes, marker_size=max(42, sp.get('marker_size', 15) * 1.8),
            zorder=8)
    elif subset is not None and len(subset) > 0:
        marker_size = max(10, sp.get('marker_size', 15) * 0.8)
        ax.scatter(
            subset['x'], subset['y'],
            c='black', s=marker_size, marker='o',
            edgecolors='white', linewidth=0.3, alpha=0.7,
            label='钻孔样本')

    # ── Colorbar (统一标签) ──
    cbar = _add_equal_colorbar(fig, im, ax, pad=0.02)
    if hasattr(cbar, 'solids') and cbar.solids:
        cbar.solids.set_edgecolor('face')
    cbar.set_label(colorbar_label, fontsize=11)
    cbar.set_ticks(np.linspace(vmin, vmax, 6))
    cbar.ax.yaxis.set_major_formatter(
        FormatStrFormatter('%.2f') if thickness_kind == 'proportion'
        else FormatStrFormatter('%.1f'))
    cbar.ax.tick_params(labelsize=9)

    # ── 标题 (标注路径角色) ──
    if title is None:
        title = colorbar_label
    # 附加路径角色到标题
    role = get_thickness_kind_role(thickness_kind)
    if role and role != thickness_kind:
        title = f'{title}\n[{role}]'

    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    _format_axes_utm(ax)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    if marker_handles:
        ax.legend(handles=marker_handles, fontsize=8, loc='upper right')
    elif ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=9, loc='upper right')

    if save_path is None:
        os.makedirs('./figures', exist_ok=True)
        save_path = f'./figures/lithology_{lithology_type}_{oxidation}.png'
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

    vprint(f"  [lithology] {title} -> {save_path}")

def _save_empty_map(grid, sp, save_path, title):
    """当数据不足时保存空白图。"""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.text(0.5, 0.5, f'{title}\n(Insufficient data)',
            transform=ax.transAxes, ha='center', va='center',
            fontsize=16, color='gray')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    _format_axes_utm(ax)
    ax.set_title(title)
    if save_path is None:
        os.makedirs('./figures', exist_ok=True)
        save_path = f'./figures/lithology_empty_{hash(title) % 10000}.png'
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ==============================================================================
# v0.7.0: 厚度守恒约束 — 总厚度场 + 各岩性比例生成
# ==============================================================================


def draw_total_thickness_field(df, sp, use_conservation=True,
                                save_path=None, title=None,
                                interp_method='idw', conserved_result=None):
    """
    绘制总厚度场 T(x,y) — 所有岩性厚度之和 (守恒约束版本)。

    若 use_conservation=True:
      - 使用 thickness_conservation 模块计算守恒总厚度场
      - T(x,h) 在钻井位置锚定到 T_obs[h]
    若 use_conservation=False (回退):
      - 对所有岩性段厚度求和后 IDW 插值

    参数:
      df: 含 seg_from, seg_to, x, y, hole_id, grain_size 的 DataFrame
      sp: 空间参数字典
      use_conservation: 是否使用守恒约束
      save_path, title: 渲染参数
      interp_method: 插值方法 (仅 non-conservation 回退时使用)

    返回:
      grid: (ny, nx) 总厚度网格 (米)
    """
    if use_conservation:
        try:
            from ..thickness_conservation import compute_conserved_lithology_maps
            result = (conserved_result if conserved_result is not None else
                      compute_conserved_lithology_maps(df, sp, use_anisotropic=False))
            T_grid = result['total_thickness']
            _conserve_result_ref = result  # 保存引用供后续 draw_lithology_thickness 使用
        except ImportError:
            use_conservation = False

    if not use_conservation:
        # 回退: 所有段厚度求和 → IDW
        df = df.copy()
        df['thickness'] = (df['seg_to'] - df['seg_from']).abs()
        if 'hole_id' in df.columns:
            grouped = df.groupby('hole_id').agg(
                thickness=('thickness', 'sum'),
                x=('x', 'first'), y=('y', 'first')).reset_index()
        else:
            grouped = df.groupby(['x', 'y'])['thickness'].sum().reset_index()
        points = grouped[['x', 'y']].values
        values = grouped['thickness'].values
        T_grid = _interpolate_dispatch(points, values, sp['grid_x'], sp['grid_y'],
                                       method=interp_method, radius=sp['x_span'] / 4)
        T_grid = np.nan_to_num(T_grid, nan=0.0)
        T_grid = gaussian_filter(T_grid, sigma=1.5)

    raw_max = np.nanmax(T_grid)
    vmin = 0
    vmax = int(np.ceil(raw_max / 5.0) * 5) if raw_max > 0 else 5

    _render_lithology_map(T_grid, sp, df, 'sandstone', None,
                          save_path, title or '总厚度场 (守恒约束)',
                          vmin, vmax, thickness_kind='conserved_total')
    return T_grid


def draw_conserved_lithology_thickness(df, sp, lithology_type='sandstone',
                                        oxidation=None,
                                        save_path=None, title=None,
                                        conserved_result=None,
                                        closed_contour=None):
    """
    基于厚度守恒约束绘制单一岩性厚度图。

    算法:
      t_l(x,y) = T(x,y) * p_l(x,y)
      其中 T = 总厚度场, p_l = softmax 归一化的比例

    参数:
      df: 钻孔区间 DataFrame
      sp: 空间参数字典
      lithology_type: 'sandstone' | 'mudstone' | 'siltstone'
      oxidation: 氧化类型 (仅用于标题/配色, 不影响厚度)
      save_path, title: 渲染参数
      conserved_result: compute_conserved_lithology_maps 的返回值 (可选, 复用)
      closed_contour: bool 或 None — None 自动选择:
        mudstone/siltstone → True (×椭球核, 封闭曲线)
        sandstone           → False (保留原始守恒厚度)

    返回:
      grid: (ny, nx) 岩性厚度网格 (米)
    """
    if closed_contour is None:
        closed_contour = (lithology_type in ('mudstone', 'siltstone'))

    if conserved_result is None:
        from ..thickness_conservation import compute_conserved_lithology_maps
        conserved_result = compute_conserved_lithology_maps(df, sp)

    t_grid = conserved_result['thicknesses'].get(lithology_type)
    if t_grid is None:
        print(f"  [conserved] 岩性 '{lithology_type}' 不在守恒结果中")
        return np.zeros((len(sp['grid_y']), len(sp['grid_x'])))

    # v0.9.3: 泥岩/粉砂岩 → 乘椭球核形成封闭椭圆等值线
    # 地质意义: 泥岩和粉砂岩为透镜状不连续体, 仅在钻孔周围可信,
    # 远离钻孔处自动衰减 → 默认归为砂岩背景。
    if closed_contour:
        from ..thickness_conservation import LITH_GRAIN_MAP, _grain_matches
        grain_set = LITH_GRAIN_MAP.get(lithology_type, set())
        mask = df['grain_size'].apply(lambda g: _grain_matches(str(g), grain_set))
        subset_pts = df[mask]
        if len(subset_pts) >= 3:
            hole_pts = subset_pts.groupby('hole_id')[['x', 'y']].first().values
            if lithology_type in ('mudstone', 'siltstone'):
                theta = _estimate_structure_direction(subset_pts, hole_pts)
            else:
                theta = _get_provenance_theta(subset_pts)
            ellip = _ellipsoidal_density(
                hole_pts, sp, a_ratio=2.0, theta_deg=theta,
                bandwidth_floor_ratio=30)
            if ellip.max() > 0:
                ellip = ellip / ellip.max()
            t_grid_before = t_grid.copy()
            t_grid = t_grid * ellip  # 封闭椭圆 — 钻孔周围高值, 远离→0
            # 保留钻孔位置厚度不变 (ellip≈1处值不变)
            print(f"  [封闭] {lithology_type}: 椭球核调制, "
                  f"厚度max: {t_grid_before.max():.1f}→{t_grid.max():.1f}m")

    raw_max = np.nanmax(t_grid)
    vmin = 0
    vmax = int(np.ceil(raw_max / 5.0) * 5) if raw_max > 0 else 5
    lith_names = {'sandstone': '砂岩', 'mudstone': '泥岩', 'siltstone': '粉砂岩'}
    method = '椭球核封闭' if closed_contour else 'IDW连续'

    # 筛选该岩性的点用于叠加
    from ..thickness_conservation import LITH_GRAIN_MAP, _grain_matches
    grain_set = LITH_GRAIN_MAP.get(lithology_type, set())
    subset = df[df['grain_size'].apply(lambda g: _grain_matches(str(g), grain_set))].copy()
    if len(subset) == 0:
        subset = df

    _render_lithology_map(t_grid, sp, subset, lithology_type, oxidation,
                          save_path,
                          title or f'{lith_names.get(lithology_type, lithology_type)} 厚度 ({method})',
                          vmin, vmax, thickness_kind='conserved_lith')
    return t_grid


def draw_lithology_proportion(df, sp, lithology_type='sandstone',
                               oxidation=None,
                               save_path=None, title=None,
                               conserved_result=None):
    """
    绘制单一岩性的比例图 p_l(x,y) — softmax 归一化, Σp=1。

    参数:
      df: 钻孔区间 DataFrame
      sp: 空间参数字典
      lithology_type: 'sandstone' | 'mudstone' | 'siltstone'
      oxidation: 仅用于标题/配色
      save_path, title: 渲染参数
      conserved_result: 守恒计算结果 (可选, 复用)

    返回:
      grid: (ny, nx) 比例网格 (0-1)
    """
    if conserved_result is None:
        from ..thickness_conservation import compute_conserved_lithology_maps
        conserved_result = compute_conserved_lithology_maps(df, sp)

    p_grid = conserved_result['proportions'].get(lithology_type)
    if p_grid is None:
        return np.zeros((len(sp['grid_y']), len(sp['grid_x'])))

    from ..thickness_conservation import LITH_GRAIN_MAP, _grain_matches
    grain_set = LITH_GRAIN_MAP.get(lithology_type, set())
    subset = df[df['grain_size'].apply(lambda g: _grain_matches(str(g), grain_set))].copy()
    if len(subset) == 0:
        subset = df

    _render_lithology_map(p_grid, sp, subset, lithology_type, oxidation,
                          save_path, title or f'{lithology_type} 比例 (softmax)',
                          vmin=0, vmax=1, thickness_kind='proportion',
                          contour_style='none')
    return p_grid

def draw_lithology_dashboard(df, sp, save_dir='./figures',
                              use_conservation=True, include_measured=False,
                              figure_registry=None, scale_cache=None, scope=None,
                              area_key=None):
    """
    岩性面板 — 守恒约束版本。

    流程:
      1. 计算守恒总厚度场 T(x,y) + 岩性比例 p_l(x,y)
      2. 渲染: 总厚度图 + 各岩性厚度图 + 各岩性比例图 + 矿体厚度图

    各向异性椭球仅作用于比例得分 (r_l' = r_l * ellipsoid_l),
    不直接作用于厚度 (t_l = T * softmax(r_l')):
      Σ_l t_l(x,y) = T(x,y)   (加和守恒保证)

    参数:
      df: 含 x, y, color, grain_size, seg_from, seg_to, target, hole_id 的 DataFrame
      sp: 空间参数字典
      save_dir: 保存目录
      use_conservation: 是否使用守恒约束 (默认 True)
    """
    os.makedirs(save_dir, exist_ok=True)
    figure_count = 0
    print(f"  岩性面板 — {'守恒约束' if use_conservation else '独立IDW'} 模式")

    if use_conservation:
        # ── 一次计算, 全部复用 ──
        from ..thickness_conservation import (
            compute_conserved_lithology_maps,
            export_conservation_report,
            LITH_LABELS,
        )

        result = compute_conserved_lithology_maps(df, sp, use_anisotropic=True)

        # 导出守恒报告
        export_conservation_report(
            result,
            os.path.join(save_dir, 'conservation_report.txt'))

        # ── 总厚度场 ──
        vprint(f"\n[总厚度场] 渲染...")
        draw_total_thickness_field(
            df, sp, use_conservation=True,
            save_path=os.path.join(save_dir, 'total_thickness_field.png'),
            title='总厚度场 T(x,y) — 守恒约束', conserved_result=result)
        figure_count += 1

        # Canonical measured Path 1 maps belong to generate_deferred_viz().
        # Standalone callers may opt in explicitly for backwards-compatible use.
        dash_specs = [
            ('sandstone', None, '砂岩', False),
            ('sandstone', 'oxidized', '氧化砂岩', False),
            ('sandstone', 'reduced', '还原砂岩', False),
            ('mudstone', None, '泥岩', True),
            ('siltstone', None, '粉砂岩', True),
            ('mudstone', 'oxidized', '红色泥岩(泥+粉)', True),
            ('mudstone', 'reduced', '暗色泥岩(泥+粉)', True),
        ]
        if include_measured:
            for lk, ox, label, is_closed in dash_specs:
                semantic_key = (f'lithology.path1.measured|scope={scope or "standalone"}'
                                f'|lithology={lk}|oxidation={ox or "all"}')
                path = os.path.join(save_dir, f'lith_{lk}_{ox or "all"}_measured.png')
                if figure_registry is not None and not figure_registry.claim(
                        semantic_key, path=path):
                    continue
                try:
                    draw_lithology_thickness_direct(
                        df, sp, lk, ox, save_path=path,
                        title=f'{label} 实测厚度 [m]\n[钻孔段厚度, 非模型输出]',
                        interp_method='idw', closed_contour=is_closed,
                        area_key=area_key)
                    figure_count += 1
                    if figure_registry is not None:
                        figure_registry.register_existing(
                            path, semantic_key, category='lithology_thickness',
                            scope=scope or 'standalone', source='dashboard_opt_in',
                            quantity='measured_thickness', unit='m')
                except Exception as e:
                    if figure_registry is not None:
                        figure_registry.register_failed(
                            semantic_key, path=path, error=e,
                            category='lithology_thickness', scope=scope or 'standalone')
                    print(f"  [{lk}/{ox or 'all'}] 失败: {e}")

        # ── 各岩性比例图 (守恒约束, 供参考) ──
        lith_specs = [
            ('mudstone', '泥岩'), ('siltstone', '粉砂岩'), ('sandstone', '砂岩'),
        ]
        for lk, label in lith_specs:
            vprint(f"\n[{label}] 比例图...")
            draw_lithology_proportion(
                df, sp, lk, oxidation=None,
                conserved_result=result,
                save_path=os.path.join(save_dir,
                    f'lith_{lk}_proportion.png'),
                title=f'{label} 比例图 (softmax, Σp=1)')
            if lk in result['proportions']:
                figure_count += 1

        # ── 矿体厚度 (Ore 不在三岩性 softmax 中, 独立处理) ──
        vprint(f"\n[矿体] 厚度图...")
        draw_lithology_thickness(df, sp, 'ore', oxidation=None,
            save_path=os.path.join(save_dir, 'lith_ore_thick_idw.png'),
            title='矿体厚度 (IDW)', interp_method='idw')
        figure_count += 1

        vprint(f"\n[矿体前景] 不规则环形...")
        draw_ore_potential(df, sp,
            save_path=os.path.join(save_dir, 'lith_ore_body.png'),
            title='矿体前景 (不规则环形)')
        figure_count += 1

    else:
        # ── 回退: 旧版独立 IDW (不保证守恒) ──
        print("  [WARNING] 使用旧版独立IDW模式, 不保证厚度守恒")
        figure_count = _draw_lithology_dashboard_legacy(df, sp, save_dir)

    # ── 导出守恒诊断 CSV ──
    if use_conservation:
        try:
            diag = result['diagnostics']
            diag_df = pd.DataFrame({
                '指标': ['钻井数', '锚点数', '最大锚点误差(m)', '平均锚点误差(m)',
                        '最大加和误差(m)', '最大比例误差'],
                '值': [diag['n_total_holes'], diag['n_anchors'],
                      diag['max_anchor_error'], diag['mean_anchor_error'],
                      diag['sum_conservation_error'], diag['proportion_sum_error']],
            })
            diag_df.to_csv(os.path.join(save_dir, 'conservation_metrics.csv'),
                          index=False, encoding='utf-8-sig')
        except Exception:
            pass

    print(f"\n岩性面板完成: {figure_count} 张 → {save_dir}")


def _draw_lithology_dashboard_legacy(df, sp, save_dir='./figures'):
    """旧版岩性面板 (独立IDW, 不保证守恒) — 保留作为回退。"""

    os.makedirs(save_dir, exist_ok=True)
    vprint("  岩性面板 — 独立IDW (旧版, 不保证守恒)")

    # ═══════════════════════════════════════════════════════════════
    # 泥岩厚度 + 前景
    # ═══════════════════════════════════════════════════════════════
    vprint(f"\n[泥岩] IDW — 还原厚度...")
    draw_lithology_thickness(df, sp, 'mudstone', 'reduced',
        save_path=os.path.join(save_dir, f'lith_mudstone_reduced_thick_idw.png'),
        title=f'还原泥岩厚度 (IDW)', interp_method='idw')

    vprint(f"\n[泥岩] IDW — 还原前景...")
    draw_lithology_prospectivity(df, sp, 'mudstone', 'reduced',
        save_path=os.path.join(save_dir, f'lith_mudstone_reduced_prosp_idw.png'),
        title=f'还原泥岩前景 (IDW)', interp_method='idw')

    # ═══════════════════════════════════════════════════════════════
    # 砂岩厚度 + 前景
    # ═══════════════════════════════════════════════════════════════
    vprint(f"\n[砂岩] IDW — 厚度...")
    draw_lithology_thickness(df, sp, 'sandstone', oxidation=None,
        save_path=os.path.join(save_dir, f'lith_sandstone_thick_idw.png'),
        title=f'砂岩厚度 (IDW)', interp_method='idw')

    vprint(f"\n[砂岩] IDW — 还原前景...")
    draw_lithology_prospectivity(df, sp, 'sandstone', 'reduced',
        save_path=os.path.join(save_dir, f'lith_sandstone_reduced_prosp_idw.png'),
        title=f'还原砂岩前景 (IDW)', interp_method='idw')

    # ═══════════════════════════════════════════════════════════════
    # 粉砂岩厚度
    # ═══════════════════════════════════════════════════════════════
    vprint(f"\n[粉砂岩] IDW — 厚度...")
    draw_lithology_thickness(df, sp, 'siltstone', oxidation=None,
        save_path=os.path.join(save_dir, f'lith_siltstone_thick_idw.png'),
        title=f'粉砂岩厚度 (IDW)', interp_method='idw')

    # ═══════════════════════════════════════════════════════════════
    # 矿体厚度
    # ═══════════════════════════════════════════════════════════════
    vprint(f"\n[矿体] IDW — 厚度...")
    draw_lithology_thickness(df, sp, 'ore', oxidation=None,
        save_path=os.path.join(save_dir, f'lith_ore_thick_idw.png'),
        title=f'矿体厚度 (IDW)', interp_method='idw')

    vprint(f"\n[矿体前景] 不规则环形...")
    draw_ore_potential(df, sp,
        save_path=os.path.join(save_dir, 'lith_ore_body.png'),
        title='矿体前景 (不规则环形)')

    return 7


# ==============================================================================
# v0.8.0: 厚度守恒渲染 — 直接使用 Layer 3 输出, 不做 IDW/KDE
# ==============================================================================

def render_conserved_thickness_maps(cons_T, cons_t_grids, cons_p_grids,
                                     grid_x, grid_y, save_dir='./figures_conservation',
                                     lith_labels=None, redox_grid=None,
                                     report_details=True, borehole_table=None):
    """
    使用三层守恒架构的输出直接渲染岩性厚度图 (含氧化还原分化)。

    参数:
      cons_T: (H, W) ndarray — 总厚度场 T(x,y) [米]
      cons_t_grids: dict {key: (1, H, W) ndarray} — 各岩性厚度 t_l(x,y) [米]
      cons_p_grids: dict {key: (1, H, W) ndarray} — 各岩性比例 p_l(x,y)
      grid_x: (W,) ndarray — X 网格坐标
      grid_y: (H,) ndarray — Y 网格坐标
      save_dir: str — 保存目录
      lith_labels: dict — 岩性→中文标签映射
      redox_grid: (H, W) ndarray 或 None — 氧化还原预测 (redox_head 输出, [-1,1])
    """
    if lith_labels is None:
        lith_labels = {'mudstone': '泥岩', 'siltstone': '粉砂岩', 'sandstone': '砂岩'}

    os.makedirs(save_dir, exist_ok=True)
    print(f"  厚度守恒渲染 — Layer 3 输出 (Σt_l = T 由构造保证)")

    sp = {
        'grid_x': grid_x, 'grid_y': grid_y,
        'x_min': grid_x[0], 'x_max': grid_x[-1],
        'y_min': grid_y[0], 'y_max': grid_y[-1],
        'fig_width': max(10, min(28, len(grid_x) / 7)),
        'fig_height': max(8, min(22, len(grid_y) / 7)),
        'marker_size': max(10, min(100, 8000 / max(len(grid_x), len(grid_y)))),
    }

    sp['classified_holes'] = borehole_table
    paths = []

    # ── A. 数据基底图: 总厚度场 T(x,y) (钻井 IDW) ──
    T_max = float(np.nanmax(cons_T))
    _render_lithology_map(np.asarray(cons_T, dtype=np.float32), sp, None, 'total', None,
                          os.path.join(save_dir, 'A_T_total_thickness.png'),
                          'A. 数据基底: 总厚度预算场 T(x,y) [m]\n[路径2 纯数学守恒基准 — 钻孔真实厚度 IDW + 锚点修正]',
                          0, int(np.ceil(T_max / 5) * 5) + 5,
                          thickness_kind='conserved_total')
    paths.append(os.path.join(save_dir, 'A_T_total_thickness.png'))

    # ── B. 模型分配图: 守恒岩性厚度 t_l = T × p_l ──
    redox_arr = np.asarray(redox_grid).squeeze() if redox_grid is not None else None
    for key, label in lith_labels.items():
        if key not in cons_t_grids:
            continue
        t_arr = np.asarray(cons_t_grids[key]).squeeze()
        t_max = float(np.nanmax(t_arr))
        vmax = int(np.ceil(t_max / 5) * 5) + 5 if t_max > 0 else 5

        _render_lithology_map(t_arr, sp, None, key, None,
                              os.path.join(save_dir, f'B_t_{key}_thickness.png'),
                              f'B. 模型分配: {label} 守恒厚度 t_{key} [m]\n[路径3 深度学习主模型 — t_l = T × softmax(r_l)]',
                              0, vmax, thickness_kind='conserved_lith')
        paths.append(os.path.join(save_dir, f'B_t_{key}_thickness.png'))

        # ── C. 条件过滤图: 氧化还原掩膜 (不是新厚度) ──
        mask_count = 0
        if redox_arr is not None and redox_arr.shape == t_arr.shape:
            ox_mask = redox_arr > 0
            red_mask = redox_arr <= 0
            t_ox = t_arr * ox_mask.astype(np.float32)
            t_red = t_arr * red_mask.astype(np.float32)
            # v0.9.2: 降低阈值 (泥岩/粉砂岩厚度薄, 0.01m 即可见)
            if t_ox.max() > 0.01:
                _render_lithology_map(t_ox, sp, None, key, 'oxidized',
                    os.path.join(save_dir, f'C_t_{key}_oxidized_mask.png'),
                    f'C. 条件掩膜: {label} × 氧化掩膜 [m]\n[redox_head > 0, 非独立厚度]', 0, vmax,
                    thickness_kind='measured_oxidized')
                paths.append(os.path.join(save_dir, f'C_t_{key}_oxidized_mask.png'))
                mask_count += 1
            if t_red.max() > 0.01:
                _render_lithology_map(t_red, sp, None, key, 'reduced',
                    os.path.join(save_dir, f'C_t_{key}_reduced_mask.png'),
                    f'C. 条件掩膜: {label} × 还原掩膜 [m]\n[redox_head <= 0, 非独立厚度]', 0, vmax,
                    thickness_kind='measured_reduced')
                paths.append(os.path.join(save_dir, f'C_t_{key}_reduced_mask.png'))
                mask_count += 1

        if mask_count:
            print(f'  C. {label} 条件掩膜 {mask_count} 张 (氧化/还原，非独立厚度)')

    # ── 3. 守恒验证 ──
    _verify_and_report_conservation(
        cons_T, cons_t_grids, cons_p_grids, save_dir, log_details=report_details)
    print(f"  守恒图表 {len(paths)} 张 → {save_dir}/")
    return paths


def _verify_and_report_conservation(T, t_grids, p_grids, save_dir, log_details=True):
    """验证并报告守恒约束的满足情况。"""
    import json

    T_arr = np.asarray(T)
    report = {}
    log = print if log_details else vprint

    # 加和守恒: Σt_l - T
    t_sum = np.zeros_like(T_arr)
    for k, t in t_grids.items():
        t_sum += np.asarray(t).squeeze()
    sum_dev = float(np.abs(t_sum - T_arr).max())
    report['max_sum_deviation_m'] = sum_dev
    log(f"  加和守恒: max|Σt_l - T| = {sum_dev:.2e} m")

    # 比例守恒: Σp_l - 1
    p_sum = np.zeros_like(T_arr)
    for k, p in p_grids.items():
        p_sum += np.asarray(p).squeeze()
    p_dev = float(np.abs(p_sum - 1.0).max())
    report['max_proportion_deviation'] = p_dev
    log(f"  比例守恒: max|Σp_l - 1| = {p_dev:.2e}")

    # 各岩性厚度统计
    for k, t in t_grids.items():
        t_arr = np.asarray(t).squeeze()
        report[f'{k}_thickness_mean_m'] = float(np.nanmean(t_arr))
        report[f'{k}_thickness_max_m'] = float(np.nanmax(t_arr))
        report[f'{k}_thickness_min_m'] = float(np.nanmin(t_arr))

    report['T_mean_m'] = float(np.nanmean(T_arr))
    report['T_max_m'] = float(np.nanmax(T_arr))
    report['T_min_m'] = float(np.nanmin(T_arr))

    # 导出 JSON
    report_path = os.path.join(save_dir, 'conservation_verification.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    vprint(f"  守恒验证报告: {report_path}")


# ==============================================================================
# v0.8.0: 3D 岩性段分布渲染
# ==============================================================================

def render_3d_lithology_volume(proportion_3d, voxel_meta, save_path=None,
                                threshold=0.3, step=2, elev=25, azim=-60):
    """
    渲染三维岩性段分布 — 使用 proportion_head 的 per-voxel 输出。

    每体素按最大比例岩性着色:
      - 泥岩 (mudstone) → 绿色
      - 粉砂岩 (siltstone) → 蓝色
      - 砂岩 (sandstone) → 橙/红色

    参数:
      proportion_3d: (3, D, H, W) ndarray — proportion_head 输出经 softmax 后的比例
      voxel_meta: dict — 含 x_coords, y_coords, z_coords
      save_path: str
      threshold: 只显示主导比例 > threshold 的体素
      step: 下采样步长
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    p = np.asarray(proportion_3d)
    # 处理 (B, C, D, H, W) → (C, D, H, W)
    while p.ndim > 4:
        p = p[0]
    if p.ndim == 3:  # (D, H, W) single lith → add channel dim
        p = p[np.newaxis, ...]
    n_lith, D, H, W = p.shape
    lith_colors = {'mudstone': '#2ca02c', 'siltstone': '#1f77b4', 'sandstone': '#d62728'}
    lith_keys = ['mudstone', 'siltstone', 'sandstone'][:n_lith]

    # 下采样
    p_ds = p[:, ::step, ::step, ::step]
    _, D_ds, H_ds, W_ds = p_ds.shape

    # 坐标
    xc = voxel_meta.get('x_coords', np.arange(W))[::step]
    yc = voxel_meta.get('y_coords', np.arange(H))[::step]
    zc = voxel_meta.get('z_coords', np.arange(D))[::step]

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    for i, key in enumerate(lith_keys):
        mask = (p_ds[i] > threshold) & (p_ds[i] == p_ds.max(axis=0))
        if mask.any():
            zz, yy, xx = np.where(mask)
            ax.scatter(xc[xx], yc[yy], zc[zz],
                       c=lith_colors[key], alpha=0.4, s=8 * step,
                       edgecolors='none', label={'mudstone': '泥岩',
                                                 'siltstone': '粉砂岩',
                                                 'sandstone': '砂岩'}[key])

    z_axis_mode = str(voxel_meta.get('z_axis_mode', 'absolute_elevation')).lower()
    z_label = 'Depth from reference elevation (m)\n(基准深度)' if z_axis_mode in ('depth_positive_down', 'legacy_z_coords_as_depth') else 'Z absolute elevation (m)\n(绝对高程)'
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel(z_label)
    _format_axes_utm(ax)
    ax.set_title('3D 岩性段分布 (proportion_head 输出)\n'
                 f'(阈值 > {threshold}, 步长={step})', fontsize=13)
    ax.legend()
    if z_axis_mode in ('depth_positive_down', 'legacy_z_coords_as_depth'):
        ax.invert_zaxis()
    ax.view_init(elev=elev, azim=azim)

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  3D 岩性分布 → {save_path}")
    return fig


# ==============================================================================
# v0.8.0: 矿体厚度图 — 从守恒管道输出 (受岩性+总厚度约束)
# ==============================================================================

def render_ore_from_conservation(cons_t_grids, prospectivity_2d, grid_x, grid_y,
                                  lith_key='sandstone', save_path=None,
                                  title=None, borehole_table=None):
    """
    从守恒管道生成矿体厚度图 — 受岩性厚度和矿化概率双重约束。

    t_ore(x,y) = t_lith(x,y) × prospectivity(x,y)

    含义: 矿体赋存在岩性段中, 其厚度等于该岩性厚度乘以矿化概率。
    天然保证: t_ore ≤ t_lith (矿体不超过容纳它的岩性段厚度)。

    参数:
      cons_t_grids: dict — Layer 3 输出的岩性厚度 {key: (1,H,W)}
      prospectivity_2d: (H,W) ndarray — ASPNN pred_head 输出的 Z-mean 概率
      grid_x, grid_y: 网格坐标
      lith_key: 矿体主要赋存岩性 (默认 'sandstone')
      save_path: 保存路径
      title: 标题
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    t_lith = np.asarray(cons_t_grids[lith_key]).squeeze()
    prosp = np.asarray(prospectivity_2d).squeeze()

    # 矿体赋存潜势 = 岩性厚度 × 矿化概率 (模型输出, 非钻孔直接观测)
    ore_thickness = t_lith * prosp

    # 构建 sp
    sp = {
        'grid_x': grid_x, 'grid_y': grid_y,
        'x_min': grid_x[0], 'x_max': grid_x[-1],
        'y_min': grid_y[0], 'y_max': grid_y[-1],
        'fig_width': max(10, min(28, len(grid_x) / 7)),
        'fig_height': max(8, min(22, len(grid_y) / 7)),
        'marker_size': 10,
    }

    sp['classified_holes'] = borehole_table
    ore_max = float(np.nanmax(ore_thickness))
    vmax = int(np.ceil(ore_max / 5) * 5) + 5 if ore_max > 0 else 5

    _render_lithology_map(ore_thickness, sp, None, 'ore', None,
                          save_path,
                          title or f'D. 矿体赋存潜势: t_{lith_key} × prospectivity [m]',
                          0, vmax,
                          thickness_kind='model_potential',
                          contour_style='none')

    print(f"  [ore] 守恒矿体厚度: max={ore_max:.1f}m "
          f"(t_{lith_key}×prosp, Σt_l=T 约束)")
    return ore_thickness
