"""
体素插值与IDW插值对比模块

将钻孔数据通过体素化插值(3D)和IDW插值(2D)两种方式处理,
对比两种方法的预测效果。

体素插值: 在3D空间中对钻孔岩性段构建体素网格, 用各向异性核密度估计
IDW插值:  在2D平面上对采样点做反距离加权插值
"""

import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter


def build_voxel_grid(x_range, y_range, z_range, voxel_size=(50, 50, 25)):
    """
    构建三维体素网格 (向上取整确保完全覆盖)。

    参数:
      x_range: (x_min, x_max)
      y_range: (y_min, y_max)
      z_range: (z_min, z_max)
      voxel_size: (dx, dy, dz) 体素尺寸 (米)

    返回:
      voxel_centers: (nx*ny*nz, 3) 体素中心坐标
      grid_shape: (nz, ny, nx)
      voxel_meta: dict
    """
    dx, dy, dz = voxel_size
    x_min, x_max = x_range
    y_min, y_max = y_range
    z_min, z_max = z_range

    # v0.6.1: 向上取整, 确保网格完全覆盖目标范围
    nx = max(1, math.ceil((x_max - x_min) / dx))
    ny = max(1, math.ceil((y_max - y_min) / dy))
    nz = max(1, math.ceil((z_max - z_min) / dz))

    xs = np.linspace(x_min + dx / 2, x_min + dx / 2 + (nx - 1) * dx, nx)
    ys = np.linspace(y_min + dy / 2, y_min + dy / 2 + (ny - 1) * dy, ny)
    zs = np.linspace(z_min + dz / 2, z_min + dz / 2 + (nz - 1) * dz, nz)

    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing='ij')
    centers = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    return centers, (nz, ny, nx), {
        'x_coords': xs, 'y_coords': ys, 'z_coords': zs,
        'origin': np.array([x_min, y_min, z_min]),
        'spacing': np.array([dx, dy, dz]),
        'shape': (nz, ny, nx),
    }


def voxel_anisotropic_kde(points, values, voxel_centers, grid_shape,
                           xy_bandwidth=50.0, z_bandwidth=25.0,
                           voxel_size=None):
    """
    各向异性体素核密度估计 (3D anisotropic KDE with ellipsoid filter).

    水平方向 (XY) 和垂直方向 (Z) 使用不同的带宽,
    反映地质体在水平和垂直方向的各向异性。

    检索策略:
      1. 粗筛: 以 max(xy_bandwidth, z_bandwidth) * 3 为半径做 ball query
      2. 精筛: 椭球邻域 — 各向异性高斯核加权, dx/dy 用 xy_bandwidth, dz 用 z_bandwidth

    参数:
      points: (N, 3) 采样点坐标 (x, y, z_absolute)
      values: (N,) 采样值
      voxel_centers: (M, 3) 体素中心
      grid_shape: (nz, ny, nx) 体素网格形状
      xy_bandwidth: XY 方向带宽 (米), 自动 clamp 到 1.0~1.5x voxel_xy
      z_bandwidth: Z 方向带宽 (米), 自动 clamp 到 1.0~1.5x voxel_z
      voxel_size: (dx, dy, dz) 可选, 用于带宽约束

    返回:
      voxel_values: (nz, ny, nx) 体素值
    """
    if voxel_size is not None:
        vx, vy, vz = voxel_size[:3]
        xy_bandwidth = max(vx, min(xy_bandwidth, vx * 1.5))
        z_bandwidth = max(vz, min(z_bandwidth, vz * 1.5))

    nz, ny, nx = grid_shape

    # 粗筛半径: 取 xy/z 带宽中较大者的 3 倍
    search_radius = max(xy_bandwidth, z_bandwidth) * 3.0
    tree = cKDTree(points)
    voxel_values = np.zeros(len(voxel_centers), dtype=np.float32)

    # 预计算归一化分母的倒数
    inv_xy2 = 1.0 / (2.0 * xy_bandwidth * xy_bandwidth)
    inv_z2 = 1.0 / (2.0 * z_bandwidth * z_bandwidth)

    for i, center in enumerate(voxel_centers):
        # ── 粗筛: ball query ──
        idxs = tree.query_ball_point(center, r=search_radius)
        if len(idxs) == 0:
            voxel_values[i] = 0.0
            continue

        nearby = points[idxs]
        vals = values[idxs]

        # ── 精筛: 各向异性高斯核加权 ──
        dx = nearby[:, 0] - center[0]
        dy = nearby[:, 1] - center[1]
        dz = nearby[:, 2] - center[2]
        # 椭球距离: dx²/(2σxy²) + dy²/(2σxy²) + dz²/(2σz²)
        kernel = np.exp(-(dx * dx + dy * dy) * inv_xy2 - dz * dz * inv_z2)
        k_sum = kernel.sum()
        voxel_values[i] = np.sum(kernel * vals) / (k_sum + 1e-8) if k_sum > 1e-8 else 0.0

    return voxel_values.reshape(nz, ny, nx)


def compare_voxel_vs_idw(drillhole_df, feature_col, grid_x, grid_y,
                          xy_bandwidth=200.0, idw_power=2.0):
    """
    对比体素插值与 IDW 插值的效果 (不使用高程带分组)。

    对同一特征列分别进行体素3D插值和IDW 2D插值, 返回两种结果和差异。
    v0.6.1: 移除高程带分组, 所有高程统一处理。

    参数:
      drillhole_df: 钻孔数据 (含 x, y, z_absolute, feature_col)
      feature_col: 要插值的特征列名
      grid_x, grid_y: IDW 网格坐标
      xy_bandwidth: 体素插值的XY带宽
      idw_power: IDW 幂次

    返回:
      idw_grid: (ny, nx) IDW 插值结果
      voxel_grid: (ny, nx) 体素插值结果 (取Z轴均值投影)
      diff_grid: (ny, nx) 差异
      metrics: dict 对比指标
    """
    from ACAWLR.buffer_analysis import idw_interpolate

    points_2d = drillhole_df[['x', 'y']].values
    values = drillhole_df[feature_col].values

    # ── v0.6.1: 有效值掩膜 (过滤 NaN/Inf) ──
    valid_mask = np.isfinite(values)
    if not valid_mask.all():
        n_invalid = (~valid_mask).sum()
        print(f"  [compare] {feature_col}: 过滤 {n_invalid} 个无效值")
        points_2d = points_2d[valid_mask]
        values = values[valid_mask]

    # IDW
    idw_grid = idw_interpolate(points_2d, values, grid_x, grid_y, power=idw_power)

    # Voxel (3D → Z轴均值投影, 不区分高程带)
    z_col = 'z_absolute' if 'z_absolute' in drillhole_df.columns else 'z'
    points_3d = drillhole_df[['x', 'y', z_col]].values
    if not valid_mask.all():
        points_3d = points_3d[valid_mask]
    z_range = (points_3d[:, 2].min(), points_3d[:, 2].max())

    # 体素尺寸与 grid 分辨率匹配
    vx = grid_x[1] - grid_x[0]
    vy = grid_y[1] - grid_y[0]
    vz = 25.0

    voxel_centers, shape, meta = build_voxel_grid(
        (grid_x.min(), grid_x.max()),
        (grid_y.min(), grid_y.max()),
        z_range, voxel_size=(vx, vy, vz))

    voxel_3d = voxel_anisotropic_kde(
        points_3d, values, voxel_centers, shape,
        xy_bandwidth=xy_bandwidth, z_bandwidth=50.0,
        voxel_size=(vx, vy, vz))  # v0.6.1: 传入体素尺寸用于带宽约束

    # Voxel Z-mean projection to 2D
    voxel_2d = voxel_3d.mean(axis=0)  # (ny, nx)

    # Difference
    diff = voxel_2d - idw_grid

    # ── v0.6.1: 相关性计算前做有效值掩膜 ──
    idw_flat = idw_grid.ravel()
    vox_flat = voxel_2d.ravel()
    corr_mask = np.isfinite(idw_flat) & np.isfinite(vox_flat)
    if corr_mask.any():
        correlation = float(np.corrcoef(idw_flat[corr_mask], vox_flat[corr_mask])[0, 1])
    else:
        correlation = 0.0

    metrics = {
        'idw_mean': float(np.nanmean(idw_grid)),
        'voxel_mean': float(np.nanmean(voxel_2d)),
        'diff_mean': float(np.nanmean(np.abs(diff))),
        'correlation': correlation,
    }

    return idw_grid, voxel_2d, diff, metrics


def plot_interp_comparison(idw_grid, voxel_grid, diff_grid, metrics,
                            grid_x, grid_y, feature_name='',
                            save_path=None):
    """
    绘制 IDW vs 体素插值对比图。

    参数:
      idw_grid, voxel_grid, diff_grid: (ny, nx)
      metrics: compare_voxel_vs_idw 返回的指标
      grid_x, grid_y: 网格坐标
      feature_name: 特征名
      save_path: 保存路径
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import os

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    titles = [
        f'IDW {feature_name}',
        f'体素3D {feature_name}',
        f'差异 (体素-IDW)\n相关={metrics["correlation"]:.3f}'
    ]
    grids = [idw_grid, voxel_grid, diff_grid]
    cmaps = ['viridis', 'viridis', 'RdBu_r']

    for ax, grid, title, cmap in zip(axes, grids, titles, cmaps):
        im = ax.pcolormesh(grid_x, grid_y, grid, cmap=cmap, shading='auto')
        ax.set_title(title)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_aspect('equal')
        ax.ticklabel_format(style='plain', axis='both', useOffset=False)
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"  插值对比图已保存: {save_path}")

    return fig
