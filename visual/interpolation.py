#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 三维空间插值模块

提供从稀疏采样点到规则3D网格的插值方法:
  - IDW (Inverse Distance Weighting) — 快速、局部
  - RBF (Radial Basis Function) — 平滑、全局
  - Kriging (Ordinary / Simple) — 地质统计最优
  - 分块并行: 大数据自动分块处理

所有方法输入/输出统一:
  - points: (N, 3) float — 样点坐标 (x, y, z)
  - values: (N,) float — 样点值
  - grid_spec: dict {x_range, y_range, z_range, spacing} 或 (nx, ny, nz)
  - 返回: (grid_values, grid_x, grid_y, grid_z) 或 dict
"""

import numpy as np
from scipy.spatial import cKDTree
import warnings


# ==============================================================================
# 网格构建
# ==============================================================================

def build_3d_grid(points=None, bounds=None, spacing=10.0, nx=None, ny=None, nz=None,
                  padding=0.05):
    """
    构建规则三维网格。

    参数:
      points: (N,3) 样点坐标, 用于自动推断范围
      bounds: dict {'x_range': (min,max), 'y_range': (min,max), 'z_range': (min,max)}
      spacing: 网格间距 (m), 当 nx/ny/nz 未指定时使用
      nx, ny, nz: 网格分辨率 (覆盖 spacing)
      padding: 边界外扩比例

    返回:
      grid_spec: dict {
        'grid_x': (nx,) array, 'grid_y': (ny,) array, 'grid_z': (nz,) array,
        'nx': int, 'ny': int, 'nz': int,
        'spacing': (dx, dy, dz), 'origin': (x0, y0, z0),
        'bounds': {x_range, y_range, z_range},
        'shape': (ny, nx, nz) — 注意: Y 在前 (行优先)
      }
    """
    if bounds is not None:
        x_range = bounds['x_range']
        y_range = bounds['y_range']
        z_range = bounds['z_range']
    elif points is not None:
        points = np.asarray(points)
        x_range = (points[:, 0].min(), points[:, 0].max())
        y_range = (points[:, 1].min(), points[:, 1].max())
        z_range = (points[:, 2].min(), points[:, 2].max())
    else:
        raise ValueError("必须提供 points 或 bounds")

    # 外扩
    x_pad = (x_range[1] - x_range[0]) * padding
    y_pad = (y_range[1] - y_range[0]) * padding
    z_pad = (z_range[1] - z_range[0]) * padding
    x_min, x_max = x_range[0] - x_pad, x_range[1] + x_pad
    y_min, y_max = y_range[0] - y_pad, y_range[1] + y_pad
    z_min, z_max = z_range[0] - z_pad, z_range[1] + z_pad

    # 分辨率
    if nx is None:
        nx = max(2, int(np.ceil((x_max - x_min) / spacing) + 1))
    if ny is None:
        ny = max(2, int(np.ceil((y_max - y_min) / spacing) + 1))
    if nz is None:
        nz = max(2, int(np.ceil((z_max - z_min) / spacing) + 1))

    grid_x = np.linspace(x_min, x_max, nx)
    grid_y = np.linspace(y_min, y_max, ny)
    grid_z = np.linspace(z_min, z_max, nz)

    dx = (x_max - x_min) / (nx - 1) if nx > 1 else 1.0
    dy = (y_max - y_min) / (ny - 1) if ny > 1 else 1.0
    dz = (z_max - z_min) / (nz - 1) if nz > 1 else 1.0

    return {
        'grid_x': grid_x,
        'grid_y': grid_y,
        'grid_z': grid_z,
        'nx': nx, 'ny': ny, 'nz': nz,
        'spacing': (dx, dy, dz),
        'origin': (x_min, y_min, z_min),
        'bounds': {
            'x_range': (x_min, x_max),
            'y_range': (y_min, y_max),
            'z_range': (z_min, z_max),
        },
        'shape': (ny, nx, nz),  # 行优先: Y × X × Z
    }


def grid_coordinates(grid_spec):
    """返回网格所有体素中心坐标 (M, 3), M = nx * ny * nz。"""
    X, Y, Z = np.meshgrid(
        grid_spec['grid_x'],
        grid_spec['grid_y'],
        grid_spec['grid_z'],
        indexing='ij'
    )
    # indexing='ij': (nx, ny, nz) for each
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


# ==============================================================================
# IDW 插值
# ==============================================================================

def idw_3d(points, values, grid_spec, power=2, k_nearest=8, max_distance=None):
    """
    三维 Inverse Distance Weighting 插值。

    参数:
      points: (N, 3) 样点坐标
      values: (N,) 样点值
      grid_spec: build_3d_grid 返回的网格规格
      power: 距离权重幂次 (默认 2)
      k_nearest: 每个网格点使用的最近样点数
      max_distance: 搜索半径 (m), None=不限制

    返回:
      grid_vals: (ny, nx, nz) 插值结果, Y 在前
    """
    points = np.asarray(points, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    # 剔除 NaN 值
    valid = ~np.isnan(values)
    if not valid.all():
        points = points[valid]
        values = values[valid]

    tree = cKDTree(points)
    grid_coords = grid_coordinates(grid_spec)
    n_grid = len(grid_coords)

    if max_distance is not None:
        dists, idxs = tree.query(grid_coords, k=k_nearest,
                                  distance_upper_bound=max_distance)
    else:
        dists, idxs = tree.query(grid_coords, k=k_nearest)

    # dists / idxs: (n_grid, k_nearest), inf for out-of-range
    eps = 1e-10
    dists = np.maximum(dists, eps)

    # 处理超出搜索半径的点
    if max_distance is not None:
        valid_mask = dists < np.inf
    else:
        valid_mask = np.ones_like(dists, dtype=bool)

    # 计算权重
    weights = 1.0 / (dists ** power)
    weights[~valid_mask] = 0.0

    # 加权平均
    neighbor_vals = values[idxs]
    neighbor_vals[~valid_mask] = 0.0

    w_sum_raw = weights.sum(axis=1)
    w_sum = w_sum_raw.copy()
    w_sum[w_sum < eps] = 1.0  # 避免除零

    grid_flat = (weights * neighbor_vals).sum(axis=1) / w_sum
    grid_flat[w_sum_raw < eps * 2] = np.nan

    ny, nx, nz = grid_spec['shape']
    # 注意: grid_coordinates 使用 'ij' indexing -> (nx, ny, nz)
    # 变形为 (ny, nx, nz) — Y 在前
    grid_vals = grid_flat.reshape((nx, ny, nz)).transpose(1, 0, 2)

    return grid_vals


# ==============================================================================
# RBF 插值
# ==============================================================================

def rbf_3d(points, values, grid_spec, kernel='thin_plate_spline',
           smoothing=0.0, subsample=None):
    """
    三维 Radial Basis Function 插值。

    参数:
      points: (N, 3) 样点坐标
      values: (N,) 样点值
      grid_spec: 网格规格
      kernel: 'thin_plate_spline', 'multiquadric', 'inverse_multiquadric',
              'gaussian', 'linear', 'cubic', 'quintic'
      smoothing: 平滑参数 (越大越平滑, 但偏离数据)
      subsample: 若样点过多 (>2000), 随机降采样到此数量

    返回:
      grid_vals: (ny, nx, nz)
    """
    from scipy.interpolate import RBFInterpolator

    points = np.asarray(points, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    valid = ~np.isnan(values)
    points = points[valid]
    values = values[valid]

    if subsample and len(points) > subsample:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(points), subsample, replace=False)
        points = points[idx]
        values = values[idx]

    rbf = RBFInterpolator(points, values, kernel=kernel,
                          smoothing=smoothing)
    grid_coords = grid_coordinates(grid_spec)
    grid_flat = rbf(grid_coords)

    ny, nx, nz = grid_spec['shape']
    grid_vals = grid_flat.reshape((nx, ny, nz)).transpose(1, 0, 2)

    return grid_vals


# ==============================================================================
# Kriging 插值 (使用 GSTools)
# ==============================================================================

def kriging_3d(points, values, grid_spec,
               method='ordinary', variogram_model='spherical',
               max_points=1500, subsample_variogram=3000):
    """
    三维 Kriging 插值 (需要 GSTools)。

    参数:
      points: (N, 3) 样点坐标
      values: (N,) 样点值
      grid_spec: 网格规格
      method: 'ordinary' 或 'simple'
      variogram_model: 'spherical', 'exponential', 'gaussian', 'matern'
      max_points: kriging 每次解算使用的最大邻域点数
      subsample_variogram: variogram 拟合降采样

    返回:
      grid_vals: (ny, nx, nz), 失败时回退到 IDW
    """
    try:
        import gstools as gs
    except ImportError:
        warnings.warn("GSTools 未安装, 回退到 IDW 插值")
        return idw_3d(points, values, grid_spec, power=2, k_nearest=8)

    points = np.asarray(points, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    valid = ~np.isnan(values)
    points = points[valid]
    values = values[valid]

    # 坐标去均值和缩放 (提高数值稳定性)
    p_mean = points.mean(axis=0)
    p_std = points.std(axis=0)
    p_std[p_std < 1e-6] = 1.0
    points_norm = (points - p_mean) / p_std

    # Variogram 拟合
    bin_edges = np.linspace(0, 1.5, 30)
    # 使用降采样点
    n_vario = min(len(points), subsample_variogram)
    idx_vario = np.random.RandomState(42).choice(len(points), n_vario, replace=False)
    try:
        bin_center, gamma = gs.vario_estimate(
            points_norm[idx_vario], values[idx_vario], bin_edges
        )
        fit_model = gs.Stable(dim=3)
        fit_model.fit_variogram(bin_center, gamma)
    except Exception:
        # variogram 拟合失败, 使用默认模型
        fit_model = gs.Spherical(dim=3, var=np.var(values), len_scale=1.0)

    # Conditional field
    grid_coords_norm = (grid_coordinates(grid_spec) - p_mean) / p_std
    try:
        krige = gs.krige.Ordinary(fit_model, points_norm.T, values,
                                   # 使用分块方式处理大网格
                                   )
        # GSTools 的 unstructured kriging
        grid_flat = krige.unstructured(grid_coords_norm.T)
    except Exception:
        warnings.warn("Kriging 失败, 回退到 IDW")
        return idw_3d(points, values, grid_spec, power=2, k_nearest=8)

    ny, nx, nz = grid_spec['shape']
    if isinstance(grid_flat, tuple):
        grid_flat = grid_flat[0]  # (field, variance)
    grid_vals = grid_flat.reshape((nx, ny, nz)).transpose(1, 0, 2)

    return grid_vals


# ==============================================================================
# 统一插值接口
# ==============================================================================

def interpolate_3d(points, values, grid_spec=None,
                   method='idw', **kwargs):
    """
    统一三维插值接口。

    参数:
      points: (N, 3) 样点坐标
      values: (N,) 样点值
      grid_spec: dict, build_3d_grid 的返回; None 则自动构建
      method: 'idw', 'rbf', 'kriging'
      **kwargs: 传递给具体插值方法的参数
        - idw: power, k_nearest, max_distance
        - rbf: kernel, smoothing, subsample
        - kriging: variogram_model

    返回:
      (grid_vals, grid_spec)
        grid_vals: (ny, nx, nz) ndarray
        grid_spec: dict
    """
    if grid_spec is None:
        grid_spec = build_3d_grid(points=points, **kwargs)

    method = method.lower()
    if method == 'idw':
        grid_vals = idw_3d(points, values, grid_spec,
                           power=kwargs.get('power', 2),
                           k_nearest=kwargs.get('k_nearest', 8),
                           max_distance=kwargs.get('max_distance', None))
    elif method == 'rbf':
        grid_vals = rbf_3d(points, values, grid_spec,
                           kernel=kwargs.get('kernel', 'thin_plate_spline'),
                           smoothing=kwargs.get('smoothing', 0.0),
                           subsample=kwargs.get('subsample', 2000))
    elif method == 'kriging':
        grid_vals = kriging_3d(points, values, grid_spec,
                               method=kwargs.get('kriging_method', 'ordinary'),
                               variogram_model=kwargs.get('variogram_model', 'spherical'))
    else:
        raise ValueError(f"未知插值方法: {method}, 可选: idw, rbf, kriging")

    return grid_vals, grid_spec


# ==============================================================================
# 等值面提取 (Marching Cubes)
# ==============================================================================

def extract_isosurfaces(grid_vals, grid_spec, isovalues,
                         smooth_iterations=0, decimate_ratio=None):
    """
    从三维网格提取等值面 (Marching Cubes)。

    参数:
      grid_vals: (ny, nx, nz) ndarray
      grid_spec: 网格规格
      isovalues: list of float — 等值面阈值列表
      smooth_iterations: Laplacian 平滑迭代次数
      decimate_ratio: 简化比例 (0-1), None=不简化

    返回:
      surfaces: list of dict:
        {'vertices': (V, 3), 'faces': (F, 3), 'value': float, 'normals': (V, 3)}
    """
    try:
        from skimage.measure import marching_cubes
    except ImportError:
        warnings.warn("scikit-image 未安装, 无法提取等值面。请: pip install scikit-image")
        return []

    ny, nx, nz = grid_spec['shape']
    dx, dy, dz = grid_spec['spacing']
    ox, oy, oz = grid_spec['origin']

    surfaces = []
    grid_filled = np.nan_to_num(grid_vals, nan=0.0)

    # 转置为 (nx, ny, nz) — marching_cubes 期望的坐标顺序
    # grid_vals is (ny, nx, nz), marching_cubes uses (z, y, x) or just needs consistent spacing
    # skimage.marching_cubes: volume is (z, y, x) for 3D medical images
    # Our grid_vals is (ny, nx, nz) where ny=Y, nx=X, nz=Z
    # marching_cubes expects: (nz, ny, nx) with spacing (dz, dy, dx)
    volume = grid_filled.transpose(2, 0, 1)  # (nz, ny, nx)
    mcube_spacing = (dz, dy, dx)

    for iso in isovalues:
        try:
            verts, faces, normals, _ = marching_cubes(
                volume, level=iso, spacing=mcube_spacing,
                allow_degenerate=False
            )
            if len(verts) < 12:  # 至少4个三角面
                continue

            # 应用原点偏移: marching_cubes 以 (0,0,0) 为原点
            verts[:, 0] += oz  # Z
            verts[:, 1] += oy  # Y
            verts[:, 2] += ox  # X

            # 重新排列为 (X, Y, Z) 顺序
            verts_xyz = verts[:, [2, 1, 0]]  # → (X, Y, Z)

            # 可选: Laplacian 平滑
            if smooth_iterations > 0:
                verts_xyz = _laplacian_smooth(verts_xyz, faces,
                                              iterations=smooth_iterations)

            # 可选: 网格简化
            if decimate_ratio and decimate_ratio < 1.0:
                verts_xyz, faces = _decimate_mesh(verts_xyz, faces, decimate_ratio)

            surfaces.append({
                'vertices': verts_xyz,
                'faces': faces,
                'value': iso,
                'normals': normals if normals.shape[1] == 3 else None,
            })
        except Exception as e:
            warnings.warn(f"等值面 {iso} 提取失败: {e}")

    return surfaces


def _laplacian_smooth(vertices, faces, iterations=3, lambda_factor=0.3):
    """简易 Laplacian 网格平滑。"""
    import numpy as np
    verts = vertices.copy()
    n_verts = len(verts)

    # 构建邻接表
    adjacency = {i: set() for i in range(n_verts)}
    for f in faces:
        for i in range(3):
            adjacency[f[i]].add(f[(i + 1) % 3])
            adjacency[f[i]].add(f[(i + 2) % 3])

    for _ in range(iterations):
        new_verts = verts.copy()
        for i in range(n_verts):
            neighbors = list(adjacency[i])
            if len(neighbors) > 0:
                centroid = verts[neighbors].mean(axis=0)
                new_verts[i] = verts[i] + lambda_factor * (centroid - verts[i])
        verts = new_verts

    return verts


def _decimate_mesh(vertices, faces, ratio):
    """使用 pyvista 简化网格 (需要 pyvista)。"""
    try:
        import pyvista as pv
        poly = pv.PolyData(vertices, np.hstack([
            np.full((len(faces), 1), 3), faces
        ]))
        target = max(4, int(len(faces) * ratio))
        decimated = poly.decimate(target_reduction=1.0 - ratio)
        return decimated.points, decimated.faces.reshape(-1, 4)[:, 1:]
    except ImportError:
        # 无 pyvista, 仅随机丢弃 (粗糙)
        n_keep = max(4, int(len(faces) * ratio))
        keep_idx = np.random.RandomState(42).choice(len(faces), n_keep, replace=False)
        return vertices, faces[keep_idx]
