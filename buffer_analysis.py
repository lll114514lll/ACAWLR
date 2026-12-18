"""
多环缓冲区分析模块 (参考 SuppMat: multi-ring buffer analysis)

论文方法:
  对断层(anticlines)和地层接触带(formation contacts)进行多环缓冲区分析,
  间隔 0.5 km, 最多 16 环, 每环赋予对应权重。

  同时对地球化学数据进行 IDW 插值, 网格化为 1 km × 1 km 单元。

公式参考 (SuppMat S1-S10):
  GNNWR: ŷ_i = Σ w_k(u_i,v_i) × β̂_k(OLS) × x_ik
  其中 w_k 由 SpatialWeightNetwork 学习。
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def multi_ring_buffer(points, sample_xy, ring_interval=50.0, max_rings=32,
                       weights=None):
    """
    对断层/构造线进行多环缓冲区分, 计算每个采样点到最近构造的距离权重。

    参数:
      points: (M, 2) 断层点坐标
      sample_xy: (N, 2) 采样点坐标
      ring_interval: 环间距 (米), 默认 500m (论文默认)
      max_rings: 最大环数, 默认 16
      weights: 各环的权重 (长度 max_rings 或 None=均匀递减)

    返回:
      ring_dist: (N,) 所在环编号 [1..max_rings]
      ring_weight: (N,) 环权重
      dist_to_feature: (N,) 到最近构造点的距离 (米)
    """
    tree = cKDTree(points)
    dists, _ = tree.query(sample_xy, k=1)
    ring_dist = np.clip(np.floor(dists / ring_interval).astype(int) + 1, 1, max_rings)

    if weights is None:
        weights = np.linspace(1.0, 0.1, max_rings)
    else:
        weights = np.asarray(weights)
    ring_weight = weights[np.clip(ring_dist - 1, 0, max_rings - 1)]

    return ring_dist, ring_weight, dists


def idw_interpolate(points, values, grid_x, grid_y, power=2.0, k_nearest=12):
    """
    对散点地球化学数据进行 IDW 插值 (参考论文).

    参数:
      points: (N, 2) 采样点坐标
      values: (N,) 地球化学值
      grid_x: (nx,) X 轴网格
      grid_y: (ny,) Y 轴网格
      power: IDW 幂次 (默认 2)
      k_nearest: 最近邻数

    返回:
      grid: (ny, nx) 插值网格
    """
    nx, ny = len(grid_x), len(grid_y)
    tree = cKDTree(points)

    # Vectorized: query all grid points at once
    gx, gy = np.meshgrid(grid_x, grid_y)
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    dists, idxs = tree.query(grid_pts, k=min(k_nearest, len(points)))
    if dists.ndim == 1:
        dists = dists[:, np.newaxis]
        idxs = idxs[:, np.newaxis]
    dists = np.maximum(dists, 1e-6)
    w = 1.0 / (dists ** power)
    w_sum = w.sum(axis=1)
    grid_flat = np.sum(w * values[idxs], axis=1) / np.maximum(w_sum, 1e-12)
    grid = grid_flat.reshape(ny, nx).astype(np.float32)
    return grid


def build_gaspg_grid(x_range, y_range, cell_size=100.0):
    """
    构建 GASPG (Geologically Anisotropic Spatial Prior Grid) 网格.

    论文使用 120×100 网格 (1km cells). 返回网格坐标和元信息.

    参数:
      x_range: (x_min, x_max)
      y_range: (y_min, y_max)
      cell_size: 网格单元大小 (米), 默认 1000m

    返回:
      grid_x, grid_y: 网格中心坐标
      grid_meta: dict
    """
    x_min, x_max = x_range
    y_min, y_max = y_range
    nx = max(1, int((x_max - x_min) / cell_size))
    ny = max(1, int((y_max - y_min) / cell_size))
    grid_x = np.linspace(x_min + cell_size / 2, x_max - cell_size / 2, nx)
    grid_y = np.linspace(y_min + cell_size / 2, y_max - cell_size / 2, ny)
    return grid_x, grid_y, {'nx': nx, 'ny': ny, 'cell_size': cell_size,
                             'x_range': x_range, 'y_range': y_range}


def rasterize_positive_labels(positive_xy, grid_x, grid_y, buffer_radius=200.0):
    """
    对正样本点进行缓冲区分析后栅格化 (论文: 2km buffer around 20 positive points).

    参数:
      positive_xy: (P, 2) 正样本坐标
      grid_x, grid_y: 网格坐标
      buffer_radius: 缓冲区半径 (米), 默认 2000m

    返回:
      label_grid: (ny, nx) 0/1 标签网格
    """
    ny, nx = len(grid_y), len(grid_x)
    label_grid = np.zeros((ny, nx), dtype=np.uint8)
    tree = cKDTree(positive_xy)

    xx, yy = np.meshgrid(grid_x, grid_y)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    dists, _ = tree.query(grid_points, k=1, distance_upper_bound=buffer_radius)
    inside = dists < buffer_radius
    label_grid.ravel()[inside] = 1
    return label_grid
