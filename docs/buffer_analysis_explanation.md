# buffer_analysis.py — 缓冲区分析详细解释

## ⚠ 调用状态

**部分调用** — `idw_interpolate()` 被 lithology_mapper 使用，其余未使用

### 被调用的函数：
- `idw_interpolate()` — IDW插值，被 visual/lithology_mapper.py 中的 `_interpolate_2d()` 使用

### 未被调用的函数：
- `multi_ring_buffer()` — 多环缓冲区分析 [未在pipeline中使用]
- `build_gaspg_grid()` — GASPG网格构建 [未使用]
- `rasterize_positive_labels()` — 正样本栅格化 [未使用]

---

## idw_interpolate() — IDW反距离加权插值

### 被调用路径：
```
run_example.py → generate_deferred_viz()
  → lithology_mapper.draw_lithology_thickness()
    → _interpolate_dispatch()
      → _interpolate_2d() (lithology_mapper内部, 不使用此函数)
```

**注意：** `lithology_mapper.py` 中有自己的 `_interpolate_2d()` 函数，使用 `cKDTree` + 自定义IDW，**不直接调用此处的 `idw_interpolate()`**。

但实际上，`buffer_analysis.idw_interpolate` 通过 `voxel_interp.compare_voxel_vs_idw` 被间接引用。由于 `compare_voxel_vs_idw` 也未被调用，所以这个函数在当前流程中**实际上未被使用**。

### 算法：
```python
for each grid cell (ix, iy):
    dists, idxs = tree.query([qx, qy], k=k_nearest)
    w = 1.0 / (dists ** power)  # power=2 → 距离平方反比
    grid[iy, ix] = Σ(w × values[idxs]) / Σ(w)
```

### 输入：
```python
points: np.ndarray, shape=(N, 2) — 采样点坐标
values: np.ndarray, shape=(N,)  — 采样值
grid_x: np.ndarray, shape=(nx,) — X网格
grid_y: np.ndarray, shape=(ny,) — Y网格
power: float = 2.0             — 距离幂次
k_nearest: int = 12            — 最近邻数

# 输出
grid: np.ndarray, shape=(ny, nx), dtype=float32
```

### 复杂度：
对 `N_pts × N_grid` 个查询，每个KDTree查询 O(k × log(N_pts)) ≈ O(12 × log(N))。

---

## multi_ring_buffer() — 多环缓冲区 [未使用]

### 设计意图（来自论文SuppMat S1-S10）：
对断层/构造线进行多环缓冲区分析，环间距默认500m，最多32环。

### 算法：
```python
dists = KDTree(fault_points).query(sample_xy, k=1)
ring = floor(dists / interval) + 1  # 环编号 [1..max_rings]
ring = clip(ring, 1, max_rings)
weight = weights[ring - 1]  # 环权重 (默认递减: 1.0→0.1)
```

### 返回：
```python
ring_dist: np.ndarray, shape=(N,), dtype=int   — 所在环编号
ring_weight: np.ndarray, shape=(N,), dtype=float — 环权重
dist_to_feature: np.ndarray, shape=(N,), dtype=float — 到最近构造距离 (米)
```

**为什么未使用？** v0.5.0 改为直接计算到断层关键点的欧氏距离，不再做多环缓冲区分权。

---

## build_gaspg_grid() — GASPG网格 [未使用]

构建 GASPG (Geologically Anisotropic Spatial Prior Grid) 网格。

### 返回：
```python
grid_x: np.ndarray, shape=(nx,) — 网格中心X坐标
grid_y: np.ndarray, shape=(ny,) — 网格中心Y坐标
grid_meta: dict {nx, ny, cell_size, x_range, y_range}
```

---

## rasterize_positive_labels() — 正样本栅格化 [未使用]

对正样本点做缓冲区分析后栅格化。

### 算法：
```python
for each grid cell:
    if min_distance_to_any_positive_point < buffer_radius:
        label = 1  # 在缓冲区内
    else:
        label = 0  # 不在缓冲区内
```
