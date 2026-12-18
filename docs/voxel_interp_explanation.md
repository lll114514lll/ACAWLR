# voxel_interp.py — 体素插值详细解释

## ⚠ 调用状态

**被 voxel_prediction.py 调用** — 提供体素网格构建和插值功能

### 被调用的函数：
- `build_voxel_grid()` — **核心**，构建3D体素网格

### 未被调用的函数：
- `voxel_anisotropic_kde()` — 各向异性KDE [未使用，voxel_prediction有更高效的向量化实现]
- `compare_voxel_vs_idw()` — 体素vs IDW对比 [未使用]
- `plot_interp_comparison()` — 对比图绘制 [未使用]

---

## ★核心★ build_voxel_grid() — 构建3D体素网格

### 数据提取：

**输入：**
```python
x_range: (x_min, x_max)  # X方向空间范围 (米)
y_range: (y_min, y_max)  # Y方向空间范围 (米)
z_range: (z_min, z_max)  # Z方向空间范围 (米)
voxel_size: (dx, dy, dz) # 体素尺寸 (米), 默认 (50, 50, 25)
```

**体素数量计算：**
```python
nx = max(1, int((x_max - x_min) / dx))
ny = max(1, int((y_max - y_min) / dy))
nz = max(1, int((z_max - z_min) / dz))
```

**体素中心坐标：**
```python
# 每个体素中心 = 网格起始 + 半个体素尺寸
xs = np.linspace(x_min + dx/2, x_max - dx/2, nx)  # X方向中心
ys = np.linspace(y_min + dy/2, y_max - dy/2, ny)  # Y方向中心
zs = np.linspace(z_min + dz/2, z_max - dz/2, nz)  # Z方向中心

# 3D meshgrid (注意indexing='ij' → Z/Y/X顺序)
zz, yy, xx = np.meshgrid(zs, ys, xs, indexing='ij')
# zz, yy, xx 形状: (nz, ny, nx)

# 展平为体素中心点列表
centers = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
# shape: (nz*ny*nx, 3)
```

**返回：**
```python
voxel_centers: np.ndarray, shape=(nz*ny*nx, 3), dtype=float64
  — 所有体素的中心坐标 (x, y, z)，按Z/Y/X主序排列

grid_shape: tuple (nz, ny, nx)
  — 体素网格维度

voxel_meta: dict
  {
    'x_coords': np.ndarray (nx,),   # X方向体素中心坐标
    'y_coords': np.ndarray (ny,),   # Y方向体素中心坐标
    'z_coords': np.ndarray (nz,),   # Z方向体素中心坐标
    'origin': np.ndarray (3,),      # (x_min, y_min, z_min)
    'spacing': np.ndarray (3,),     # (dx, dy, dz)
    'shape': tuple (nz, ny, nx),    # 网格形状
  }
```

---

## voxel_anisotropic_kde() — 各向异性KDE [未使用]

### 算法：
```python
# 对每个体素中心:
for center in voxel_centers:
    # 用KDTree查找半径内邻近样本点
    nearby = points[idxs]  # (k, 3) 邻近样本点坐标
    vals = values[idxs]    # (k,) 对应值
    
    # 各向异性高斯核
    dx = (nearby[:,0] - center[0]) / xy_bandwidth  # 水平方向
    dy = (nearby[:,1] - center[1]) / xy_bandwidth
    dz = (nearby[:,2] - center[2]) / z_bandwidth   # 垂直方向 (不同带宽!)
    kernel = exp(-0.5 × (dx² + dy² + dz²))
    
    # 加权平均
    voxel_value = Σ(kernel × vals) / Σ(kernel)
```

**注意：** 此函数未被实际使用，因为 `voxel_prediction.py` 中的 `build_voxel_from_tabular()` 实现了更高效的向量化版本（O(n_samples) 而非 O(n_voxels × k)）。

---

## compare_voxel_vs_idw() — 体素vs IDW对比 [未使用]

### 返回数据：
```python
idw_grid: np.ndarray, shape=(ny, nx), dtype=float32 — IDW插值结果
voxel_grid: np.ndarray, shape=(ny, nx), dtype=float32 — 体素Z均值投影
diff_grid: np.ndarray, shape=(ny, nx), dtype=float32 — 差异 (体素-IDW)
metrics: dict
  {
    'idw_mean': float,
    'voxel_mean': float,
    'diff_mean': float,        # 平均绝对差异
    'correlation': float,      # 两种结果的相关系数
  }
```

**为什么未使用？** 当前项目使用ASP NN体素模型，不需要对比IDW vs 体素。

---

## plot_interp_comparison() — 对比图 [未使用]

3个子图的并排对比面板，未在 pipeline 中调用。
