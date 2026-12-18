# voxel_prediction.py — 体素预测管道详细解释

## ⚠ 调用状态

**被 run_example.py 调用** — demo_voxel_mode() → run_voxel_prediction()

### 被调用的函数/类：
- `VoxelPredictionPipeline` — **核心类**，体素预测管道
- `run_voxel_prediction()` — **核心入口**，一站式体素预测
- `build_voxel_from_tabular()` — 表格→体素转换
- `select_high_value_voxels()` — 高值体素筛选
- `extract_high_voxel_features()` — 高值特征提取
- `run_gnnwr_on_high_voxels()` — GNNWR精化预测

### 仅内部使用的函数：
- `_pad_to_multiple()` — 填充到倍数
- `_auto_voxel_size()` — 自适应体素尺寸

### 仅内部使用的类：
- `SingleVoxelDataset` — 单网格数据集包装

---

## 数据流程

```
表格数据 (pd.DataFrame)
    │
    ├── 矿区1数据 → build_voxel_from_tabular() → (C,D,H,W)体素网格
    │   └── VoxelPredictionPipeline.train_per_area()
    │
    └── 全地区数据 → build_voxel_from_tabular() → (C,D,H,W)体素网格
        └── VoxelPredictionPipeline.train_total()
            │
            ├── ASPNN训练 → 前景体 (D,H,W)
            ├── 3D体渲染 + 2D投影 + 深度切片
            ├── 高值体素筛选 (threshold=0.5)
            ├── GNNWR精化预测
            └── Shapley分析
```

---

## build_voxel_from_tabular() — 表格→体素

### 数据提取：

**输入：**
```python
df: pd.DataFrame — 钻孔样本数据
  — 含空间坐标 (x, y, z) 或 (x, y, z_absolute)
  — 含特征列 (one-hot编码 + 距离特征)
  — 含 target 列 (0/1)

feature_columns: list — 特征列名
voxel_size: tuple — (dx, dy, dz) 体素尺寸 (米, 默认50×50×10)
```

**坐标过滤 (MAD异常值去除)：**
```python
for col in ['x', 'y']:
    col_med = df[col].median()
    mad = abs(df[col] - col_med).median()
    outlier = abs(df[col] - col_med) > mad × 20
    # 移除超过20倍MAD的极端值
```

**体素网格构建：**
```python
# 空间范围（向外扩展一个体素尺寸）
x_range = (x_min - dx, x_max + dx)
y_range = (y_min - dy, y_max + dy)
z_range = (z_min - dz, z_max + dz)

# 调用 voxel_interp.build_voxel_grid()
centers, grid_shape, meta = build_voxel_grid(x_range, y_range, z_range, voxel_size)
# grid_shape = (nz, ny, nx) — 注意Z/Y/X顺序
```

**向量化特征映射 (O(n_samples)，不用KDTree)：**
```python
# 每个样本点映射到体素索引
ix = np.floor((x - origin[0]) / dx).astype(np.int32)
iy = np.floor((y - origin[1]) / dy).astype(np.int32)
iz = np.floor((z - origin[2]) / dz).astype(np.int32)

# 对每个特征通道:
for each feature column:
    acc = np.zeros((nz, ny, nx))  # 值累加器
    cnt = np.zeros((nz, ny, nx))  # 计数累加器
    np.add.at(acc, (iz, iy, ix), values)  # 累加落入同一体素的值
    np.add.at(cnt, (iz, iy, ix), 1.0)     # 累加落入同一体素的计数
    grid = acc / cnt  # 均值
    grid = gaussian_filter(grid, sigma=(sig_z, sig_y, sig_x))  # 各向异性高斯平滑
```

**目标网格：**
```python
# 体素邻域内存在矿化样本 → 标记为正
t_max = np.zeros((nz, ny, nx))
np.maximum.at(t_max, (iz, iy, ix), target_values)  # 取最大值
target_grid = maximum_filter(t_max, size=3)  # 3×3×3膨胀
target_grid = (target_grid > 0).astype(np.float32)  # 二值化
```

**空体素噪声注入：**
```python
# 对全零体素注入微小噪声 (1e-4)，防止结构张量产生 NaN (梯度全0→协方差0→Frobenius范数=0→除零)
empty_mask = geo_features.max(axis=0) < 1e-12
geo_features[:, empty_mask] += np.random.normal(0, 1e-4, ...)
```

**输出：**
```python
geo_features: np.ndarray, shape=(C, D, H, W), dtype=float32
  — C个特征通道的3D体素网格

target_grid: np.ndarray, shape=(D, H, W), dtype=float32
  — 二值化矿化标签 (0.0 / 1.0)

voxel_meta: dict
  {
    'x_coords': np.ndarray (nx+pad,),  # X方向体素中心坐标 (米)
    'y_coords': np.ndarray (ny+pad,),  # Y方向体素中心坐标 (米)
    'z_coords': np.ndarray (nz+pad,),  # Z方向体素中心坐标 (米)
    'origin': np.ndarray (3,),         # 网格原点 (x_min, y_min, z_min)
    'spacing': np.ndarray (3,),        # 体素间距 (dx, dy, dz)
    'shape': tuple (D, H, W),          # 填充后的网格形状
    'raw_shape': tuple (nz, ny, nx),   # 填充前的网格形状
    'pad': tuple (pd_d, pd_h, pd_w),   # 填充量
  }
```

---

## VoxelPredictionPipeline._train_on_grid() — 体素训练

### 方向约束（v0.5.0新增）：

```python
# 从 PROVENANCE_CONFIG 获取物源方向
base_dx, base_dy = PROVENANCE_CONFIG[area_num]['direction']

# 断层调制: 断层距离<200m → 切断抑制 (mod<1)
fault_mask = fault_channel < 200.0  # 体素中提取断层距离
fault_mod = 1.0 - 0.5 × mean(fault_mask)  # 断层区域减少50%
fault_mod = max(0.1, fault_mod)  # 最低0.1 (不完全切断)

# 氧化增强: 红色/黄色体素 → 增强方向约束
ox_ratio = mean(redox_oxidized_channel)
redox_boost = 1.0 + ox_ratio  # 氧化越多方向越强

# 最终方向 = 基础方向 × 断层调制 × 氧化增强
dx = base_dx × fault_mod × redox_boost
dy = base_dy × fault_mod × redox_boost
direction_prior = tensor([[dx, dy, 0.0]])  # 传入 ASPNN 的注意力融合模块
```

### 空间坐标归一化：
```python
# UTM坐标数量级很大(384000~4230000)，直接送入MLP会数值不稳定
# → 归一化到 [-1, 1]
cx = (x_min + x_max) / 2
norm_x = (x_max - x_min) / 2
trainer.spatial_coords = tensor([[0.0, 0.0, 0.0]])  # 中心为原点
trainer.spatial_norm = tensor([[cx, cy, cz, norm_x, norm_y, norm_z]])  # 归一化参数
```

### 损失函数：
```python
# Focal Loss (处理类别不平衡)
alpha = 0.25 + 0.5 × (1 - pos_ratio)  # 自适应alpha: 正样本越少越高
trainer.criterion = FocalLoss(alpha=alpha, gamma=2.0)
```

### 阈值优化：
```python
# 搜索 [0.10, 0.95] 区间内最大化F1的阈值
for t in np.arange(0.10, 0.96, 0.05):
    f1 = f1_score(y_true, (y_pred >= t).astype(int))
# 取F1最大时的阈值
```

---

## 高值体素GNNWR精化预测

### 数据提取流程：
```python
# 1. 选取 ASPNN 预测概率 > threshold 的高值体素
high_mask = prospect_volume > threshold  # 如 0.5
high_indices = np.column_stack(np.where(high_mask))  # (N, 3) — (z, y, x)索引

# 2. 从地质特征体中提取对应体素的特征向量
X_high = np.zeros((N, C), dtype=float32)  # (N高值体素, C特征通道)
for i, (z, y, x) in enumerate(high_indices):
    X_high[i] = geo_features[:, z, y, x]  # 该体素的所有特征通道值

# 3. 索引转实测坐标
spatial_high = np.zeros((N, 3), dtype=float32)
for i, (z, y, x) in enumerate(high_indices):
    spatial_high[i] = [x_coords[x], y_coords[y], z_coords[z]]

# 4. GNNWR精化预测
gnnwr_preds = tabular_model(X_high, spatial_high)  # (N,) 预测概率
```

### 2D投影（前景/厚度图）：
```python
# 每列(x,y)取GNNWR预测最大值作为前景
for each high voxel:
    ix = int((x - x_min) / (x_max - x_min) * (nx - 1))
    iy = int((y - y_min) / (y_max - y_min) * (ny - 1))
    prospect_2d[iy, ix] = max(prospect_2d[iy, ix], gnnwr_pred)
    thick_2d[iy, ix] += dz × gnnwr_pred  # 累加体素厚度×概率
```
