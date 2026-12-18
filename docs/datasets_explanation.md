# datasets.py — 数据集类详细解释

## ⚠ 调用状态

**被 run_example.py 和 voxel_prediction.py 调用** — 核心数据加载模块

### 被调用的类/函数：
- `TabularProspectDataset` — **核心**，run_example.py 训练使用
- `VoxelProspectDataset` — 体素模式数据集 [未在run_example中实际使用]
- `split_data()` — 随机拆分
- `split_data_stratified()` — **核心**，矿区分层拆分
- `load_split_config()` — YAML配置加载
- `apply_split_config()` — **核心**，多种拆分方法调度

### 未被实际调用的类/函数：
- `HybridProspectDataset` — 混合数据集类（定义但从不使用）
- `split_data_by_mining_area()` — 矿区独立拆分（有定义但主流使用 stratified）
- `create_example_tabular_data()` — 合成数据生成 [仅测试用]
- `create_example_voxel_data()` — 合成体素数据生成 [仅测试用]

---

## ★核心★ TabularProspectDataset — 表格数据集

### 数据提取：

**输入：** pd.DataFrame + 列名列表
```python
ds = TabularProspectDataset(
    data,                        # pd.DataFrame
    feature_columns,             # ['lith_砂岩', 'dist_to_fault', ...]
    target_column,               # 'target'
    spatial_columns=('x','y','z'), # 空间坐标列
    scale_fn='minmax_scale'      # 缩放方法
)
```

**内部数据提取：**
```python
self.X = data[feature_columns].astype(np.float32).values
# X: np.ndarray, shape=(n_samples, n_features), dtype=float32
# 值: 各特征列的原始值转换为float32
# 例如: [[0.0, 1.0, 500.0, 0.3, ...], [1.0, 0.0, 200.0, 0.7, ...], ...]

self.y = data[target_column].astype(np.float32).values.reshape(-1, 1)
# y: np.ndarray, shape=(n_samples, 1), dtype=float32
# 值: 0.0 (非矿化) 或 1.0 (矿化) 或 float (厚度回归模式下的log1p厚度)

self.spatial = data[spatial_columns].astype(np.float32).values
# spatial: np.ndarray, shape=(n_samples, 3), dtype=float32
# 值: [x, y, z] UTM坐标 (米) 或相对坐标
```

### 缩放 (Scaling)：

**MinMax缩放 (默认):**
```python
self.x_scale_info = {'min': X.min(axis=0), 'max': X.max(axis=0)}
self.X = (X - min) / (max - min + 1e-8)
# 结果: [0, 1] 范围内的float32
```

**Standard缩放 (可选):**
```python
self.x_scale_info = {'mean': X.mean(axis=0), 'std': X.std(axis=0)}
self.X = (X - mean) / (std + 1e-8)
# 结果: 均值0, 标准差1
```

**空间坐标也进行同样的缩放！** 这意味着模型接收的坐标是归一化的。

### __getitem__ 返回格式：
```python
return (
    torch.tensor(self.X[index], dtype=torch.float32),      # (n_features,)
    torch.tensor(self.spatial[index], dtype=torch.float32), # (3,)
    torch.tensor(self.y[index], dtype=torch.float32),       # (1,)
    torch.tensor(self.ids[index], dtype=torch.long)         # scalar
)
```

### apply_scale_to_new() — 对新数据应用训练集缩放参数：
```python
# 例如: 训练集归一化后, 验证集用同样的min/max做归一化
val_ds.X, val_ds.spatial = train_ds.apply_scale_to_new(val_df)
```
**注意：** 如果不重新应用缩放（scale_fn=None），则X和spatial保持原始值。

---

## VoxelProspectDataset — 体素数据集 [未使用]

### 数据格式：
每个 `.npz` 文件包含：
```python
geo_features: np.ndarray, shape=(C, D, H, W), dtype=float32
  — 多通道地质特征体素网格
  — C: 特征通道数
  — D: 深度 (Z方向)
  — H: 高度 (Y方向)
  — W: 宽度 (X方向)

target: np.ndarray, shape=(D, H, W), dtype=float32
  — 矿化标签 (0/1)

mask: np.ndarray, shape=(D, H, W), dtype=bool (可选)
  — 有效区域掩码
```

**注意：** 这个类在run_example中从未使用。体素模式使用的是 `voxel_prediction.py` 中的 `SingleVoxelDataset`。

---

## HybridProspectDataset — 混合数据集 [未使用]

### 设计意图（但从未使用）：
将3D地质上下文补丁与表格特征结合。对于每个样本点，从完整的地质网格中提取局部3D补丁。

### 坐标转换：
```python
def _world_to_grid(self, world_coords):
    indices = ((world_coords - self.origin) / self.spacing).astype(np.int32)
    # world (x, y, z) → grid (iz, iy, ix) ← 注意Z/Y/X顺序匹配 (D, H, W)
    return np.stack([indices[:, 2], indices[:, 1], indices[:, 0]], axis=-1)
```

---

## 数据拆分函数

### split_data() — 纯随机拆分：
```python
# 1. 打乱全量数据
# 2. 切出后20%为test
# 3. 剩余中切出10%为val (即总体的8%)
# 训练:验证:测试 = 72:8:20
```

### split_data_stratified() — 矿区分层拆分 [推荐]：
```python
# 每个矿区内独立随机拆分
for area in [1, 2, 3]:
    area_df = data[data['mining_area'] == area]
    在area内部随机拆分 test/val/train
# 最后合并各矿区的 train/val/test
```
**优势：** 保证每个矿区的数据都出现在训练/验证/测试集中。

### split_data_by_mining_area() — 按矿区独立拆分 [未使用]：
```python
# 每个矿区独立拆分, 返回 dict {area: (train, val, test)}
# 但主流程使用 split_data_stratified 而非此函数
```

---

## YAML配置拆分 — apply_split_config()

### 支持的拆分方法：

1. **from_yaml** (手动指定钻孔):
```yaml
split:
  method: from_yaml
manual:
  val_holes: [ZK001, ZK002]
  test_holes: [ZK005, ZK006]
```

2. **stratified** (矿区分层):
```yaml
split:
  method: stratified
  test_ratio: 0.2
  valid_ratio: 0.1
```

3. **by_mining_area** (按矿区划分):
```yaml
split:
  method: by_mining_area
by_mining_area:
  test_areas: [3]
  valid_areas: [2]
```

4. **by_hole** (按钻孔划分):
```yaml
split:
  method: by_hole
by_hole:
  test_holes: [ZK010, ZK011]
  valid_holes: [ZK005]
```

5. **random** (纯随机)

---

## 合成数据生成 [仅测试用]

### create_example_tabular_data():
```python
# 500个样本点, 6个特征
# 空间范围: X∈[380000,385000], Y∈[4230000,4235000], Z∈[500,1500]
# 目标: 基于地质规则的 logistic 函数生成
# v0.5.0: 移除了 fault_dist 特征
```

### create_example_voxel_data():
```python
# 32×32×16 体素网格, 4个特征通道
# channel 0: 构造指示器 (替代 fault_dist)
# channel 1: 地球化学异常
# channel 2: 地球物理信号
# channel 3: 岩性指示
```
