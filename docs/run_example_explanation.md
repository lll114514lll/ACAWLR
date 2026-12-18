# run_example.py — 主入口详细解释

## ⚠ 调用状态

**这是整个项目的主入口** — `python run_example.py` 启动完整流程。

### 所有函数调用关系：
- `load_data()` — Step 0, 数据加载
- `run_optimizer_comparison()` — Step 2, 优化器对比
- `run_final_training_and_viz()` — Step 3, 训练+逐矿区可视化
- `demo_voxel_mode()` — Step 1, 体素模式
- `generate_deferred_viz()` — Step 4, 矿体分析+厚度图
- `compute_spatial_params()` — 空间参数计算（被多次调用）
- `_compute_area_weights()` — 矿区权重计算（仅在run_final_training_and_viz内部调用）
- `_generate_area_viz()` — 单区域可视化生成（仅内部调用）

---

## Step 0: load_data() — 数据加载

### 数据加载优先级（级联回退）：
```
情况A: acawlr_training_data_with_raster.csv 存在 → 直接加载 (最快)
情况B: acawlr_training_data.csv 存在 → 加载+补充特征+缓存
情况C: drillhole_logs.csv 存在 → 运行完整管道 build_acawlr_dataset()
情况D: drillhole.xlsx 存在 → 直接读Sheet1 + 逐特征计算
```

### 数据完整性检查（情况B/D后执行）：

```python
# 1. 特征列 NaN 检查
nan_cols = [c for c in feature_columns if df[c].isna().any()]
# 如果有NaN → raise ValueError，列出每个含NaN的列及数量

# 2. 空间列 NaN 检查
spatial_nan = [c for c in spatial_columns if df[c].isna().any()]
# 如果有NaN → raise ValueError
```

### 自动特征识别：
```python
exclude_cols = {'hole_id', 'x', 'y', 'z', 'z_absolute', 'elevation',
                'mining_area', 'lithology', 'color', 'grain_size',
                'rock_type', 'mineralized', 'target', 'seg_from', 'seg_to'}
feature_dtypes = {'float64', 'float32', 'int64', 'int32', 'uint8', 'bool'}

feature_columns = [c for c in df.columns
    if c not in exclude_cols and df[c].dtype.name in feature_dtypes]
```

**Z坐标列选择：** 优先使用 `z_absolute`（绝对高程），否则回退 `z`（相对深度）

**空间列：** `['x', 'y', z_col]` — 3个空间维度

---

## compute_spatial_params() — 空间参数计算

### 坐标异常修正（5倍IQR规则）：
```python
for col in ['x', 'y']:
    col_med = df[col].median()
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    
    # 异常值检测: 5倍IQR外
    outlier = (df[col] < q1 - 5*iqr) | (df[col] > q3 + 5*iqr)
    
    # 自动修正: 比例判断
    ratio = val / col_med
    if 0.05 < ratio < 0.2:  # 少一位数字 → ×10
        df.at[idx, col] = int(val * 10)
    elif 5 < ratio < 20:     # 多一位数字 → /10
        df.at[idx, col] = int(val / 10)
```

### 网格参数计算：
```python
x_span = x_max - x_min  # X方向跨度 (米)
y_span = y_max - y_min  # Y方向跨度 (米)

# 网格密度: 50~100格
grid_nx = max(50, min(100, int(np.ceil(x_span / target_cell_meters))))
grid_ny = max(50, min(100, int(np.ceil(y_span / target_cell_meters))))

# 网格坐标
grid_x = np.linspace(x_min, x_max, grid_nx)  # 中心坐标
grid_y = np.linspace(y_min, y_max, grid_ny)
grid_xx, grid_yy = np.meshgrid(grid_x, grid_y)  # (ny, nx)
```

### 图例参数计算：
```python
# 标记大小 = 12000 / 网格密度 (限制在25~150)
marker_size = max(25, min(150, 12000 / max(grid_nx, grid_ny)))

# 图尺寸 = 网格密度 / 7 (限制在10×8 ~ 28×22英寸)
fig_width = max(10, min(28, grid_nx / 7))
fig_height = max(8, min(22, grid_ny / 7))
```

### Z坐标：使用平均深度
```python
grid_z_flat = np.full(grid_nx * grid_ny, (z_min + z_max) / 2)
```

### 钻孔位置汇总：
```python
hp = df.groupby('hole_id').agg(
    x=('x', 'first'),       # 钻孔X (不变)
    y=('y', 'first'),       # 钻孔Y (不变)
    z_mean=('z', 'mean'),   # 平均深度
    target_max=('target', 'max'),  # 是否含矿化 (0/1)
    n_samples=('target', 'count')  # 采样点数
).reset_index()
```

### 返回值字典包含：
```python
{
    'x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max',
    'x_span', 'y_span', 'z_span',
    'grid_nx', 'grid_ny', 'cell_x', 'cell_y',
    'marker_size', 'fig_width', 'fig_height',
    'grid_x', 'grid_y', 'grid_xx', 'grid_yy',
    'grid_z_flat', 'hole_positions', 'df_clean',
}
```

---

## Step 1: demo_voxel_mode() — 体素模式

### 流程：
1. 仅处理矿区1（矿区2/3无验证数据被跳过）
2. 调用 `run_voxel_prediction()` 一站式搞定：分矿区→总地区→可视化

### 体素参数：
- `base_channels=6, n_coefficients=4` (v0.5.0降低复杂度)
- `n_epochs=50, early_stop=25`
- 输出目录: `./checkpoints/acawlr_voxel`, `./figures_voxel`

---

## Step 2: run_optimizer_comparison() — 优化器对比

### 优化器+调度器组合列表：
```python
OPTIMIZER_SCHEDULER_COMBOS = [
    ('Adam',    'Reduce',            None),
    ('Adam',    'Cosine',            {...}),
    ('Adam',    'CosineWarmRestarts', {...}),
    ('Adam',    'Step',              {...}),
    ('AdamW',   'Reduce',            None),
    ('AdamW',   'Cosine',            {...}),
    ('AdamW',   'CosineWarmRestarts', {...}),
    ('SGD',     'Reduce',            None),
    ('SGD',     'MultiStep',         {...}),
    ('SGD',     'Cosine',            {...}),
    ('RMSprop', 'Reduce',            None),
    ('RMSprop', 'Step',              {...}),
    ('Adagrad', 'None',              None),
    ('Adadelta','None',              None),
]  # 共14种组合
```

### 缓存机制：
- 数据hash = md5(len(df) + len(features) + mode)
- 缓存文件: `./data/.optimizer_cache.json`
- 如果hash匹配则直接加载结果，跳过对比计算

### 厚度回归模式检测：
```python
has_seg = 'seg_from' in df.columns and 'seg_to' in df.columns
if has_seg:
    # 先验证二分类基线 AUC ≥ 0.85
    # 然后切换到 log1p(thickness) 回归
    df['thickness_raw'] = abs(seg_to - seg_from) × target  # 非矿=0
    df['thickness_target'] = log1p(thickness_raw)
    mode = 'regression'
```

---

## Step 3: run_final_training_and_viz() — 训练+可视化

### 矿区权重计算 (_compute_area_weights)：
```python
# 规则: 1区矿化最高→权重最大, 2区次之, 3区无矿化仅2口井→权重=0
for area in df['mining_area'].unique():
    n_holes = area_df['hole_id'].nunique()
    min_rate = area_df['target'].mean()
    if min_rate == 0:
        weights[area] = 0.0  # 无矿化矿区权重清零
    else:
        weights[area] = n_holes × min_rate  # 钻井数×矿化率

# 归一化到 [0, 1]
weights = {k: v/max_weight for k, v in weights.items()}
```

### 样本权重应用：
```python
if area_weights_map is not None:
    sample_weights = train_df['mining_area'].map(area_weights_map)
    trainer.set_sample_weights(sample_weights)
```

### 前景图网格预测：
```python
# 构建网格点（每个格点赋予平均特征值）
pred_grid_df = pd.DataFrame({
    'x': grid_xx.flatten(),
    'y': grid_yy.flatten(),
    'z': grid_z_flat  # 平均深度
})
# 每个特征列填充为该矿区的均值
for col in feature_columns:
    pred_grid_df[col] = area_df_clean[col].mean()

# 用训练好的模型预测整个网格
grid_preds = trainer.predict(DataLoader(pred_ds))
prospect_map = grid_preds.reshape(grid_ny, grid_nx)  # 2D前景图
```

---

## Step 4: generate_deferred_viz() — 矿体GNNWR分析

### 厚度图生成：
```python
# 为每种岩性生成厚度图
for lith, ox in [
    ('mudstone', 'reduced', '还原泥岩'),
    ('sandstone', None, '砂岩'),
    ('siltstone', None, '粉砂岩'),
    ('ore', None, '矿体'),
]:
    draw_lithology_thickness(df, sp, lith, ox, ...)
```

### 矿体高值体素GNNWR分析：
```python
# 流程
1. 从 ASPNN 前景体选取预测概率 > 0.5 的高值体素
2. 提取体素的特征向量和空间坐标
3. 用 GNNWR (ACAWLR_Tabular) 对高值体素精化预测
4. 计算 Shapley 值 → 瀑布图/摘要图/空间分布
5. 生成矿体前景图 + 厚度图
```

---

## 模式切换

### 二分类模式 (binary):
- 输出: sigmoid概率 [0, 1]
- Loss: BCEWithLogitsLoss
- 评估: AUC, F1, Precision, Recall

### 厚度回归模式 (regression/thickness):
- 输出: log1p(厚度) → expm1还原为米
- Loss: MSELoss
- 评估: RMSE(m), R², MAE(m)
- 触发条件: df含 seg_from + seg_to 列
