# 历史说明：`data_pipeline.py`（已不在当前仓库）

> **状态：过时的历史参考，不是当前 ACAWLR 的调用说明。**
>
> `data_pipeline.py` 目前不存在于仓库中，`run_example.py` 也不再调用它。当前
> 数据入口是 `ACAWLR/run_example.py:load_interval_data()`：它直接读取 Excel，并通过
> `ACAWLR/data_utils.py`、`grade_data.py` 和 `voxel_prediction.py` 组装岩性段、品位
> 和体素产品。当前流程不采用本文件描述的 CSV 动态重采样方案。
>
> 如需理解实际流程，请优先查阅：
>
> - `ACAWLR/run_example.py:load_interval_data()`；
> - `ACAWLR/data_utils.py:read_drillhole_data()`；
> - `ACAWLR/grade_data.py` 和 `ACAWLR/orebody_grade.py`；
> - 项目根目录 `CLAUDE.md`。
>
> 下文保留仅为追溯历史术语，不能据此判断当前代码行为。

---

## 一、数据提取详解

### 1.1 build_samples_from_drillholes() — 钻孔→采样点

**数据来源：** 钻孔编录 CSV 文件

**输入 CSV 格式：**
```
hole_id, x, y, depth_from, depth_to, lithology, color, grain_size, mineralized
ZK001, 384500, 4231500, 0.0, 25.0, 砂岩, 灰色, 中砂岩, 0
ZK001, 384500, 4231500, 25.0, 30.0, 泥岩, 灰色, 泥岩, 1
```

**数据提取逻辑：**
1. 读取CSV → pd.DataFrame
2. 检查必需列: `hole_id, x, y, depth_from, depth_to, lithology, mineralized`
3. **动态采样：** 如果 `depth_interval=None`
   - 矿化段(mineralized==1): 以 `mineralized_interval`(默认0.05m) 为步长细采样
   - 非矿化段(mineralized==0): 以 `barren_interval`(默认1.0m) 为步长粗采样
4. **固定采样：** 如果 `depth_interval=数值`，统一使用该间隔
5. **标高处理：** 如果CSV中有 `elevation` 列
   - 每孔口标高固定不变
   - `z_absolute = elevation - depth` （绝对高程 = 孔口标高 - 井下深度）

**输出数据：**
```
samples_df 包含列:
  hole_id:      str   — 钻孔编号 (如 'ZK001')
  x:            float — 钻孔X坐标 (UTM投影坐标, 单位: 米)
  y:            float — 钻孔Y坐标 (UTM投影坐标, 单位: 米)
  z:            float — 采样深度 (从孔口向下, 单位: 米)
  lithology:    str   — 岩性名称 (如 '砂岩', '泥岩')
  color:        str   — 颜色 (如 '灰色', '红色')
  grain_size:   str   — 粒度 (如 '中砂岩', '粉砂岩')
  rock_type:    str   — 岩石类型 (如 '碎屑岩', '沉积岩')
  mineralized:  int   — 是否矿化 (0=非矿化, 1=矿化)
  seg_from:     float — 所在岩性段的起始深度 (米)
  seg_to:       float — 所在岩性段的终止深度 (米)
  elevation:    float — 孔口标高 (米, 仅当CSV中有elevation列时)
  z_absolute:   float — 绝对高程 = elevation - z (米, 仅当有elevation时)
```

**数据类型细节：**
- `mineralized` 在CSV中是整数(0/1)，构建后保持不变
- `z` 是 0~600m 范围的深度值 (float)
- `x, y` 是 UTM 投影坐标，通常 6~7 位数（米为单位）
- **数据量预估：** 若600m深的钻孔，矿化段50m + 非矿化段550m
  - 矿化样本: 50/0.05 = 1000个
  - 非矿化样本: 550/1.0 = 550个
  - 单孔约1550个样本

---

### 1.2 load_iron_staining_from_excel() — 铁染信息Excel导入

**数据来源：** drillhole.xlsx 的 Sheet4

**Sheet4 格式：**
```
point | x       | y       | fe
------|---------|---------|---
1     | 384500.0| 4231500.0| 1
2     | 384600.0| 4231600.0| 0
```

**返回数据：**
```python
iron_anomaly: np.ndarray, shape=(N_anomaly, 2), dtype=float64
  — fe=1 的铁染异常点坐标 [[x1,y1], [x2,y2], ...]

iron_all: np.ndarray, shape=(M, 3), dtype=float64
  — 全部铁染点 [[x, y, fe], ...]
```

**注意：** `fe` 是 0/1 二分类标记，不是连续实测值

---

### 1.3 compute_iron_distance() — 铁染距离计算

**输入：** samples_df (含x,y列) + iron_anomaly_points (N,2)

**计算方式：**
1. 用 `scipy.spatial.cKDTree` 构建铁染异常点的KDTree
2. 对每个采样点查询最近铁染异常点的欧氏距离
3. **log1p压缩：** `dist_to_iron = np.log1p(raw_distance)`
   - 原因：铁染为0/1二分类，log1p降低远距离影响
   - 近距离(~0m)→log1p(0)=0, 敏感
   - 远距离(~1000m)→log1p(1000)≈6.9, 趋于平坦

**输出列：**
```
dist_to_iron: float32 — 到最近铁染异常点的log1p压缩距离
  值域: [0, ~8] (原始距离0~3000m → log1p后0~8)
  均值示例: raw=500m → log1p后≈6.2
```

---

### 1.4 load_radon_from_excel() — 氡气孔信息Excel导入

**数据来源：** drillhole.xlsx 的 Sheet5

**Sheet5 格式：**
```
O_Name | x       | y       | value
-------|---------|---------|------
RD-001 | 384500.0| 4231500.0| 120
RD-002 | 384600.0| 4231600.0| 85
```

**返回数据：**
```python
radon_points: np.ndarray, shape=(N, 2), dtype=float64 — 氡气孔坐标
radon_values: np.ndarray, shape=(N,), dtype=float64   — 氡气实测值
```

**注意：** `value` 是连续实测值 (Bq/m³)，非二分类

---

### 1.5 compute_radon_distance() — 氡气距离+浓度IDW插值

**输入：** samples_df + radon_points + radon_values

**计算方式：**
1. 对每个采样点，用KDTree查找最近 k=3 个氡气孔
2. **距离：** `dist_to_radon = 到最近氡气孔的距离` (米, 欧氏距离)
3. **浓度IDW插值：**
   ```
   weight_i = 1.0 / (distance_i + ε)
   radon_value = Σ(weight_i × radon_value_i) / Σ(weight_i)
   ```

**输出列：**
```
dist_to_radon: float32 — 到最近氡气孔的距离 (米), 值域: [0, ~5000]
radon_value:   float32 — IDW插值的氡气浓度 (Bq/m³), 值域: [0, ~300]
```

---

### 1.6 load_fault_from_excel() — 断层数据Excel导入

**数据来源：** drillhole.xlsx 的 Sheet2

**Sheet2 格式：**
```
Fault_Name | Position_x | Position_y | dip
-----------|------------|-------------|----
F1         | 384500.0   | 4231500.0   | 65
F2         | 385200.0   | 4231800.0   | 70
```

**返回数据：**
```python
fault_df: pd.DataFrame
  Fault_Name: str    — 断层名称
  Position_x: float  — X坐标 (UTM 米)
  Position_y: float  — Y坐标 (UTM 米)
  dip:        float  — 倾角 (度, 0=水平, 90=垂直)
```

---

### 1.7 compute_fault_distance() — 断层距离计算

**输入：** samples_df + fault_df

**计算方式：**
1. 用KDTree构建断层关键点（Position_x, Position_y）
2. 每个采样点查询最近断层点 → 欧氏距离
3. 同时记录最近断层的倾角

**输出列：**
```
dist_to_fault:       float32 — 到最近断层点的2D平面距离 (米)
nearest_fault_dip:   float32 — 最近断层的倾角 (度)
```

**注意：** 这是2D平面距离，不是3D空间距离。仅用关键点，不构建完整断层面。

---

### 1.8 encode_redox_color() — 氧化/还原色编码

**输入：** samples_df 的 `color` 列

**编码规则：**
```python
OXIDIZED_COLORS = {'红色', '褐色', '紫红色', '黄色', '黄褐色', '灰褐色', '褐红色'}
REDUCED_COLORS  = {'灰色', '灰白色', '绿色', '黑色', '深灰色', '浅灰色'}
```

**输出列：**
```
redox_oxidized: float32 — 1.0=氧化色, 0.0=非氧化色
redox_reduced:  float32 — 1.0=还原色, 0.0=非还原色
```

**注意：** 两种颜色可能同时为0 (如颜色为'未知')，但不会同时为1（除非颜色同时属于两个集合，实际不会发生）。

---

### 1.9 feature_engineering() — 特征工程

**输入：** 原始 samples_df

**处理流程：**

1. **岩性组 One-Hot：** 原始 `rock_type` 经统一过滤与压缩，仅生成砂岩类、泥岩类、粉砂岩类及保留的碳质特殊组；非目标和未识别岩性在编码前删除。
   - 类型: uint8 (0/1)
   
2. **岩石类型 One-Hot：** `rock_type` → `rock_碎屑岩, rock_沉积岩, ...`

3. **颜色 One-Hot：** `color` → `lith_color_灰色, lith_color_红色, ...`

4. **粒度 One-Hot：** `grain_size` → `lith_grain_细砂岩, lith_grain_中砂岩, ...`

5. **目标变量：** `target = mineralized` → float32 (0.0 或 1.0)

6. **缺失值处理：** 数值列用 `median()` 填充

7. **深度衍生特征：**
   ```
   depth_norm = z / z_max             # [0, 1] 归一化深度
   in_favorable_depth = (200 < z < 800)  # bool→float, 有利深度区间
   ```

**输出：**
```python
df: pd.DataFrame — 编码后的完整数据
feature_cols: list — 特征列名列表 (排除了 ID列/坐标列/原始文本列)
```

**特征列排除规则（不作为特征）：**
```
hole_id, x, y, z, z_absolute, elevation,
lithology, color, grain_size, rock_type,
mineralized, target, seg_from, seg_to, mining_area
```

---

## 二、PROVENANCE_CONFIG — 物源方向配置

**位置：** data_pipeline.py 底部

**调用状态：** 被 `voxel_prediction.py` 的 `_train_on_grid()` 使用（方向约束）

```python
PROVENANCE_CONFIG = {
    1: {'direction': (0.0, -1.0),    'label': '矿区1物源 (北→南, 独立物源)'},
    2: {'direction': (0.5, -0.866),  'label': '矿区2物源 (北东→南西)'},
    3: {'direction': (0.5, -0.866),  'label': '矿区3物源 (与矿区2同源, 北东→南西)'},
}
```

**方向向量含义：** (dx, dy) 指向砂体搬运方向
- `(0, -1)`: 正北→正南
- `(0.5, -0.866)`: 北偏东30°→南偏西30° (即北东→南西)

**在体素模型中的使用：** 作为 `direction_prior` 参数传入 ASPNN 的 `GeologicalAttentionFusion`，偏置各向异性卷积的注意力方向。

---

## 三、数据流总结

```
Excel (drillhole.xlsx)
  ├── Sheet1 → 钻孔编录 (hole_id, x, y, depth_from, depth_to, rock_type, mineralized)
  ├── Sheet2 → 断层关键点 (Fault_Name, Position_x, Position_y, dip)
  ├── Sheet4 → 铁染信息 (point, x, y, fe)
  └── Sheet5 → 氡气孔 (O_Name, x, y, value)
       │
       ▼
  run_example.py load_data()
       │
       ├── pd.read_csv/excel → 原始DataFrame
       ├── compute_distance_features() → dist_to_contact 等
       ├── load_iron_staining_from_excel() + compute_iron_distance() → dist_to_iron
       ├── load_radon_from_excel() + compute_radon_distance() → dist_to_radon, radon_value
       ├── load_fault_from_excel() + compute_fault_distance() → dist_to_fault, nearest_fault_dip
       └── encode_redox_color() → redox_oxidized, redox_reduced
              │
              ▼
       最终特征 DataFrame (含 one-hot编码 + 距离特征)
              │
              ▼
       TabularProspectDataset → ACAWLR_Tabular 训练
```
