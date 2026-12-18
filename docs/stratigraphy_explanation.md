# stratigraphy.py — 地层模型详细解释

## ⚠ 调用状态

**部分调用** — MiningAreaManager 从 __init__.py 导出，但主流程未实际使用

### 被导出的类（但主管道未使用）：
- `StratigraphicColumn` — 单井地层柱
- `StratigraphicModel` — 矿区地层模型
- `MiningAreaManager` — 多矿区管理器

**实际情况：** 这些类在 `__init__.py` 中被导出，但在 `run_example.py` 中**没有直接使用**。标高处理在 `data_pipeline.py` 和 `build_drillhole_data.py` 中内联实现。

---

## StratigraphicColumn — 单井地层柱

### 核心：标高→绝对高程转换

```python
z_top    = elevation - depth_from     # 段顶绝对高程
z_bottom = elevation - depth_to       # 段底绝对高程
z_center = elevation - (depth_from + depth_to) / 2  # 段中心绝对高程
thickness = depth_to - depth_from     # 段厚度
```

### 注意：铀矿深度的统一处理
根据用户记忆 `uranium-center-depth`：所有铀矿深度统一使用岩性段中心，即 `z_center`。

### add_segment() 参数：
```python
col.add_segment(
    depth_from=0.0,     # 孔口向下深度 (米)
    depth_to=25.0,      # 孔口向下深度 (米)
    lithology='砂岩',   # 岩性名称
    mineralized=0,      # 是否矿化 (0/1)
    color='灰色',       # 颜色
    grain_size='中砂岩', # 粒度
)
```

### sample_at_depth() — 深度采样：
```python
# 给定深度 (从孔口向下), 查询该深度属于哪个岩性段
for seg in segments:
    if seg['depth_from'] <= depth < seg['depth_to']:
        return {
            'hole_id': ..., 'x': ..., 'y': ...,
            'z': depth,                              # 深度 (向下)
            'z_absolute': elevation - depth,          # 绝对高程
            'lithology': seg['lithology'],
            'mineralized': seg['mineralized'],
        }
return None  # 深度不在任何段内
```

### sample_grid() — 等间隔采样：
```python
samples = []
d = interval / 2  # 从半个间隔开始
while d < total_depth:
    s = sample_at_depth(d)
    if s is not None:
        samples.append(s)
    d += interval
return pd.DataFrame(samples)
```

---

## StratigraphicModel — 矿区地层模型

### 数据组织：
```python
model = StratigraphicModel(mining_area=1)
model.columns = {
    'ZK001': StratigraphicColumn(...),
    'ZK002': StratigraphicColumn(...),
    ...
}
```

### get_all_spatial_bounds() — 获取矿区范围：
```python
{
    'x_min': min(all_hole_x), 'x_max': max(all_hole_x),
    'y_min': min(all_hole_y), 'y_max': max(all_hole_y),
    'z_min': min(all_hole_z_bottom), 'z_max': max(all_hole_z_top),
}
```

### get_all_segments_df() — 导出所有岩性段：
```python
# 返回 DataFrame，每行一个岩性段:
# hole_id, x, y, elevation, depth_from, depth_to,
# z_top, z_bottom, z_center, thickness,
# lithology, mineralized, color, grain_size
```

---

## MiningAreaManager — 多矿区管理器

### 关键设计原则：
**三个矿区各自独立，不构建跨矿区的连续矿床模型。**

```python
manager = MiningAreaManager(area_names=[1, 2, 3])
# → manager.models = {1: StratigraphicModel, 2: ..., 3: ...}
```

### build_from_dataframe() — 从DataFrame构建：
```python
# 按 (mining_area, hole_id) 分组
for (area_name, hole_id), group in df.groupby(['mining_area', 'hole_id']):
    model = manager.get_or_create_model(area_name)
    col = model.add_drillhole(hole_id, x, y, elevation)
    for each row in group:
        col.add_segment(depth_from, depth_to, lithology, mineralized, ...)
```

---

## 为什么这些类未在管道中使用？

1. **标高处理已内联：** `data_pipeline.py` 的 `build_samples_from_drillholes()` 内部直接计算 `z_absolute = elevation - z`，不需要通过 StratigraphicColumn
2. **矿区管理简化：** run_example.py 直接通过 `df['mining_area']` 列分组，不需要 MiningAreaManager
3. **这些类是为更复杂的地层建模预留的**，当前项目以采样点为单位，不需要完整的地层柱状抽象
