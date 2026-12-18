# fault_plane.py — 断层模块详细解释

## ⚠ 调用状态

**v0.5.0 已移除调用** — 在 `__init__.py` 中明确标注"已废弃"，不再被管道引用。

```python
# __init__.py 中的注释:
# ── 断层模块已移除 (v0.5.0): 断层数据改为 Excel 导入 ──
# from .fault_plane import (...)  # 已废弃
```

### 未被调用的类/函数（全部）：
- `FaultNetwork` — 断层网络类
- `_build_plane_from_trace_dip()` — 迹线+倾角→3D平面
- `_point_to_segment_2d()` — 点到线段距离
- `load_fault_network_from_excel()` — 从Excel加载断层网络
- `compute_fault_network_distances()` — 计算断层网络距离
- `load_mining_area_coords()` — 加载矿区大地坐标

### 为什么被废弃？

在 v0.5.0 中，断层处理被大幅简化：
- **之前：** 用 FaultNetwork 构建完整的断层迹线网络，通过倾角构建3D断层面，计算3D空间距离
- **现在：** 直接从 Excel Sheet2 读取断层关键点（Position_x, Position_y, dip），用 KDTree 计算2D欧氏距离（`data_pipeline.compute_fault_distance()`）

### 原因：
1. 简化为 2D 平面距离对当前数据精度更合适
2. 3D 断层面需要更精确的倾角和空间约束
3. Excel 导入方式更直观、数据格式更简单

---

## FaultNetwork — 断层网络类 [未使用]

### 数据结构：
```python
fault_traces: dict {name: (N, 2) ndarray}  # 断层迹线点
fault_dips:   dict {name: dip_degrees}     # 倾角 (可选)
_planes_3d:   dict {name: (normal, d)}     # 3D平面方程 (仅当有倾角)
```

### 2D距离计算：
```python
def distance_2d(points):
    # 对每个查询点:
    # 1. KDTree找到最近的k=8个线段
    # 2. 计算到每个线段的最短距离
    # 3. 取最小距离
    for each query point:
        for each nearby segment (a, b):
            d = point_to_segment_distance(point, a, b)
        distances[i] = min(d)
```

### 3D距离计算（仅当有倾角时）：
```python
def distance_3d(points_3d):
    # 对每个有倾角的断层平面:
    #   signed = normal·point + d  (有符号距离)
    #   3D距离 = |signed|
    # 取 min(2D距离, 3D距离) 作为综合最短距离
```

### 平面构建 (迹线+倾角):
```python
def _build_plane_from_trace_dip(trace_pts, dip_deg):
    # 1. PCA求迹线主方向 = 走向 (strike)
    cov = centered.T @ centered / N
    eigvals, eigvecs = eigh(cov)
    strike_dir = eigvecs[:, -1]  # XY平面最大特征向量
    
    # 2. 倾向方向 = 走向逆时针90°
    dip_dir = [-strike_dir[1], strike_dir[0]]
    
    # 3. 法向量 = 倾向方向向下倾斜dip度
    nx = dip_dir[0] × cos(dip)
    ny = dip_dir[1] × cos(dip)
    nz = -sin(dip)  # 向下为负
    normal = normalize([nx, ny, nz])
    
    # 4. 平面过迹线平均点 (z=0)
    d = -normal·p0
```

---

## 辅助函数 [未使用]

### _point_to_segment_2d():
```python
# 点到线段ab的最短2D距离
t = dot(ap, ab) / max(dot(ab, ab), 1e-12)
t = clip(t, 0, 1)  # 投影点在线段上
closest = a + t × ab
return ||p - closest||
```

### load_mining_area_coords() [未使用]:
```python
# 从Excel加载矿区大地坐标范围
# 格式: mining_area, x_min, x_max, y_min, y_max
```

---

## 关键常量

```python
FAULT_PLANE_THRESHOLD = 1.0  # 断层面距离阈值 (米)
# 采样点到断层面距离 < 1m → 视为"在断层面上"
```
