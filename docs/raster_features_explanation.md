# raster_features.py — 栅格提取模块 [v0.5.0 已废弃]

## ⚠ 调用状态

**v0.5.0 已完全废弃** — 不再被任何代码导入或调用。

```python
# __init__.py 中的注释:
# ── 栅格要素提取已移除 (v0.5.0): 水系/铁染/氡气/铀接受量改为 Excel 数据导入 ──
# 数据格式参见 docs/uranium_data_format.md
# from .raster_features import (...)  # 已废弃
```

### 所有函数（全部未调用）：
- `_color_mask()` — RGB颜色分割
- `_extract_linear_features()` — 骨架化+迹线追踪
- `_trace_to_world()` — 像素→世界坐标转换
- `_mask_to_zonal_grid()` — 掩膜→规则网格
- `extract_water_system()` — 水系提取
- `compute_water_distance()` — 水系距离
- `extract_iron_staining()` — 铁染提取
- `compute_iron_staining_grid()` — 铁染网格
- `extract_radon_contours()` — 氡气等值线提取
- `compute_radon_distance()` — 氡气距离
- `extract_uranium_acceptance()` — 铀接受量提取
- `compute_uranium_acceptance_grid()` — 铀接受量网格
- `extract_all_raster_features()` — 统一提取接口

---

## 废弃原因

### 原始设计：
从 TIFF 栅格图像中通过 **RGB 颜色分割** 提取地质要素：
- 水系：绿色线条
- 铁染：绿(低)/黄(中)/红(高)分区
- 氡气：黄色等值线 + 红色数值标注
- 铀接受量：绿/黄/橘红/红四等概率分区

### 废弃原因：
1. **颜色分割不稳定：** RGB阈值对图像质量敏感，不同扫描/打印质量导致分割失败
2. **坐标转换精度：** 像素→世界坐标依赖栅格的 geotransform，人工标注的坐标更准确
3. **数据格式统一：** v0.5.0 将所有外部数据统一为 Excel 格式，更易维护和验证
4. **OCR不可靠：** 氡气红色数值标注的OCR识别不稳定

### 替代方案（v0.5.0）：
| 原栅格要素 | 新数据源 |
|-----------|---------|
| 水系 (绿色线条) | Excel (待数据就绪) |
| 铁染 (绿/黄/红) | drilhole.xlsx Sheet4 (+fe列) |
| 氡气 (等值线+数值) | drilhole.xlsx Sheet5 (value列) |
| 铀接受量 (四色分区) | Excel (待数据就绪) |
| 断层 | drilhole.xlsx Sheet2 (关键点+dip) |

---

## 颜色阈值配置（留存参考）

### 水系绿色：
```python
_WATER_GREEN = {
    'R_max': 120, 'G_min': 100, 'B_max': 120,
    'G_dominance': 1.3  # G/(R+B) > 1.3 → 绿色占优
}
```

### 铁染三区：
```python
_IRON_LOW  = {'R_max': 120, 'G_min': 100, 'B_max': 120}   # 绿=低
_IRON_MID  = {'R_min': 150, 'G_min': 130, 'B_max': 100}   # 黄=中
_IRON_HIGH = {'R_min': 180, 'G_max': 100, 'B_max': 80}    # 红=高
```

### 氡气等值线：
```python
_RADON_LINE = {'R_min': 170, 'G_min': 170, 'B_max': 80}  # 黄色
```

### 铀矿接受量四区：
```python
_URANIUM_LOW  = {'R_max': 120, 'G_min': 100, 'B_max': 120}  # 绿=低
_URANIUM_MID  = {'R_min': 150, 'G_min': 130, 'B_max': 100}  # 黄=中
_URANIUM_HIGH = {'R_min': 200, 'G_min': 100, 'B_max': 80}   # 橘红=较高
_URANIUM_TOP  = {'R_min': 200, 'G_max': 80, 'B_max': 60}    # 红=高
```

---

## 线性特征提取算法（留存参考）

### skeletonize + BFS迹线追踪：
```python
def _extract_linear_features(binary_mask, min_length=5):
    # 1. 闭运算 (binary_closing) — 连接断裂处
    binary_mask = ndimage.binary_closing(binary_mask, kernel=3×3)
    
    # 2. 骨架化 (skeletonize) — 细化到1像素宽
    skeleton = skeletonize(binary_mask)
    
    # 3. 8-邻域BFS迹线追踪
    for each skeleton pixel:
        if not visited:
            BFS追踪连通像素 → 迹线点列表
        if len(trace) >= min_length:
            保留
```

### 像素→世界坐标转换：
```python
def _trace_to_world(traces, raster_path):
    with rasterio.open(raster_path) as src:
        transform = src.transform  # Affine transform
        for each pixel (px, py):
            wx, wy = rasterio.transform.xy(transform, py, px)
            # 注意: rasterio的xy函数参数是(row, col) = (py, px)
```
