# visual/lithology_mapper.py — 岩性厚度图/前景图详细解释

## ⚠ 调用状态

**被 run_example.py 调用** — 核心可视化模块

### 被调用的函数：
- `draw_lithology_dashboard()` — 一键生成所有岩性面板，run_example.py 使用
- `draw_lithology_thickness()` — 岩性厚度图，run_example.py (generate_deferred_viz) 使用
- `draw_ore_body()` — 矿体前景图（不规则环形），run_example.py 使用
- `draw_lithology_prospectivity()` — 岩性前景图，在 dashboard 中调用
- `filter_lithology()` — 按粒度+氧化类型筛选，被其他函数调用
- `classify_oxidation()` — 氧化类型分类，被 filter_lithology 调用

### 未被外部调用的内部函数（仅模块内使用）：
- `_interpolate_2d()` — IDW/Griddata 2D插值
- `_interpolate_dispatch()` — 插值调度器
- `_estimate_structure_direction()` — 估算构造方向
- `_estimate_reference_thickness()` — 估算参考厚度
- `_ellipsoidal_density()` — 椭球核密度估计
- `_render_lithology_map()` — 统一渲染函数
- `_save_empty_map()` — 数据不足时的空白图
- `_draw_combined_lithology_map()` — 2×2综合面板 [未使用]

---

## ★核心★ draw_lithology_thickness() — 岩性厚度图

### 数据提取详解

#### 厚度数据来源：
```python
# 从 seg_from 和 seg_to 列提取真实厚度
subset['thickness'] = (subset['seg_to'] - subset['seg_from']).abs()

# 然后按钻孔坐标聚合（同一(x,y)位置的多个深度段厚度累加）
grouped = subset.groupby(['x', 'y'])['thickness'].sum().reset_index()
points = grouped[['x', 'y']].values   # (N, 2), 钻孔坐标
values = grouped['thickness'].values  # (N,), 累计厚度 (米)
```

**数据含义：**
- `points`: 钻孔的二维平面坐标，相同坐标的不同深度段聚合为一个点
- `values`: 该钻孔位置的总厚度（各段厚度的累加），单位：米
  - 例如钻孔ZK001有三段砂岩：2m + 3m + 1.5m = 6.5m 总厚度
  - `values[i] = 6.5` (float)

#### 如果没有 seg_from/seg_to 列（回退逻辑）：
```python
# 回退为点密度 → 归一化 → 参考厚度 (等效米)
points = subset[['x', 'y']].values
values = np.ones(len(subset))  # 每个采样点为1
# 插值后归一化到[0,1]，再乘以参考厚度
```

**`_estimate_reference_thickness()` 参考厚度：**
```python
def _estimate_reference_thickness(subset):
    if 'seg_from' in subset.columns and 'seg_to' in subset.columns:
        t = (subset['seg_to'] - subset['seg_from']).abs()
        t = t[t > 0]
        if len(t) >= 3:
            return float(np.median(t))  # 该岩性段的中位厚度
    return 10.0  # 默认10m
```

### 插值方法

使用 IDW (反距离加权) 插值：
```python
grid = _interpolate_dispatch(points, values, sp['grid_x'], sp['grid_y'],
    method='idw', radius=sp['x_span'] / 4)
```

**IDW算法细节：**
```python
def _interpolate_2d(points, values, xi, yi, method='idw', power=2.0, radius=None):
    tree = cKDTree(points)
    for each grid cell:
        if radius is None:
            dists, idxs = tree.query([xq, yq], k=min(16, len(points)))  # 最多16个近邻
        # 权重 = 1 / distance^2
        w = 1.0 / (dists ** power)  # power=2
        grid[i,j] = Σ(w × values[idxs]) / Σ(w)
```

### 自适应平滑
```python
adapt_sigma = max(1.0, min(3.5, 200.0 / max(nx, ny, 1)))
grid = gaussian_filter(grid, sigma=adapt_sigma)
```
- 网格越大 → sigma越小 → 平滑越少（保留更多细节）
- 网格越小 → sigma越大 → 平滑越多（避免过拟合）
- 范围: [1.0, 3.5]

### 泥岩/粉砂岩的特殊处理 — 椭球密度
```python
if lithology_type in ('mudstone', 'siltstone'):
    theta = _estimate_structure_direction(subset, points)
    ellip = _ellipsoidal_density(points, sp, theta_deg=theta)
    if ellip.max() > 0:
        ellip = ellip / ellip.max()
    grid = grid * ellip  # 原始厚度 × 椭球形状
```

**原因：** 泥岩/粉砂岩以沉积透镜体形式赋存，呈椭球状而非各向同性扩散。

---

## draw_ore_body() — 矿体不规则环形前景图

### 数据处理：
```python
ore_samples = df[df['target'] == 1].copy()  # 仅矿化样本
points = ore_samples[['x', 'y']].values
```

### 不规则环形算法：
```python
# 多角度核密度混合 → 模拟不规则环形
angles = [theta, (theta+45)%180, (theta+90)%180]
grids = []
for ang in angles:
    g = _ellipsoidal_density(points, sp, a_ratio=2.5, theta_deg=ang)
    g = g / g.max()  # 归一化
    grids.append(g)
grid = np.maximum.reduce(grids)  # 取三个角度密度的最大值
```
- 主方向 + 偏45° + 偏90° 三个椭球核的逐像素最大池化
- 形成不规则环形（非完美的椭圆）

### 厚度换算：
```python
grid = grid / grid.max()         # 归一化到 [0, 1]
ref_thickness = _estimate_reference_thickness(ore_samples)  # 矿化段中位厚度
grid = grid * ref_thickness      # 换算为米
grid = gaussian_filter(grid, sigma=1.5)  # 最终平滑
```

---

## _ellipsoidal_density() — 椭球核密度估计

### 带宽计算 (Scott规则)：
```python
tree = cKDTree(points)
dists, _ = tree.query(points, k=min(5, len(points)))
bandwidth = np.median(dists[:, -1]) * 2.0
bandwidth = max(bandwidth, sp['x_span'] / 40)
```

### 椭球协方差矩阵：
```python
theta = np.radians(theta_deg)
cos_t, sin_t = np.cos(theta), np.sin(theta)

# 长轴方向拉伸 a_ratio 倍
cov_xx = (bandwidth * a_ratio * cos_t)**2 + (bandwidth * sin_t)**2
cov_yy = (bandwidth * cos_t)**2 + (bandwidth * a_ratio * sin_t)**2
cov_xy = (bandwidth**2 * (a_ratio**2 - 1)) * sin_t * cos_t
```

### 马氏距离核：
```python
for each sample point (px, py):
    dx = xi - px    # X方向偏移
    dy = yi - py    # Y方向偏移
    mahal = (cov_yy*dx² - 2*cov_xy*dx*dy + cov_xx*dy²) / det
    grid += exp(-0.5 * mahal)  # 高斯核
```

---

## _estimate_structure_direction() — 构造方向估计

### 优先级：
1. **密度场加权PCA** — 从 density_* 开头的列提取权重
2. **固定回退 30°** — 无法识别时使用

```python
# 密度场加权PCA
weights = sum of density_* columns (归一化)
pm = points - weighted_average(points)
cov = (pm.T * weights) @ pm / weights.sum()
eigvals, eigvecs = np.linalg.eigh(cov)
principal = eigvecs[:, -1]  # 最大特征向量
theta_deg = np.degrees(np.arctan2(principal[1], principal[0])) % 180
```

**v0.5.0已移除的估算方法（不再使用）：**
- 断层距离场梯度 (fault_dist)
- 水系/铁染/氡气栅格主方向
- 物源方向配置 (PROVENANCE_CONFIG)

---

## _render_lithology_map() — 统一渲染

### 坐标系：
```python
fig, ax = plt.subplots(figsize=(sp['fig_width'], sp['fig_height']))

xi = sp['grid_x']  # (nx,) X坐标
yi = sp['grid_y']  # (ny,) Y坐标
gx, gy = np.meshgrid(xi, yi)  # (ny, nx)

im = ax.pcolormesh(gx, gy, grid_render, ...)
```

### 颜色映射规则：

| 类型 | Colormap | 颜色序列 |
|------|----------|----------|
| 矿体 (ore) | `_CMAP_ORE_OXIDIZED` | 白→黄→橙→棕 |
| 氧化色 | `_CMAP_ORE_OXIDIZED` | 白→黄→橙→棕 |
| 还原色 | `_CMAP_REDUCED` | 白→浅绿→蓝 |
| 默认/其他 | `_CMAP_DEFAULT` | 白→黄绿→绿 |

```python
_CMAP_ORE_OXIDIZED = ['#ffffff', '#fff7bc', '#fec44f', '#d95f0e', '#993404']
_CMAP_REDUCED      = ['#ffffff', '#e0f3db', '#a8ddb5', '#43a2ca', '#0868ac']
_CMAP_DEFAULT      = ['#ffffff', '#ffffcc', '#c2e699', '#78c679', '#238443']
```

### 渲染方式差异：

**矿体图：**
```python
ax.pcolormesh(gx, gy, grid_render,
    cmap=cmap_name, vmin=vmin, vmax=vmax,
    shading='gouraud', alpha=0.90)  # Gouraud 平滑着色
cs = ax.contour(gx, gy, grid_render, levels=levels,
    colors='darkred', linewidths=0.5, alpha=0.6)  # 暗红色等值线
```

**非矿体图：**
```python
ax.pcolormesh(gx, gy, grid_render,
    cmap=cmap_name, vmin=vmin, vmax=vmax,
    shading='gouraud', alpha=0.90)
cs = ax.contour(gx, gy, grid_render, levels=levels,
    colors='black', linewidths=0.4, alpha=0.55)  # 黑色等值线
```

### ⚠ 等值线层数自适应：
```python
is_thickness = (vmax > 1.0)  # 厚度图 (>1m)
n_levels = 18 if is_thickness else 10  # 厚度图18层, 前景图10层
level_start = vmin + (vmax - vmin) * 0.02 if is_thickness else vmin
levels = np.linspace(level_start, vmax, n_levels)
```

### 自适应平滑：
```python
adapt_sigma = max(0.8, min(2.5, 150.0 / max(nx, ny, 1)))
grid_render = gaussian_filter(grid, sigma=adapt_sigma)
```

### 颜色条 (Colorbar)：
```python
cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02, extend='max')
cbar.set_ticks(np.linspace(vmin, vmax, 6))  # 6个均匀刻度
cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))  # 一位小数
```

**颜色条标签：**
- 矿体图: `'矿体厚度 (m)'`
- 氧化图: `'氧化{岩性}厚度 (m)'`
- 还原图: `'还原{岩性}厚度 (m)'`

### 样本点标记：
```python
marker_size = max(10, sp['marker_size'] * 0.8)  # 使用空间参数的80%
ax.scatter(subset['x'], subset['y'],
    c='black', s=marker_size, marker='o',
    edgecolors='white', linewidth=0.3, alpha=0.7,
    label='Samples')
```

### 图例大小：
```python
ax.legend(fontsize=9, loc='upper right')
# 注意：图例中的'Samples'标记大小由 marker_size 决定（动态）
# 图例默认继承scatter的大小，此处不手动设置markersize
```

---

## 图例数值确定总结

1. **厚度图vmin/vmax：**
   - vmin 固定为 0
   - vmax = `ceil(raw_max / 5) × 5`，向上取整到5的倍数
   - 例如 raw_max=23.2 → vmax=25

2. **颜色条刻度：**
   - `np.linspace(vmin, vmax, 6)` → 6个均匀刻度
   - 例如 vmax=25 → 刻度=[0, 5, 10, 15, 20, 25]

3. **等值线层数：**
   - 厚度图(vmax>1): 18层密集等值线
   - 前景图(vmax≤1): 10层等值线

4. **颜色条格式：**
   - `.1f` 格式（一位小数）
   - 标签为'{岩性}厚度 (m)'
