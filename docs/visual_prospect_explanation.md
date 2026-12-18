# visual/prospect_mapper.py — 矿产前景图详细解释

## ⚠ 调用状态

**被 run_example.py 调用** 和 **被 voxel_prediction.py 调用**

### 被调用的函数：
- `plot_2d_prospect_slice()` — **最核心的前景图函数**，run_example.py 和 voxel_prediction.py 都使用
- `plot_spatial_comparison()` — 空间对比图，run_example.py 使用
- `plot_3d_drillhole_comparison()` — 3D钻孔对比，run_example.py 使用
- `plot_3d_prospect_volume()` — 3D体渲染，voxel_prediction.py 使用
- `plot_mineralized_voxel_3d()` — 矿化体素红白渲染，voxel_prediction.py 使用
- `plot_depth_slices()` — 深度切片面板，voxel_prediction.py 使用
- `generate_full_dashboard()` — 综合面板 [未使用]

---

## ★核心★ plot_2d_prospect_slice() — 2D前景图

这是整个项目中使用最频繁的可视化函数，理解其坐标系和图例至关重要。

### 函数签名：
```python
def plot_2d_prospect_slice(grid_x, grid_y, prospect_2d,
    train_points=None, contour_levels=8, title='...',
    save_path=None, figsize=None, marker_size=None,
    max_thickness=None, values_are_meters=False)
```

### 坐标系详解

#### 输入网格坐标：
```python
grid_x: np.ndarray, shape=(nx,), dtype=float64
  — X方向网格线坐标，从 compute_spatial_params() 生成
  — 值: np.linspace(x_min, x_max, grid_nx)
  — 单位: 米 (UTM投影坐标), 如 [384000, 384050, 384100, ...]
  
grid_y: np.ndarray, shape=(ny,), dtype=float64
  — Y方向网格线坐标
  — 值: np.linspace(y_min, y_max, grid_ny)
  — 单位: 米 (UTM投影坐标), 如 [4231000, 4231050, 4231100, ...]
```

#### prospect_2d 的形状：
```python
prospect_2d: np.ndarray, shape=(ny, nx), dtype=float32
  — 注意：形状是 (ny行, nx列)，即 (Y方向, X方向)
  — 这与 np.meshgrid(grid_x, grid_y) 的输出一致
  — 值域: [0, max_thickness] 米 (如果 values_are_meters=True)
          或 [0, 1] 概率 (如果 values_are_meters=False)
```

#### ⚠ 关键：pcolormesh 网格边缘计算

代码中有一个**非常关键的细节**——**网格边缘 vs 网格中心**：

```python
# 从网格中心计算网格边缘 (避免 pcolormesh shading 维度不匹配)
# prospect_2d 形状为 (ny, nx), pcolormesh 期望 C 形状 (nrows, ncols)
# X边缘: ncols+1 (来自grid_x), Y边缘: nrows+1 (来自grid_y)

dx_half = (grid_x[1] - grid_x[0]) / 2.0  # 半格距
dy_half = (grid_y[1] - grid_y[0]) / 2.0

# 边缘坐标 = 从中心向外扩展半个格距
x_edges = np.linspace(grid_x[0]-dx_half, grid_x[-1]+dx_half, len(grid_x)+1)
y_edges = np.linspace(grid_y[0]-dy_half, grid_y[-1]+dy_half, len(grid_y)+1)
```

**为什么这样处理？**
- `grid_x/grid_y` 是网格**中心**坐标（共 nx/ny 个点）
- `pcolormesh` 需要网格**边缘**坐标（共 nx+1/ny+1 个点）
- 中心→边缘 = 向外各扩展半个格距

### 图例 (Colorbar) 详解

#### 颜色映射 (Colormap)：
```python
_CMAP_PROSPECT = LinearSegmentedColormap.from_list(
    'white_ylgn_prospect',
    ['#ffffff', '#ffffcc', '#c2e699', '#78c679', '#238443'], N=256)
```
- 白色 (#ffffff) → 浅黄 (#ffffcc) → 浅绿 (#c2e699) → 中绿 (#78c679) → 深绿 (#238443)
- 0值=白色, 高值=深绿色

#### 颜色条数值范围确定逻辑：
```python
if values_are_meters:
    # 前景图已经以米为单位
    thickness_map = prospect_2d  # 直接使用
    if max_thickness is None:
        raw_max = np.nanmax(prospect_2d)
        max_thickness = _ceil_to_5(raw_max) if raw_max > 0 else 5
else:
    # 厚度转换: prospect_2d (0-1) → thickness_map (米)
    if max_thickness is None:
        raw_max = np.nanmax(prospect_2d)
        max_thickness = _ceil_to_5(raw_max * 100)  # ⚠ 关键：概率×100→米
    thickness_map = prospect_2d * max_thickness
```

**`_ceil_to_5()` 函数：**
```python
def _ceil_to_5(x):
    """向上取到5的整数倍"""
    return int(np.ceil(x / 5.0) * 5)
    # 20.1 → 25, 25 → 25, 26 → 30
```

**颜色条显示范围：**
```python
vmin = 0
vmax = max_thickness + 5  # 最大值再加5作为显示余量

# 颜色条刻度：每5m一个
cbar.set_ticks(np.arange(0, max_thickness + 5, 5))
```

**颜色条标签：**
```python
if values_are_meters:
    cbar.set_label('矿体厚度 (m)')       # 真实厚度
else:
    cbar.set_label('等效矿体厚度 (m)')    # 概率换算的等效厚度
```

### 图例标记大小

#### 钻孔点大小 (marker_size)：
```python
# 来自 compute_spatial_params():
marker_size = max(25, min(150, 12000 / max(grid_nx, grid_ny)))
```
**计算逻辑：**
- `grid_nx` 越大（网格越密）→ `12000/grid_nx` 越小 → 标记越小
- 限制在 [25, 150] 范围内
- 例如：100×100网格 → 12000/100=120 → marker_size=120

#### 图例标记大小：
代码中使用固定大小：
```python
legend_elements = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
               markersize=8, label='矿化 (target=1)'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue',
               markersize=8, label='非矿化 (target=0)'),
]
```
**注意：** 图例标记 `markersize=8` 是固定的，与数据点的 `marker_size` 不同。数据点大但图例标记小——这是 Matplotlib 的惯例。

### 等值线

```python
contour = ax.contour(gx, gy, thickness_map,
    levels=contour_levels,  # 默认8条等值线
    colors='black', linewidths=0.6, alpha=0.7)
ax.clabel(contour, inline=True, fontsize=7, fmt='%d m')
```
- 等值线自动在 [vmin, vmax] 范围内均匀分布8条
- 标注格式：整数+米单位，如 "5 m", "10 m"

### 高厚度区域突出
```python
high_level = max_thickness * 0.7
ax.contourf(gx, gy, thickness_map,
    levels=[high_level, max_thickness],
    colors=['none'], hatches=['///'], alpha=0.3)
```
- 超过最大厚度70%的区域用斜线填充标记

---

## plot_spatial_comparison() — 空间对比图

### 坐标系：
- X轴标签: 'X (m)'，使用 `ticklabel_format(style='plain')` 显示完整数字
- Y轴标签: 'Y (m)'
- `ax.set_aspect('equal')` — 等比例尺

### 三个子图：
1. **真实矿化分布** — colormap='coolwarm', vmin=0, vmax=1
2. **预测成矿前景** — colormap='RdYlGn', vmin=0, vmax=1
3. **预测误差** (prediction - target) — colormap='RdBu_r', vmin=-1, vmax=1

### 散点大小：
- 固定 `s=12`, edgecolors='none'

---

## plot_3d_drillhole_comparison() — 3D钻孔对比

### 坐标系：
- 3D坐标轴
- X轴: `ticklabel_format(style='plain')` 避免科学计数法
- Y轴: 同上
- Z轴: '深度 (m)'，注意 `ax.invert_zaxis()` — **Z轴反转**（深处在下）
- 视角: elev=20°, azim=-45°

### 钻孔颜色：
- 使用 `plt.cm.tab20` — 最多20种颜色循环

### 图例：
```python
legend_elements = [
    plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='red',
               markersize=10, label='Known Mineralization'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='yellow',
               markersize=8, label='预测高前景 (>0.5)'),
]
```
- 红色三角=已知矿化 (markersize=10)
- 黄色圆点=预测高前景 (markersize=8)

---

## plot_3d_prospect_volume() — 3D前景体渲染

### 坐标系转换（体素索引→实测坐标）：

```python
if voxel_meta is not None:
    # 有实测坐标元数据
    xc = voxel_meta.get('x_coords')  # (nx,) 实测X坐标数组
    yc = voxel_meta.get('y_coords')  # (ny,) 实测Y坐标数组
    zc = voxel_meta.get('z_coords')  # (nz,) 实测Z坐标数组
    
    # 体素索引 → 实测坐标
    ix = np.clip((xx[mask].flatten() * step).astype(int), 0, len(xc)-1)
    x_valid = xc[ix]  # 真实米坐标
    x_label = 'X (m)'
else:
    # 无实测坐标，使用体素索引
    x_valid = xx[mask].flatten() * step  # 体素索引×步长
    x_label = 'X (voxels)'
```

### 颜色映射：
```python
red_white = LinearSegmentedColormap.from_list(
    'red_white', ['#ffffff', '#ffaaaa', '#ff4444', '#cc0000', '#660000'])
# 白色 → 浅红 → 红 → 深红 → 暗红
```

### 视角控制：
```python
view_name → elev, azim:
  'top'   → (90, 0)    俯视XY平面
  'front' → (0, -90)   正视XZ平面
  'side'  → (0, 0)     侧视YZ平面
```

### Z轴反转：
```python
ax.invert_zaxis()  # 深度增加=Z减小（地表在上，深处在下）
```

---

## plot_mineralized_voxel_3d() — 矿化体素红白渲染

### 体素颜色规则：
- **含矿体素 (vol==1):** 红色, alpha=0.7, s=15×step
- **无矿体素 (vol==0):** 白色, alpha=0.15, s=2×step

### 图例：
- 由 `ax.legend()` 自动生成（scatter的label参数）

---

## 图例大小问题总结

1. **2D前景图：** 数据点 `marker_size` 由 `12000/grid_nx` 动态计算（范围25-150），但图例标记固定 `markersize=8`
2. **3D图：** 图例标记固定大小（10或8），与数据点大小可能不一致
3. **空间对比图：** 散点固定 `s=12`，colorbar使用默认大小
4. **颜色条：** 所有图的colorbar使用 `shrink=0.85`（缩为默认的85%）

## 图例数值确定总结

1. **2D前景图颜色条：** `vmin=0, vmax=ceil_to_5(max_value)+5`，刻度每5m
2. **概率模式：** `max_thickness = ceil_to_5(max_prob × 100)`，概率0.73 → 75m刻度上限
3. **厚度模式：** `max_thickness = ceil_to_5(max(raw_thickness))`，厚度23.2m → 25m上限
4. **等值线标签：** `fmt='%d m'` 整数显示
5. **3D体渲染颜色条：** `vmin=threshold, vmax=1.0`，标签为'成矿前景'
