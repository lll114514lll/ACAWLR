# visual/stratigraphy_viz.py — 地层可视化详细解释

## ⚠ 调用状态

**部分调用** — 从 __init__.py 导出，但主流程未直接使用

### 被导出的函数（但主管道未直接调用）：
- `plot_elevation_drillholes()` — 标高感知3D钻井图
- `plot_mining_area_comparison()` — 矿区对比分析
- `plot_stratigraphic_column()` — 单井地层柱状图
- `plot_multi_column_comparison()` — 多井地层柱对比

### v0.5.0 已移除引用的函数：
- `plot_fault_distance_distribution()` — 断层距离分布 [v0.5.0移除]
- `plot_fault_plane_with_drillholes()` — 断层面+钻井图 [v0.5.0移除]

```python
# __init__.py 中:
# v0.5.0: 断层已移除
# plot_fault_distance_distribution,
# plot_fault_plane_with_drillholes,
```

---

## plot_elevation_drillholes() — 标高感知3D钻井 [未在主管道使用]

### 坐标系：
```python
ax = fig.add_subplot(111, projection='3d')

# X, Y 轴: UTM投影坐标 (米)
# Z 轴: z_absolute = elevation - depth (绝对高程, 米)

# 显示: 
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z absolute (m)\n(标高感知: z_absolute = elevation - depth)')

# Y轴整数显示
ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
ax.ticklabel_format(style='plain', axis='y', useOffset=False)
```

### 颜色分配：
```python
hole_ids = drillhole_df['hole_id'].unique()
colors = plt.cm.tab20(np.linspace(0, 1, len(hole_ids)))
# 最多20种颜色循环
```

### 矿化段标记：
```python
# 红色三角 (▲) — s=40, marker='^', edgecolors='darkred'
if mineralized.sum() > 0:
    ax.scatter(x[min_flag>0], y[min_flag>0], z[min_flag>0],
        color='red', s=40, marker='^', edgecolors='darkred',
        linewidth=0.5, zorder=5)
```

---

## plot_mining_area_comparison() — 矿区对比 [未在主管道使用]

### 4个子图布局：
```
┌──────────┬──────────┐
│ AUC对比   │ F1对比   │
├──────────┼──────────┤
│ P/R双柱   │ 样本量    │
└──────────┴──────────┘
```

### 参数要求：
```python
area_results: dict {
    area_name: {
        'metrics': ProspectMetrics,  # 含 auc, f1, precision, recall
        'y_pred': np.ndarray,        # 或 'test_df_viz' DataFrame
        'y_true': np.ndarray,
    }
}
```

### 数据容错（多种来源兼容）：
```python
# 从多种可能的数据源获取样本量
if 'y_pred' in r:
    n_samples = len(r['y_pred'])
elif 'test_df_viz' in r:
    n_samples = len(r['test_df_viz'])
else:
    n_samples = 0
```

---

## plot_stratigraphic_column() — 单井地层柱 [未在主管道使用]

### 岩性颜色映射：
```python
color_map = {
    '砂岩': 'gold', '粗砂岩': 'darkgoldenrod', '中砂岩': 'goldenrod',
    '细砂岩': 'khaki', '粉砂岩': 'darkkhaki', '泥岩': 'gray',
    '砾岩': 'saddlebrown', '炭': 'black', '碳质泥岩': 'dimgray',
    '砂砾岩': 'peru', '粗砾岩': 'sienna',
}
```

### 矿化段着色：
```python
if mineralized:
    color = 'red'
    hatch = '//'  # 斜线填充 → 区分矿化段
else:
    color = color_map.get(lithology, 'lightblue')
    hatch = ''
```

### 柱状图绘制：
```python
# 每段是一个水平柱子，从 z_bottom (底部绝对高程) 开始
ax.bar(0, thickness, bottom=z_bottom, width=0.6, color=color,
       edgecolor='black', linewidth=0.5, hatch=hatch)

# 标签在柱子右侧
ax.text(0.35, (z_top + z_bottom) / 2, lithology, fontsize=8)
```

### 坐标轴：
```python
ax.set_ylabel('绝对高程 Z (m)')  # 标高感知
# X轴无刻度 (set_xticks([]))
```

---

## plot_multi_column_comparison() — 多井对比 [未在主管道使用]

### 参数：
```python
strat_columns: list of StratigraphicColumn  # 最多显示8口井
```

### 布局：
- 1行 × n列，共用Y轴 (`sharey=True`)
- 每列宽度: 3英寸

### 颜色简化：
```python
color = 'red' if mineralized else 'steelblue'
# 简化配色: 仅区分矿化/非矿化
```

---

## plot_fault_distance_distribution() [v0.5.0已移除]

依赖 `dist_to_fault_plane` 列（由 `fault_plane.py` 的 3D 断层面计算产生），v0.5.0 改为 2D 简单距离，此列不再存在。

## plot_fault_plane_with_drillholes() [v0.5.0已移除]

依赖 `FaultPlane` 类，v0.5.0 已废弃断层面构建。
