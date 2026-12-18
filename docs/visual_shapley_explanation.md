# visual/shapley_viz.py — Shapley值可视化详解

## ⚠ 调用状态

**被 run_example.py 调用** — ShapleyExplainer + plot_all_shapley()

### 被调用的函数/类：
- `ShapleyExplainer` — **核心**，统一Shapley解释器接口
- `compute_acawlr_shapley_fast()` — 快速Shapley计算（ACAWLR专用）
- `plot_shapley_summary()` — 特征重要性+beeswarm分布
- `plot_shapley_waterfall()` — 单样本瀑布图
- `plot_shapley_spatial()` — 特征Shapley空间分布
- `plot_shapley_dependence()` — 特征值vs Shapley值的依赖图
- `plot_all_shapley()` — 一键生成所有Shapley图

### 未被外部直接调用（仅内部使用）：
- `compute_shapley_ols()` — OLS公式S18 [仅ShapleyExplainer内部]
- `compute_shapley_gwr()` — GWR公式S24 [仅ShapleyExplainer内部]
- `compute_shapley_acawlr()` — ACAWLR采样近似（S30）[较慢，被fast版替代]
- `_translate_feature_name()` — 特征名中英文翻译
- `_filter_display_features()` — 需要显示的特征筛选
- `_HIDDEN_NAMES`, `_HIDDEN_PREFIXES`, `_STRIP_PREFIXES` — 过滤配置

---

## 数据提取详解

### compute_acawlr_shapley_fast() — 快速Shapley计算

**这是实际使用的Shapley计算方法。**

**输入数据：**
```python
X: np.ndarray, shape=(n_samples, n_features), dtype=float32
   — 特征值（可以是原始值或缩放后的值）

spatial_coords: np.ndarray, shape=(n_samples, 3), dtype=float32
   — 空间坐标 (x, y, z)
```

**计算过程（三步）：**

1. **获取空间权重：**
```python
weights_all = model.spatial_weight_net(S_t).cpu().numpy()
# shape: (n, p+1)
feature_weights = weights_all[:, :p]  # (n, p) 每个特征的空间权重
biases = weights_all[:, p]             # (n,) 截距
```

2. **计算每个特征的对数几率(logit)贡献：**
```python
contributions = feature_weights * X  # (n, p) — w_k(x,y,z) × x_k
```

3. **精确Shapley值：** 移除单个特征后的概率变化
```python
for each feature k:
    logit_without_k = logits - contributions[:, k]  # 去掉特征k的对数几率
    prob_without_k = sigmoid(logit_without_k)       # 去掉特征k的预测概率
    shap_values[:, k] = prob_full - prob_without_k   # Δ概率 = Shapley值
```

4. **归一化到总和等于 prob - base_prob：**
```python
shap_sum = shap_values.sum(axis=1)            # 实际总和
target_sum = probs - sigmoid(biases)           # 应该等于的总和
ratio = target_sum / shap_sum                  # 缩放比例
shap_values *= ratio                           # 重缩放
```

**输出：**
```python
shap_values: np.ndarray, shape=(n, p), dtype=float64
  — 每个样本每个特征的Shapley值（概率空间）
  — 正值=该特征推高预测概率, 负值=压低
  — 值域: [-1, 1] (因为概率在[0,1]范围内)

base_values: np.ndarray, shape=(n,), dtype=float64
  — 基准值 = sigmoid(bias)
  — 所有特征值=0时的预测概率
  — 值域: [0, 1]
```

---

## 图例/可视化详解

### plot_shapley_summary() — 摘要图

**图尺寸：** `figsize=(16, max(5, 3 + p_display × 0.3))` — 高度随特征数自适应

**左图 - 全局重要性：**
```python
importance = |shap_values|.mean(axis=0)  # 各特征Shapley绝对值均值
# 水平条形图，颜色由值大小决定 (RdYlGn colormap)
```

**右图 - Beeswarm分布：**
```python
for each feature:
    x_norm = (X_col - X_col.min()) / (X_col.max() - X_col.min() + 1e-8)
    # 散点颜色 = 归一化特征值 (RdBu_r colormap)
    # 低=蓝色, 中=白色, 高=红色
    scatter = ax.scatter(shap_vals, rank + random_offset,
        c=x_norm, cmap='RdBu_r', s=3, alpha=0.6)

cbar = fig.colorbar(scatter)
cbar.set_label('Feature value (normalized)', fontsize=9)
```

### 特征名称过滤和翻译：

```python
# 隐藏规则
_HIDDEN_NAMES = {'dist_to_mineralization', 'mineralization_thickness', ...}
_HIDDEN_PREFIXES = ('area_',)

# 前缀去除
_STRIP_PREFIXES = {'lith_color_', 'lith_grain_', 'lith_special_'}
# 'lith_color_红色' → '红色'

# 中文翻译
_FEATURE_NAME_CN = {
    'depth_norm': '深度(归一化)',
    'dist_to_fault': '到断层距离',
    ...
}
```

### plot_shapley_spatial() — 空间分布

**坐标系：**
```python
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.ticklabel_format(style='plain', axis='both', useOffset=False)
ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))  # 整数
ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))
ax.set_aspect('equal')  # 等比例尺
```

**散点颜色范围（对称配色）：**
```python
sc1 = ax.scatter(x, y, c=shap_vals,
    cmap='RdBu_r',  # 红-白-蓝（对称于0）
    vmin=-abs(vals).max(), vmax=abs(vals).max(),  # 对称范围
    s=25, edgecolors='black', linewidth=0.3)

cbar1.set_label('Shapley value (灰色=0)', fontsize=9)
```

### plot_shapley_waterfall() — 瀑布图

**图尺寸：** `figsize=(10, 4 + p_display × 0.25)` — 高度随特征数自适应

**颜色编码：**
```python
if shap_value > 0:
    color = '#d73027'  # 红色（推高预测）
else:
    color = '#4575b4'  # 蓝色（压低预测）
```

**基准值条：**
```python
ax.barh(0, base_val, height=0.5, color='gray', alpha=0.6)
# 灰色条显示基准预测概率
```

**预测值条：**
```python
ax.barh(n+1, final_pred, height=0.5, color='black', alpha=0.8)
# 黑色条显示最终预测概率
```

### plot_shapley_dependence() — 依赖图

**图尺寸：** `figsize=(9, 6)`

**颜色表示：**
- 若有交互特征: 颜色 = 交互特征值 (viridis colormap)
- 若无交互特征: 颜色 = 自身特征值
- 颜色条标签 = 交互特征名 (翻译后)

**趋势线：** 简单移动平均
```python
window = max(5, n_samples // 20)
sv_smooth = np.convolve(sv_sorted, np.ones(window)/window, mode='same')
ax.plot(x_sorted, sv_smooth, 'r-', linewidth=2, alpha=0.7)
```

---

## ShapleyExplainer 类

### 支持的模型类型：
```python
'ols'         — OLS线性回归 (S18)
'gwr'         — 地理加权回归 (S24)
'acawlr'      — ACAWLR采样近似 (S30) [较慢]
'acawlr_fast' — ACAWLR快速近似 [实际使用]
```

### 两种重要性：
```python
def global_importance(self):
    return np.abs(shap_values).mean(axis=0)
    # 所有样本的绝对Shapley均值

def mineralization_importance(self, y_true):
    mask = y_true == 1
    return np.abs(shap_values[mask]).mean(axis=0)
    # 仅矿化样本的绝对Shapley均值
```
