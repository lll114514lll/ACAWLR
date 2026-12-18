# visual/metrics_viz.py — 量化评估可视化详解

## ⚠ 调用状态

**被 run_example.py 调用** — plot_all_quantitative() 是主要入口

### 被调用的函数：
- `plot_all_quantitative()` — **核心入口**，一键生成所有评估图，run_example.py 使用
- `plot_roc_pr_curve()` — ROC+PR曲线
- `plot_confusion_matrix()` — 混淆矩阵
- `plot_prediction_distribution()` — 预测分布直方图
- `plot_threshold_analysis()` — 阈值-性能分析
- `compute_best_threshold()` — 最佳阈值搜索
- `plot_reliability_diagram()` — 可靠性图 (ECE校准)
- `plot_probability_calibration()` — 概率校准 (Isotonic)
- `plot_spatial_performance()` — 分矿区性能分解

---

## 图例大小和数值详解

### plot_roc_pr_curve() — ROC + PR 曲线

**图尺寸：** `figsize=(14, 5.5)` — 两个并排子图

**图例大小：**
```python
axes[0].legend(loc='lower right', fontsize=10)
axes[1].legend(loc='upper right', fontsize=10)
```

**图例内容：**
- ROC图: "ACAWLR (AUC = {auc:.4f})" + "Random" (随机基线)
- PR图: "ACAWLR (AP = {ap:.4f})" + "基准线 (样本比例 = {baseline:.3f})"

**基准线计算：**
```python
baseline = y_true.sum() / len(y_true)  # 正样本比例
# 例如: 30%矿化 → baseline=0.3
```

### plot_confusion_matrix() — 混淆矩阵

**图尺寸：** `figsize=(6, 5.5)`

**颜色映射：** `cmap='YlOrRd'` (黄→橙→红，越深越大)

**数值标注：**
```python
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]),
            fontsize=18, fontweight='bold',
            color='white' if cm[i,j] > cm.max()/2 else 'black')
```
- 数值大 → 白色文字 (on dark background)
- 数值小 → 黑色文字 (on light background)

### plot_prediction_distribution() — 预测分布

**图尺寸：** `figsize=(14, 5.5)`

**直方图 bins：**
```python
bins = np.linspace(0, 1, 41)  # 40个区间, 每个0.025宽
```

**图例大小：** `fontsize=9`

**Top 20% 分析：**
```python
top20_thresh = np.percentile(y_pred, 80)  # 80分位数
top20_mask = y_pred >= top20_thresh
top20_pos_rate = y_true[top20_mask].mean()  # top20%中的正样本比例
top20_recall = y_true[top20_mask].sum() / max(y_true.sum(), 1)  # 召回率

# 标注在图上 (右下角文本框中)
```

### plot_threshold_analysis() — 阈值分析

**图尺寸：** `figsize=(10, 6)`

**阈值范围：** `np.linspace(0.05, 0.95, 50)` — 50个候选阈值

**4条曲线：**
- 蓝色: F1 Score
- 绿色: Precision
- 红色: Recall
- 黑色虚线: Accuracy

**最优阈值标记：**
```python
best_idx = np.argmax(f1_scores)
best_t = thresholds[best_idx]
ax.axvline(x=best_t, color='blue', linestyle='--')
ax.text(best_t+0.02, 0.05, f'最优F1\n阈值={best_t:.2f}', ...)
```

### plot_reliability_diagram() — 可靠性图

**分箱：** `n_bins=10` — 10个等宽分箱

**ECE计算：**
```python
for each bin:
    acc = y_true[mask].mean()     # 该箱真实正样本率
    conf = y_pred[mask].mean()    # 该箱预测概率均值
    ece += (n_bin / N) × |acc - conf|  # 加权绝对误差
```

**子图2(分箱分布)：** 柱状图颜色由正样本率决定
```python
bar_colors = plt.cm.RdYlGn(np.array(bin_pos_rates))
# 低正样本率→红色, 高正样本率→绿色
```

### plot_spatial_performance() — 分矿区性能

**图尺寸：** `figsize=(max(14, 4×n_areas), 11)` — 随矿区数量自适应

**子图布局：**
1. AUC+F1双柱状图 (占2行3列的前3格)
2. 样本量+正样本率 (双Y轴)
3. 最佳阈值柱子（颜色渐变）
4. 空间误差散点图 (仅有坐标时) 或 指标表格

### plot_probability_calibration() — 概率校准

**校准方法：** IsotonicRegression (保序回归)
```python
iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds='clip')
y_calibrated = iso.fit_transform(y_pred, y_true)
```

**图尺寸：** `figsize=(14, 5.5)`
- 左: 校准前后Reliability曲线对比
- 右: 校准前后直方图叠加

---

## 坐标轴格式

所有图使用：
```python
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
```

**空间坐标轴：**
```python
ax.ticklabel_format(style='plain', axis='both', useOffset=False)
ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))  # 整数格式
ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))
```
- 关闭科学计数法
- 使用整数格式（适合UTM坐标）
- `set_aspect('equal')` — 等比例尺
