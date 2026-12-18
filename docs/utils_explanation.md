# utils.py — 训练工具详细解释

## ⚠ 调用状态

**被 run_example.py 调用** — Trainer 和 Metrics + 优化器对比

### 被调用的类/函数：
- `ProspectMetrics` — **核心**，评估指标计算
- `ACAWLR_TabularTrainer` — **核心**，表格模型训练器
- `ACAWLR_VoxelTrainer` — 体素模型训练器（被voxel_prediction使用）
- `compare_optimizers_schedulers()` — **核心**，优化器对比
- `OPTIMIZER_SCHEDULER_COMBOS` — 组合列表（被run_example引用）
- `FocalLoss` — 被voxel_prediction使用

---

## ProspectMetrics — 评估指标

### 数据提取：
```python
metrics = ProspectMetrics(y_true, y_pred, threshold=0.5, mode='binary')
```

**输入：**
```python
y_true: np.ndarray, shape=(N,), dtype=float/int
  — 真实标签, [0, 1, 0, 1, ...]
  — 会被 .flatten() 展平

y_pred: np.ndarray, shape=(N,), dtype=float
  — 预测值
  — binary模式: 概率 [0, 1]
  — regression模式: 连续值 (米)
```

### binary模式输出属性：
```python
metrics.auc        — float, ROC-AUC (0.5~1.0)
metrics.f1         — float, F1 Score
metrics.precision  — float, 精确率
metrics.recall     — float, 召回率
metrics.accuracy   — float, (TP+TN)/(N)
metrics.cm         — np.ndarray (2,2), 混淆矩阵 [[TN, FP], [FN, TP]]
```

### regression模式输出属性：
```python
metrics.rmse  — float, 均方根误差 (单位: 米)
metrics.r2    — float, R²决定系数 (-∞~1)
metrics.mae   — float, 平均绝对误差 (单位: 米)
```

---

## FocalLoss — 焦点损失

**仅在体素训练中使用**，处理体素预测中的极度类别不平衡。

```python
FocalLoss(alpha=0.75, gamma=2.0)
# FL(p_t) = -α_t × (1-p_t)^γ × log(p_t)
```

**alpha自适应：**
```python
pos_ratio = n_pos / n_total  # 体素正样本率
alpha = 0.25 + 0.5 × (1 - pos_ratio)  # [0.25, 0.75]
# 正样本越少 → alpha越高 → 正样本权重越大
```

---

## ACAWLR_TabularTrainer — 表格训练器

### 支持的优化器（全部已接入）：
```python
Adam, SGD, AdamW, RMSprop, Adagrad, Adadelta
# 各优化器参数:
#   SGD: momentum=0.9
#   其余: weight_decay=1e-4
```

### 支持的调度器（全部已接入）：
```python
Reduce, MultiStep, Cosine, CosineWarmRestarts, Step, Lambda, Constant
# 默认: ReduceLROnPlateau (mode='min', factor=0.5, patience=20)
```

### 类别权重自动计算：
```python
def set_class_weights(train_dataset):
    y = train_dataset.y.flatten()
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    pos_weight = n_neg / n_pos  # 负/正比例
    self.criterion = BCEWithLogitsLoss(pos_weight=pos_weight)
```

### 样本权重 (矿区加权)：
```python
def set_sample_weights(weights):
    # weights: (N,) — 每个样本的自定义权重
    # 使用 reduction='none' 版本的 loss，手动加权后平均
    loss = (loss_per_sample × sample_weights).sum() / (weights.sum() + 1e-8)
```

### 训练流程：
```python
for epoch in n_epochs:
    train_loss = train_epoch()
    val_loss = validate_epoch()
    
    # 调度器更新
    if ReduceLROnPlateau: scheduler.step(val_loss)  # 监控验证损失
    else: scheduler.step()
    
    # 早停: patience=15轮验证损失不降 → 停止
    # 自动保存最佳模型到 checkpoints/best_model.pt
```

### 模型保存格式：
```python
checkpoint = {
    'epoch': int,
    'model_state_dict': OrderedDict,
    'optimizer_state_dict': dict,
    'val_loss': float,
    'val_auc': float (or val_rmse for regression),
}
```

---

## ACAWLR_VoxelTrainer — 体素训练器

**关键差异：**

### 混合精度训练：
```python
self.scaler = torch.cuda.amp.GradScaler()  # CUDA AMP
# 自动混合 float16/float32 节省显存
```

### 空间坐标设置（v0.5.0 关键改进）：
```python
# UTM坐标数值很大 (384000~4230000)，直接送入MLP会导致训练不稳定
# → 归一化到 [-1, 1] 范围
trainer.spatial_coords = tensor([[0.0, 0.0, 0.0]])  # 体素网格中心
trainer.spatial_norm = tensor([[cx, cy, cz, norm_x, norm_y, norm_z]])
```

---

## compare_optimizers_schedulers() — 优化器对比

### 评估指标选择：
```python
if mode == 'binary':
    best_score = -1  # AUC越高越好
    sort_key = lambda r: r['metrics'].auc
else:  # regression
    best_score = float('inf')  # RMSE越低越好
    sort_key = lambda r: r['metrics'].rmse
```

### 输出：
- 主日志: `./training_logs/comparison_master_{timestamp}.txt`
- 各组合日志: `./training_logs/training_{combo_name}_{timestamp}.txt`
- TensorBoard: `./training_logs/tensorboard/{combo_name}/`
- 检查点: `./training_logs/checkpoints/{combo_name}/`

### 返回：
```python
best_result = {
    'optimizer': str,        # 如 'Adam'
    'scheduler': str,        # 如 'Reduce'
    'model': nn.Module,      # 已加载最佳权重的模型
    'trainer': Trainer,      # 训练器（可复用）
    'metrics': ProspectMetrics,  # 测试集指标
    'log_file': str,         # 日志路径
    'duration_sec': float,   # 训练耗时
}
```
