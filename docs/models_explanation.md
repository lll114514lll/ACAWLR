# models.py — 模型定义详细解释

## ⚠ 调用状态

**被 run_example.py 调用** — ACAWLR_Tabular 是主模型

### 被调用的类：
- `ACAWLR_Tabular` — **核心模型**，run_example.py 训练使用
- `ACAWLR_Voxel` — 体素模型 [未直接使用，ASP NN替代]
- `make_acawlr()` — 工厂函数 [仅内部使用]

### 未被调用的类：
- `ACAWLR_Hybrid` — 混合模型（定义完整但从未在任何地方使用）

---

## ★核心★ ACAWLR_Tabular — 表格模型

### 架构：
```
输入: (x_features, spatial_coords)
  │
  ├── spatial_coords → SpatialWeightNetwork → weights (n_features+1)
  │   │
  │   ├── feature_weights = weights[:, :n_features]  # 每个特征的空间权重
  │   └── bias = weights[:, -1]                      # 空间截距
  │
  └── 加权回归: logit = Σ(w_k(x,y,z) × x_k) + b(x,y,z)
       │
       ├── mode='binary': sigmoid(logit) → [0,1] 概率
       └── mode='thickness': logit → 直接输出厚度(米)
```

### 关键设计决策：
```python
self.spatial_weight_net = SpatialWeightNetwork(
    spatial_dim=3,
    n_coefficients=n_features + 1,  # +1 是截距
    dense_layers=[8, 4],            # v0.5.0降低复杂度
    drop_out=0.2
)
```

### 数据流：
```python
# 输入
x_features:    (B, n_features)   float32  # 地质特征 (one-hot + 距离)
spatial_coords: (B, 3)           float32  # 空间坐标 (x, y, z)

# 中间
weights:        (B, n_features+1) float32  # 空间权重 (神经网络输出)
feature_weights:(B, n_features)   float32  # 每个特征的权重
bias:           (B, 1)            float32  # 截距

# 输出
y_pred:         (B, 1)            float32  # 预测值
  — mode='binary'时: [0, 1] 概率
  — mode='thickness'时: 直接输出米 (无sigmoid)
```

### geological_prior 模式 (use_geological_prior=True)：
```python
if self.use_geological_prior:
    prior_weights = self.prior_encoder(x_features)  # 特征→先验权重
    feature_weights = feature_weights × prior_weights[:, :n_features]
    bias = bias × prior_weights[:, n_features:]
```
**注意：** 此功能在 run_example.py 中从未启用（use_geological_prior=False）。

---

## ACAWLR_Voxel — 体素模型 [未在实际流程使用]

### 架构：
```
输入: (geo_grid, spatial_coords)
  │
  ├── geo_grid → GeologicalEncoder3D → geo_features (B, C_base, D, H, W)
  │
  ├── spatial_coords → SpatialWeightNetwork → spatial_weights (B, n_coeff)
  │   └── expand to 3D (B, n_coeff, D, H, W)
  │
  ├── (optional) attention_fusion(geo_features, spatial_coords)
  │
  └── concat + pred_head → logits → sigmoid → probabilities
```

### 为什么未使用？
在 v0.5.0 版本中，体素模式改用 ASPNN（networks.py 中的更完整网络），它整合了：
- AnisotropyEstimator (结构张量)
- GeologicalEncoder3D (各向异性编码)
- ASPPDecoder (金字塔解码)
- SpatialWeightNetwork (空间权重)
- GeologicalAttentionFusion (注意力融合)
- 方向约束

ACAWLR_Voxel 是较简化的早期版本，被 ASPNN 取代。

---

## ACAWLR_Hybrid — 混合模型 [从未使用]

### 设计意图：
将3D地质上下文补丁与表格特征结合：
```python
geo_context: (B, C_geo, D, H, W)  # 局部3D地质补丁
x_features:  (B, n_tabular)       # 表格特征
spatial_coords: (B, 3)            # 空间坐标

# 地质编码
geo_encoded = geo_context(geo_patch) → (B, C_geo) 经过AnisotropicConv3d+AvgPool3d

# 空间权重
weights = spatial_weight_net(spatial_coords)

# 融合
tabular_logit = Σ(w_k × x_k) + b
fused = concat(geo_encoded, tabular_logit)
output = fusion(fused) → sigmoid
```

**为什么从未使用？** run_example.py 只用 Tabular 和 ASPNN 体素模式，混合模式未在管道中实现。

---

## make_acawlr() — 模型工厂

```python
def make_acawlr(model_type='tabular', **kwargs):
    if model_type == 'voxel':      return ACAWLR_Voxel(**kwargs)
    elif model_type == 'tabular':  return ACAWLR_Tabular(**kwargs)
    elif model_type == 'hybrid':   return ACAWLR_Hybrid(**kwargs)
    elif model_type == 'aspnn':    return ASPNN(**kwargs)
```

**调用状态：** 仅作为内部工厂函数，外部代码直接使用 `ACAWLR_Tabular(...)`。
