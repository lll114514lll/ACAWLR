# networks.py — 网络组件详细解释

## ⚠ 调用状态

**被 models.py 和 voxel_prediction.py 调用** — 核心网络架构

### 被调用的组件：
| 组件 | 调用者 | 状态 |
|------|--------|------|
| `SpatialWeightNetwork` | models.py, voxel_prediction | **核心** |
| `GeologicalEncoder3D` | models.py (ACAWLR_Voxel), ASPNN | **核心** |
| `GeologicalAttentionFusion` | ACAWLR_Voxel, ASPNN | **核心** |
| `AnisotropyEstimator` | ASPNN | **核心** |
| `AnisotropyConditionedConv3d` | ASPPDecoder | **核心** |
| `BottleneckAnisotropyConditioned3d` | ASPPDecoder | **核心** |
| `ASPPDecoder` | ASPNN | **核心** |
| `ASP NN` | voxel_prediction | **核心** |
| `AnisotropicConv3d` | GeologicalEncoder3D, Hybrid | **核心** |
| `BottleneckAnisotropic3d` | GeologicalEncoder3D, Hybrid | **核心** |
| `LinearLayer` | SpatialWeightNetwork | 内部使用 |

### 未被外部调用的组件：
- `LinearLayer` — 仅被 SpatialWeightNetwork 内部使用

---

## ★核心★ AnisotropicConv3d — 各向异性3D卷积

### 核心原理：方向分解卷积

将标准3D卷积分解为沿三个轴（X/Y/Z）的1D式卷积，每个轴有独立的可学习注意力权重：

```python
# 多尺度核: kernel=(3,5,7) → 三个尺度的卷积
# 对每个尺度:
#   X轴: Conv(kernel=1×1×k)  → 沿水平方向
#   Y轴: Conv(kernel=1×k×1)  → 沿高度方向
#   Z轴: Conv(kernel=k×1×1)  → 沿深度方向

# 注意力: 可学习的 softmax 权重 → 哪个轴+哪个尺度最重要
mx = conv_mx(x)  # (B, 3×n, D, H, W) — 对3个轴×n个尺度的注意力
mx = softmax(mx)  # 在(轴,尺度)维度上归一化
```

### Depthwise Separable:
```python
# 每个轴的卷积分解为两步:
# 1. depthwise: groups=channel, 每个通道独立卷积
nn.Conv3d(channel, channel, (1,1,k), groups=channel)  # 无跨通道混合
# 2. pointwise: 1×1×1卷积
nn.Conv3d(channel, channel, 1)  # 跨通道混合
```
**参数效率：** depthwise + pointwise 参数量远小于标准3D卷积。

### 方向顺序：
```python
# X → Y → Z: 顺序执行，前一步输出是后一步输入
y_x = Σ attention_x[i] × Conv_x[i](input)
y_y = Σ attention_y[i] × Conv_y[i](y_x)
y_z = Σ attention_z[i] × Conv_z[i](y_y)
output = ReLU(y_z + input)  # 残差连接
```

---

## ★核心★ SpatialWeightNetwork — GNNWR空间权重

### 输入/输出：
```python
输入: spatial_coords (B, 3) — (x, y, z) 空间坐标
输出: weights (B, n_coefficients) — 空间变化的回归权重
```

### 默认层结构：
```python
# 自动确定隐藏层: 2的幂次
# 从 2^floor(log2(spatial_dim)) 开始，递减到 > n_coefficients
# 例: spatial_dim=3 → 2^1=2 < n_coefficients → 用 [max(3*2, 8)] = [8]

# v0.5.0 显式设置: dense_layers=[8, 4]
```

### 每层结构：
```python
LinearLayer(insize, outsize, drop_out, activate_func, batch_norm):
    nn.Linear → LayerNorm(batch_norm=True时) → PReLU激活 → Dropout
```

**为什么用LayerNorm而非BatchNorm？**
```python
# self.batch_norm = nn.LayerNorm(outsize) if batch_norm else nn.Identity()
# 注释: "Use LayerNorm instead of BatchNorm to support batch_size=1 during training"
# 体素训练时batch_size可能为1，BatchNorm在bs=1时无意义
```

---

## GeologicalEncoder3D — 地质特征编码器

### 架构：U-Net 风格编码-解码

```python
stem: Conv3d(in_channels → base_channels) + BatchNorm + ReLU

每个level (共n_levels层):
    encoder: 2× BottleneckAnisotropic3d (各向异性瓶颈卷积)
    downsample: Conv3d(stride=2) → 通道翻倍, 空间减半

解码 (对称):
    upsample: ConvTranspose3d(stride=2) → 通道减半, 空间翻倍
    decoder: 2× BottleneckAnisotropic3d (含skip connection)
```

### 尺寸变化示例 (n_levels=3):
```
Level 0: C=8  × D×H×W
Level 1: C=16 × D/2×H/2×W/2  (下采样)
Level 2: C=32 × D/4×H/4×W/4
恢复:    C=8  × D×H×W        (上采样+skip)
```

---

## ★核心★ GeologicalAttentionFusion — 注意力融合 (v0.5.0)

### 空间要素网格 (6通道, v0.5.0移除断层通道):
```
通道0-2: 位置坐标场 (x, y, z) — 归一化到 [-1, 1]
通道3:   深度场 — Z方向位置
通道4:   矿段指示场 — ore_extractor 提取
通道5:   局部特征场 — local_extractor 提取
```

### 矿段/局部特征提取器结构：
```python
_make_extractor():
    AvgPool3d(2)           # 下采样
    Conv3d(C → hidden, 3)  # 3×3×3卷积
    BatchNorm + ReLU
    Conv3d(hidden → 1, 1) # 1×1→标量
    Sigmoid()              # [0,1] 概率
    Upsample(×2)           # 恢复尺寸
```

### 双向交叉注意力：
```python
# Geo→Spatial: 地质特征查询, 空间特征回答
Qg = Query(geo_features)
Ks = Key(spatial_grid)
Vs = Value(spatial_grid)
g2s = local_cross_attn(Qg, Ks, Vs)

# Spatial→Geo: 空间特征查询, 地质特征回答
Qs = Query(spatial_grid)
Kg = Key(geo_features)
Vg = Value(geo_features)
s2g = local_cross_attn(Qs, Kg, Vg)

# 融合: 通道注意力 + cat([g2s, s2g, geo_weighted])
ch_attn = channel_attention(geo_features)  # SE-like通道注意力
fused = fusion(concat([g2s, s2g, geo_features × ch_attn]))
```

### 方向约束编码器 (v0.5.0新增)：
```python
direction_encoder: Linear(3→16) → ReLU → Linear(16→hidden_dim) → Tanh
# 输入: (dx, dy, dz) 方向向量
# 输出: [-1, 1] 偏置，正值增强该方向注意力/负值抑制
```

---

## AnisotropyEstimator — 结构张量各向异性估计

### 核心创新：替代特征值分解

**不使用 `torch.linalg.eigvalsh`**，改用张量不变量（迹、Frobenius范数）直接量化各向异性。

### 算法步骤：

1. **梯度提取 (前向差分):**
```python
dx = x[:,:,:,:,1:] - x[:,:,:,:,:-1]  # X方向梯度
dy = x[:,:,:,1:,:] - x[:,:,:,:-1,:]  # Y方向梯度
dz = x[:,:,1:,:,:] - x[:,:,:-1,:,:]  # Z方向梯度
```

2. **加权结构张量 (WPCA风格):**
```python
# 特征权重: 可学习的通道注意力
w = feature_weight(x)  # sigmoid, (B, C, D, H, W)
w = w ** xi  # 权重增强 (xi=0.5)

# 结构张量分量
T = [[dx²,   dx*dy, dx*dz],
     [dy*dx, dy²,   dy*dz],
     [dz*dx, dz*dy, dz²]]

# 局部平滑 (AvgPool3d)
```

3. **张量不变量分析 (替代eig):**
```python
trace = t_xx + t_yy + t_zz
frob_sq = Σ(所有分量平方)

# 分数各向异性近似
anisotropy = 1 - trace² / (3 × frob_sq)
# 值域 [0,1]: 0=各向同性, 1=完全各向异性

# 迹归一化分量 (保持方向信息, 消除尺度影响)
structure_feat = [t_xx/trace, t_yy/trace, ...]
```

---

## ASPNN — 各向异性空间金字塔神经网络

### 完整架构 (5步骤)：

```
输入: geo_grid (B, C, D, H, W)
  │
  ├── 1. AnisotropyEstimator → aniso_mag, struct_feat, direction_bias, aniso_feat
  │     └── direction_bias: (B, 3, D, H, W) 方向偏置
  │
  ├── 2. GeologicalEncoder3D → geo_feat (B, C_base, D, H, W)
  │     └── U-Net各向异性编码-解码
  │
  ├── 3. ASPPDecoder(geo_feat, direction_bias) → decoded (B, C_base, D, H, W)
  │     └── 多尺度膨胀卷积 (dilations=1,6,12,18)
  │
  ├── 4. SpatialWeightNetwork(spatial_coords) → spatial_weights
  │     └── 展开为3D: (B, n_coeff+1, D, H, W)
  │
  ├── 5. (可选) GeologicalAttentionFusion → 空间-地质注意力融合
  │
  └── 6. pred_head: concat[decoded, aniso_feat, spatial_3d]
       → 3层Conv3d → (B, 1, D, H, W) → sigmoid 概率体
```

### 梯度检查点 (节省显存):
```python
if self.use_checkpoint and self.training:
    fused = torch.utils.checkpoint.checkpoint(
        self.attention_fusion, decoded, spatial_coords,
        ...,
        use_reentrant=False)
```
- 仅训练时启用（推理时不检查点）
- 用计算换显存：不保存中间激活值，反向时重新计算

---

## ASPPDecoder — 金字塔解码器

### 多尺度膨胀分支:
```python
dilations = (1, 6, 12, 18)  # 4个不同感受野

for d in dilations:
    branch[d] = BottleneckAnisotropyConditioned3d(dilation=d)
    # 小膨胀→小感受野→局部细节
    # 大膨胀→大感受野→全局结构
```

### 全局池化分支:
```python
AdaptiveAvgPool3d(1) → Conv(1×1×1) → 上采样到原尺寸
```

### 融合:
```python
concat([input, branch1, branch2, branch3, branch4, global])
→ Conv(1×1×1) → output
```

---

## ⚠ 模型参数量级

| 组件 | 参数量级 |
|------|----------|
| AnisotropicConv3d | ~3k per channel |
| SpatialWeightNetwork | ~100~500 (取决于隐藏层) |
| GeologicalEncoder3D (base=6) | ~50k |
| GeologicalAttentionFusion | ~200k |
| AnisotropyEstimator | ~1k |
| ASPNN (base=6, n_levels=2) | ~300k |
