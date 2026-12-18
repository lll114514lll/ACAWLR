#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR：各向异性卷积注意力加权逻辑回归

一种受地质约束的数据驱动矿产潜力绘图模型。

核心机制：
- 深度可分离各向异性3D卷积 (depthwise separable) 用于方向性地质特征
- 结构张量构造量化 (替代特征值分解) 用于各向异性估计
- 3D邻域卷积 + 双向交叉注意力 用于空间-地质特征融合
- 空间权重网络 (GNNWR) 用于位置特定回归

支持两种数据模式：
1. 体素模式：3D地质网格输入
2. 表格模式：带空间坐标的点状特征输入
"""

import numpy as np
import torch
import torch.nn as nn

from .networks import (
    AnisotropicConv3d,
    BottleneckAnisotropic3d,
    SpatialWeightNetwork,
    GeologicalEncoder3D,
    GeologicalAttentionFusion,
    ASPNN,
)


# ==============================================================================
# Voxel-based ACAWLR (3D geological grid input)
# ==============================================================================

class ACAWLR_Voxel(nn.Module):
    """
基于体素的ACAWLR用于矿产预测映射。

接受一个三维地质特征网格，并预测每个体素位置的潜在概率。

架构：
1. GeologicalEncoder3D：从三维网格中提取各向异性特征
2. SpatialWeightNetwork：空间可变的系数权重
3. Logistic输出：每个体素的矿化概率

参数
----------
geo_channels: 整数
输入体素网格中的地质特征通道数
base_channels: 整数
编码器的基础通道数
n_levels: 整数
编码器/解码器的层数
n_coefficients: 整数
回归系数的数量
spatial_dim: 整数
空间坐标维度（2或3）
use_attention_fusion: 布尔值
是否使用基于注意力的地质和空间特征融合
    """

    def __init__(self, geo_channels, base_channels=8, n_levels=3,
                 n_coefficients=8, spatial_dim=3, use_attention_fusion=True):
        super(ACAWLR_Voxel, self).__init__()
        self.geo_channels = geo_channels
        self.n_coefficients = n_coefficients
        self.spatial_dim = spatial_dim
        self.use_attention_fusion = use_attention_fusion

        # Geological feature encoder with anisotropic convolutions
        self.geo_encoder = GeologicalEncoder3D(
            in_channels=geo_channels,
            base_channels=base_channels,
            n_levels=n_levels,
            kernel_scales=(3, 5, 7)
        )

        # Spatial weight network
        self.spatial_weight_net = SpatialWeightNetwork(
            spatial_dim=spatial_dim,
            n_coefficients=n_coefficients,
            drop_out=0.2,
            activate_func=nn.PReLU(init=0.1),
            batch_norm=True
        )

        # Attention fusion (optional)
        if use_attention_fusion:
            self.attention_fusion = GeologicalAttentionFusion(
                geo_channels=base_channels,
                spatial_dim=6,
                hidden_dim=64
            )

        # Final prediction head
        self.pred_head = nn.Sequential(
            nn.Conv3d(base_channels + n_coefficients, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 1, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.xavier_uniform_(m.weight.data)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight.data, a=0, mode='fan_in')
                if m.bias is not None:
                    m.bias.data.fill_(0)

    def forward(self, geo_grid, spatial_coords=None, return_logits=False):
        """
参数：
geo_grid: (B, C_geo, D, H, W) 三维地质特征网格
spatial_coords: (B, spatial_dim) 或 None；如果为 None，则使用网格中心
return_logits: 如果为 True，则返回原始 logits 而不是概率

返回：
prospectivity: (B, 1, D, H, W) 每个体素的矿产勘探概率
        """
        B, _, D, H, W = geo_grid.shape

        # Extract geological features with anisotropic convolutions
        geo_features = self.geo_encoder(geo_grid)  # (B, C_base, D, H, W)

        # Spatial weight computation
        if spatial_coords is None:
            # Use normalized grid center coordinates as default
            spatial_coords = geo_grid.new_zeros(B, self.spatial_dim)

        spatial_weights = self.spatial_weight_net(spatial_coords)  # (B, n_coef)

        # Expand spatial weights to 3D
        spatial_weights_3d = spatial_weights.view(B, self.n_coefficients, 1, 1, 1)
        spatial_weights_3d = spatial_weights_3d.expand(-1, -1, D, H, W)

        # Optional attention fusion
        if self.use_attention_fusion:
            fused = self.attention_fusion(geo_features, spatial_coords)
            geo_features = geo_features * fused

        # Concatenate geological features with spatial weights
        combined = torch.cat([geo_features, spatial_weights_3d], dim=1)

        # Predict prospectivity
        logits = self.pred_head(combined)  # (B, 1, D, H, W)

        if return_logits:
            return logits
        return torch.sigmoid(logits)


# ==============================================================================
# Tabular/Poin-based ACAWLR (tabular feature input, like GNNWR)
# ==============================================================================

class ACAWLR_Tabular(nn.Module):
    """
 用于矿产潜力制图的表格/点基ACAWLR。

适用于每个样本都是带地质特征的点位置的数据集
（例如钻孔、地球化学样品、已知矿产出现点）。

架构：
1. 空间权重网络（SpatialWeightNetwork）：学习每个特征的空间变化权重
2. 加权逻辑回归 / 加权厚度回归：y = sum(w_i(x,y,z) * x_i) + b

参数
----------
n_features: int
地质特征变量的数量（自变量）
spatial_dim: int
空间坐标维度（2或3）
dense_layers: list of int 或 None
空间权重网络的隐藏层大小
drop_out: float
Dropout比例
use_geological_prior: bool
是否将地质约束作为先验权重纳入
mode: str
'bin' 输出概率 [0,1]; 'thickness' 直接输出米 (无 sigmoid)
    """

    def __init__(self, n_features, spatial_dim=3, dense_layers=None,
                 drop_out=0.2, use_geological_prior=False, mode='binary'):
        super(ACAWLR_Tabular, self).__init__()
        if mode not in ('binary', 'thickness'):
            raise ValueError(
                f"Unsupported ACAWLR_Tabular mode: {mode!r}; "
                "expected 'binary' or 'thickness'")
        self.n_features = n_features
        self.spatial_dim = spatial_dim
        self.use_geological_prior = use_geological_prior
        self.mode = mode

        # Spatial weight network: maps spatial coords -> feature weights + bias
        self.spatial_weight_net = SpatialWeightNetwork(
            spatial_dim=spatial_dim,
            n_coefficients=n_features + 1,  # +1 for bias/intercept
            dense_layers=dense_layers,
            drop_out=drop_out,
            activate_func=nn.PReLU(init=0.1),
            batch_norm=True
        )

        # Geological prior encoder (optional)
        if use_geological_prior:
            self.prior_encoder = nn.Sequential(
                nn.Linear(n_features, 32),
                nn.ReLU(inplace=True),
                nn.Linear(32, n_features + 1),
                nn.Sigmoid()
            )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight.data, a=0, mode='fan_in')
                if m.bias is not None:
                    m.bias.data.fill_(0)

    def forward(self, x_features, spatial_coords, return_logits=False):
        """
参数：
x_features: (B, n_features) 地质特征值
spatial_coords: (B, spatial_dim) 空间坐标
return_logits: 如果为 True，则返回原始 logits

返回：
y_pred: (B, 1) 预测的勘探潜力概率
        """
        # Compute spatially-varying weights
        weights = self.spatial_weight_net(spatial_coords)  # (B, n_features + 1)

        # Split into feature weights and bias
        feature_weights = weights[:, :self.n_features]  # (B, n_features)
        bias = weights[:, self.n_features:self.n_features + 1]  # (B, 1)

        # Geological prior modulation (optional)
        if self.use_geological_prior:
            prior_weights = self.prior_encoder(x_features)  # (B, n_features + 1)
            feature_weights = feature_weights * prior_weights[:, :self.n_features]
            bias = bias * prior_weights[:, self.n_features:]

        # Weighted regression
        logits = (x_features * feature_weights).sum(dim=1, keepdim=True) + bias

        if return_logits:
            return logits
        if self.mode == 'thickness':
            return logits  # 直接输出厚度 (米), 无 sigmoid
        return torch.sigmoid(logits)  # 概率 [0, 1]


# ==============================================================================
# 混合型 ACAWLR（结合基于体素的地质特征与表格数据）
# ==============================================================================

class ACAWLR_Hybrid(nn.Module):
    """
 混合 ACAWLR，将 3D 地质上下文与基于点的特征结合。 

对于每个样本点，使用各向异性卷积提取局部 3D 地质上下文，然后与点特征融合以进行潜力预测。

参数
----------
geo_channels: int
3D 地质网格中的通道数
n_tabular_features: int
每个样本点的表格特征数量
base_channels: int
地质编码器的基础通道数
hidden_dim: int
融合层的隐藏维度
    """

    def __init__(self, geo_channels, n_tabular_features,
                 base_channels=8, hidden_dim=64):
        super(ACAWLR_Hybrid, self).__init__()
        self.n_tabular_features = n_tabular_features
        self.hidden_dim = hidden_dim

        # Lightweight geological context encoder
        self.geo_context = nn.Sequential(
            AnisotropicConv3d(geo_channels, kernel=(3, 5, 7), dilation=(1, 1, 1)),
            BottleneckAnisotropic3d(geo_channels, geo_channels // 2, geo_channels,
                                    kernel=(3, 5, 7)),
            nn.AdaptiveAvgPool3d(1),
        )

        # Spatial weight network for tabular features
        self.spatial_weight_net = SpatialWeightNetwork(
            spatial_dim=3,
            n_coefficients=n_tabular_features + 1,
            drop_out=0.2,
            activate_func=nn.PReLU(init=0.1),
            batch_norm=True
        )

        # Fusion network
        self.fusion = nn.Sequential(
            nn.Linear(geo_channels + 1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.fill_(0)

    def forward(self, geo_grid, x_features, spatial_coords, return_logits=False):
        """
参数：
geo_grid: (B, C_geo, D, H, W) 局部三维地质上下文
x_features: (B, n_tabular) 表格地质特征
spatial_coords: (B, 3) 空间坐标

返回：
y_pred: (B, 1) 勘探潜力概率
        """
        # Geological context encoding
        geo_encoded = self.geo_context(geo_grid)  # (B, C_geo, D, H, W)
        geo_encoded = geo_encoded.flatten(1)  # (B, C_geo) — robust to arbitrary spatial dims

        # Spatial weights for tabular features
        weights = self.spatial_weight_net(spatial_coords)  # (B, n_features + 1)
        feature_weights = weights[:, :self.n_tabular_features]
        bias = weights[:, self.n_tabular_features:]

        # Weighted tabular prediction
        tabular_logit = (x_features * feature_weights).sum(dim=1, keepdim=True) + bias

        # Fuse geological context with tabular prediction
        fused = torch.cat([geo_encoded, tabular_logit], dim=1)
        logits = self.fusion(fused)

        if return_logits:
            return logits
        return torch.sigmoid(logits)


# ==============================================================================
# Geological Attention Gate (v0.9.1) — per-point feature attention
# ==============================================================================

class GeologicalAttentionGate(nn.Module):
    """
    Per-point geological attention gate for feature weight modulation.

    Inspired by ASPNN's GeologicalAttentionFusion but adapted for
    point-level operation: takes feature values, anisotropy encoding,
    and ASPNN prospect prior, produces per-feature attention weights
    that modulate the GNNWR's spatially-varying regression coefficients.

    This allows the model to learn which features matter most at
    each location based on local geological structure (anisotropy).

    Parameters
    ----------
    n_features : int
        Number of tabular feature columns.
    aniso_feat_dim : int
        Anisotropy feature dimension from ASPNN (default 8).
    hidden_dim : int
        Hidden dimension for the attention MLP.
    """

    def __init__(self, n_features, aniso_feat_dim=8, hidden_dim=32):
        super(GeologicalAttentionGate, self).__init__()
        self.n_features = n_features
        # Input: feature_values + aniso_encoding + prospect
        in_dim = n_features + aniso_feat_dim + 1
        self.attn_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, n_features),
            nn.Sigmoid(),  # per-feature attention in [0, 1]
        )

    def forward(self, x_features, aniso_encoding, aspnn_prospect):
        """
        Parameters
        ----------
        x_features : (B, n_features)
            Tabular feature values.
        aniso_encoding : (B, aniso_feat_dim)
            ASPNN anisotropy feature embedding per point.
        aspnn_prospect : (B, 1)
            ASPNN prospect value at this point [0, 1].

        Returns
        -------
        attention_weights : (B, n_features) in [0, 1]
        """
        combined = torch.cat([x_features, aniso_encoding, aspnn_prospect], dim=1)
        return self.attn_net(combined)


# ==============================================================================
# GeologicalGNNWR (v0.9.1) — Anisotropy-aware GNNWR
# ==============================================================================

class GeologicalGNNWR(nn.Module):
    """
    Geologically-informed GNNWR with explicit prior-logit residual fusion.

    The new API separates interpretable raw features, spatial weight
    conditions, and an optional OOF probability prior.  The old
    ``(x_features, spatial_coords, aniso_encoding, aspnn_prospect=...)`` call
    remains supported as a legacy adapter.
    """

    def __init__(self, n_features, spatial_dim=3, aniso_feat_dim=8,
                 dense_layers=None, drop_out=0.2, mode='binary',
                 anchor_init=0.1, n_priors=1):
        super(GeologicalGNNWR, self).__init__()
        if mode not in ('binary', 'thickness'):
            raise ValueError(
                f"Unsupported GeologicalGNNWR mode: {mode!r}; "
                "expected 'binary' or 'thickness'")
        self.n_features = n_features
        self.spatial_dim = spatial_dim
        self.aniso_feat_dim = int(aniso_feat_dim)
        self.condition_dim = int(spatial_dim) + self.aniso_feat_dim
        self.n_priors = int(n_priors)
        if self.n_priors < 0:
            raise ValueError('n_priors must be non-negative')
        self.mode = mode
        self.fusion_contract_version = 'prior_logit_residual_v1'

        self.spatial_weight_net = SpatialWeightNetwork(
            spatial_dim=self.condition_dim,
            n_coefficients=n_features + 1,
            dense_layers=dense_layers,
            drop_out=drop_out,
            activate_func=nn.PReLU(init=0.1),
            batch_norm=True,
        )

        # Kept for legacy checkpoint compatibility, but no longer used by the
        # explicit prior API.  A probability prior must not also modulate raw
        # feature attention.
        self.geo_attention_gate = GeologicalAttentionGate(
            n_features=n_features,
            aniso_feat_dim=max(self.aniso_feat_dim, 1),
            hidden_dim=max(32, n_features),
        )

        # Legacy parameter retained so old state dicts remain structurally
        # readable.  It is exposed by effective_anchor_scale() only.
        anchor_effective = max(float(anchor_init), 1e-8)
        anchor_raw = float(np.log(np.expm1(anchor_effective)))
        self.anchor_scale = nn.Parameter(
            torch.tensor(anchor_raw, dtype=torch.float32), requires_grad=False)
        self.anchor_parameterization_version = 'effective_softplus_v2'

        # Dual/multi-prior fusion uses a global convex combination in logit
        # space.  Single-prior and baseline arms do not consult this parameter.
        self.prior_mix_logits = nn.Parameter(
            torch.zeros(max(self.n_priors, 1), dtype=torch.float32))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight.data, a=0, mode='fan_in')
                if m.bias is not None:
                    m.bias.data.fill_(0)

    def effective_anchor_scale(self):
        """Return the effective non-negative ASPNN anchor coefficient."""
        return torch.nn.functional.softplus(self.anchor_scale)

    def forward(self, x_features, spatial_coords, aniso_encoding=None,
                aspnn_prospect=None, return_logits=False,
                prior_probability=None, prior_available=None,
                weight_conditions=None, return_components=False):
        """Predict with a spatially varying residual and optional prior logit.

        New callers should provide ``weight_conditions`` and an optional
        ``prior_probability``.  The legacy positional ``aniso_encoding`` and
        ``aspnn_prospect`` arguments are converted to the same explicit
        condition/prior contract without applying the old probability-as-bias
        formula.
        """
        B = x_features.size(0)
        if weight_conditions is None:
            if spatial_coords is None:
                raise ValueError('spatial_coords or weight_conditions is required')
            if aniso_encoding is None:
                aniso_encoding = x_features.new_zeros(B, self.aniso_feat_dim)
            weight_conditions = torch.cat([spatial_coords, aniso_encoding], dim=1)
        if weight_conditions.ndim != 2 or weight_conditions.size(1) != self.condition_dim:
            raise ValueError(
                f'weight_conditions must have shape (B,{self.condition_dim}), '
                f'got {tuple(weight_conditions.shape)}')

        raw_weights = self.spatial_weight_net(weight_conditions)
        coefficients = raw_weights[:, :self.n_features]
        residual = (x_features * coefficients).sum(dim=1, keepdim=True)
        residual = residual + raw_weights[:, self.n_features:self.n_features + 1]

        if prior_probability is None and aspnn_prospect is not None:
            prior_probability = aspnn_prospect
        if prior_probability is None:
            prior_logit = x_features.new_zeros(B, 1)
            prior_weights = None
        else:
            prior = torch.as_tensor(prior_probability, dtype=x_features.dtype,
                                    device=x_features.device)
            if prior.ndim == 1:
                prior = prior.unsqueeze(1)
            if prior.ndim != 2 or prior.size(0) != B:
                raise ValueError(f'prior_probability must have shape (B,K), got {tuple(prior.shape)}')
            if self.n_priors == 0 and prior.size(1) > 0:
                raise ValueError(
                    'model n_priors=0 does not accept prior_probability columns')
            if self.n_priors not in (0, prior.size(1)):
                raise ValueError(f'model n_priors={self.n_priors}, received {prior.size(1)}')
            if prior.size(1) == 0:
                prior_logit = x_features.new_zeros(B, 1)
                prior_weights = None
            else:
                if prior_available is not None:
                    available = torch.as_tensor(prior_available, dtype=torch.bool,
                                                 device=x_features.device)
                    if available.ndim == 1:
                        available = available.unsqueeze(1)
                    if available.shape != prior.shape:
                        raise ValueError('prior_available must match prior_probability')
                    # Missing priors contribute no logit, never an artificial
                    # low-probability observation.
                    prior = torch.where(available, prior, torch.full_like(prior, 0.5))
                prior_logits = torch.logit(prior.clamp(1e-6, 1 - 1e-6))
                if prior.size(1) == 1:
                    prior_logit = prior_logits
                    prior_weights = prior.new_ones(1, 1)
                else:
                    prior_weights = torch.softmax(self.prior_mix_logits[:prior.size(1)], dim=0)
                    if prior_available is not None:
                        row_weights = prior_weights.view(1, -1) * available.to(prior.dtype)
                        row_weights = row_weights / row_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
                        prior_logit = (prior_logits * row_weights).sum(dim=1, keepdim=True)
                        prior_weights = row_weights
                    else:
                        prior_logit = (prior_logits * prior_weights.view(1, -1)).sum(dim=1, keepdim=True)

        logits = prior_logit + residual
        if return_components:
            components = {
                'coefficients': coefficients,
                'residual_logit': residual,
                'prior_logit': prior_logit,
                'final_logit': logits,
                'prior_weights': prior_weights,
                'fusion_contract_version': self.fusion_contract_version,
            }
        else:
            components = None

        if return_logits:
            output = logits
        elif self.mode == 'thickness':
            output = logits
        else:
            output = torch.sigmoid(logits)
        return (output, components) if return_components else output


# ==============================================================================
# SpatialFieldRefiner (v0.9.2) — ASPNN 2D field post-processor
# ==============================================================================

class SpatialFieldRefiner(nn.Module):
    """
    Post-ASPNN 2D spatial field refiner using GNNWR.

    Stage 2 of the two-stage architecture:
      1. ASPNN generates 2D fields (prospect + lithology proportions + redox)
      2. SpatialFieldRefiner learns spatially-varying corrections

    The model takes ASPNN 2D field values at each (x, y) location plus
    spatial coordinates, and predicts a residual correction in logit space.
    The final output is: sigmoid(logit(ASPNN_prospect) + residual).

    Architecture:
      SpatialWeightNetwork(x, y) → n_fields weights + bias
      residual = Σ w_i(x,y) · field_i + b(x,y)
      output = sigmoid(logit(aspnn_prospect) + scale · residual)

    Parameters
    ----------
    n_aspnn_fields : int
        Number of ASPNN 2D field channels. Default 5:
        [prospect, lith_mudstone, lith_siltstone, lith_sandstone, redox].
        The first channel MUST be the ASPNN prospect probability.
    spatial_dim : int
        Spatial coordinate dimension (default 2: x, y).
    dense_layers : list of int or None
        Hidden layer sizes for SpatialWeightNetwork.
    drop_out : float
        Dropout rate for SpatialWeightNetwork.
    """

    def __init__(self, n_aspnn_fields=5, spatial_dim=2,
                 dense_layers=None, drop_out=0.2):
        super(SpatialFieldRefiner, self).__init__()
        self.n_aspnn_fields = n_aspnn_fields
        self.spatial_dim = spatial_dim

        if dense_layers is None:
            dense_layers = [16, 8]  # Small network for smooth spatial corrections

        self.spatial_weight_net = SpatialWeightNetwork(
            spatial_dim=spatial_dim,
            n_coefficients=n_aspnn_fields + 1,  # +1 for bias
            dense_layers=dense_layers,
            drop_out=drop_out,
            activate_func=nn.PReLU(init=0.1),
            batch_norm=True,
        )

        # Learned scaling for residual contribution
        # Starts small so early training stays close to ASPNN output
        self.residual_scale = nn.Parameter(torch.tensor(0.5))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight.data, a=0, mode='fan_in')
                if m.bias is not None:
                    m.bias.data.fill_(0)

    def forward(self, aspnn_fields, spatial_coords, return_logits=False):
        """
        Parameters
        ----------
        aspnn_fields : (B, n_aspnn_fields)
            ASPNN 2D field values per point. First column = prospect [0,1].
        spatial_coords : (B, spatial_dim)
            Normalized spatial coordinates (x, y) in [0, 1].

        Returns
        -------
        refined_prospect : (B, 1) refined probability in [0, 1]
        """
        B = aspnn_fields.size(0)

        # Spatial weights: w_i(x,y) for each field + bias b(x,y)
        weights = self.spatial_weight_net(spatial_coords)  # (B, n_fields+1)
        field_weights = weights[:, :self.n_aspnn_fields]    # (B, n_fields)
        bias = weights[:, self.n_aspnn_fields:]              # (B, 1)

        # Residual correction
        residual = (aspnn_fields * field_weights).sum(dim=1, keepdim=True) + bias

        # ASPNN prospect is the first field channel
        aspnn_prospect = aspnn_fields[:, 0:1]

        # Convert probability to logit for clean additive combination
        eps = 1e-6
        aspnn_logit = torch.logit(aspnn_prospect.clamp(eps, 1 - eps))

        refined_logit = aspnn_logit + self.residual_scale * residual

        if return_logits:
            return refined_logit
        return torch.sigmoid(refined_logit)


# ==============================================================================
# Model factory
# ==============================================================================

def make_acawlr(model_type='tabular', **kwargs):
    """
创建一个 ACAWLR 模型实例。

参数:
model_type: 'voxel'、'tabular'、'hybrid'、'aspnn' 或 'geological_gnnwr'
**kwargs: 模型特定参数

返回:
ACAWLR 模型实例
    """
    if model_type == 'voxel':
        return ACAWLR_Voxel(**kwargs)
    elif model_type == 'tabular':
        return ACAWLR_Tabular(**kwargs)
    elif model_type == 'hybrid':
        return ACAWLR_Hybrid(**kwargs)
    if model_type == 'aspnn':
        return ASPNN(**kwargs)
    elif model_type == 'anisotropic_voxel_3d':
        return ASPNN(**kwargs)
    elif model_type == 'geological_gnnwr':
        return GeologicalGNNWR(**kwargs)
    elif model_type == 'spatial_refiner':
        return SpatialFieldRefiner(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}. "
                         f"Choose from 'voxel', 'tabular', 'hybrid', 'aspnn', "
                         f"'geological_gnnwr', 'spatial_refiner'.")
