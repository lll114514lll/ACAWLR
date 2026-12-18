#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 网络组件
结合深度可分离各向异性卷积、结构张量构造量化和双向交叉注意力机制
用于地质约束的矿产潜力映射。

核心组件：
- AnisotropicConv3d：深度可分离方向性3D卷积 (depthwise + pointwise)
- AnisotropyEstimator：加权结构张量构造量化 (替代WPCA特征值分解)
- GeologicalAttentionFusion：3D邻域卷积 + 双向交叉注意力融合
- AnisotropyConditionedConv3d：受结构张量先验约束的各向异性卷积
- SpatialWeightNetwork：学习空间变化的回归权重 (GNNWR)
- GeologicalEncoder3D：多尺度地质特征编码器
- ASPPDecoder：多尺度各向异性空间金字塔解码器
- ASPNN：各向异性空间金字塔神经网络
"""

import math
import torch
import torch.nn as nn
from torch.nn import functional as F
import torch.utils.checkpoint


# ==============================================================================
# Anisotropic Convolution Blocks (adapted from SSC/AICNet)
# ==============================================================================

class AnisotropicConv3d(nn.Module):
    """
各向异性 3D 卷积，将 3D 卷积分解为沿三个方向的一维类卷积（x、y、z 轴），并配有可学习的 softmax 注意力权重。

这对地质数据非常关键，因为地质结构（断层、地层、褶皱）表现出强烈的方向性各向异性。

参数
----------
channel: int
输入/输出通道数
kernel: 3 个整数的元组
沿每个轴的多尺度卷积的卷积核尺寸
dilation: 3 个整数的元组
多尺度分支的膨胀率
residual: bool
是否使用残差连接
    """
    def __init__(self, channel, kernel=(3, 5, 7), dilation=(1, 1, 1), residual=True):
        super(AnisotropicConv3d, self).__init__()
        self.channel = channel
        self.residual = residual
        self.n = len(kernel)

        # Attention mechanism: learns importance of each axis at each scale
        self.conv_mx = nn.Conv3d(channel, 3 * self.n, (1, 1, 1),
                                 stride=1, padding=0, bias=False, dilation=1)
        self.softmax = nn.Softmax(dim=2)

        # Directional convolutions (kernel shape D,H,W → Z,Y,X) at multiple scales
        self.conv_1x1xk = nn.ModuleList()  # X-axis (W, kernel k along width)
        self.conv_1xkx1 = nn.ModuleList()  # Y-axis (H, kernel k along height)
        self.conv_kx1x1 = nn.ModuleList()  # Z-axis (D, kernel k along depth)

        for idx in range(self.n):
            k = kernel[idx]
            d = dilation[idx]
            p = k // 2 * d
            self.conv_1x1xk.append(nn.Sequential(
                nn.Conv3d(channel, channel, (1, 1, k), stride=1,
                          padding=(0, 0, p), bias=False, dilation=(1, 1, d),
                          groups=channel),
                nn.Conv3d(channel, channel, 1, bias=True)))
            self.conv_1xkx1.append(nn.Sequential(
                nn.Conv3d(channel, channel, (1, k, 1), stride=1,
                          padding=(0, p, 0), bias=False, dilation=(1, d, 1),
                          groups=channel),
                nn.Conv3d(channel, channel, 1, bias=True)))
            self.conv_kx1x1.append(nn.Sequential(
                nn.Conv3d(channel, channel, (k, 1, 1), stride=1,
                          padding=(p, 0, 0), bias=False, dilation=(d, 1, 1),
                          groups=channel),
                nn.Conv3d(channel, channel, 1, bias=True)))

    def forward(self, x):
        # Compute attention weights: which axis + which scale matters most
        mx = self.conv_mx(x)
        _bs, _tn, _d, _h, _w = mx.size()
        mx = mx.view(_bs, 3, -1, _d, _h, _w)
        mx = self.softmax(mx)

        # Expand attention to channel dimension
        mx_c = torch.unsqueeze(mx, dim=3)
        mx_c = mx_c.expand(-1, -1, -1, self.channel, -1, -1, -1)
        mx_list = torch.split(mx_c, 1, dim=2)

        # Split attention weights by axis
        mx_z_list, mx_y_list, mx_x_list = [], [], []
        for i in range(self.n):
            mx_z, mx_y, mx_x = torch.split(
                torch.squeeze(mx_list[i], dim=2), 1, dim=1)
            mx_z_list.append(torch.squeeze(mx_z, dim=1))
            mx_y_list.append(torch.squeeze(mx_y, dim=1))
            mx_x_list.append(torch.squeeze(mx_x, dim=1))

        # X-axis convolutions
        y_x = None
        for idx in range(self.n):
            y1_x = self.conv_1x1xk[idx](x)
            y1_x = F.relu(y1_x, inplace=True)
            y1_x = torch.mul(mx_x_list[idx], y1_x)
            y_x = y1_x if y_x is None else y_x + y1_x

        # Y-axis convolutions
        y_y = None
        for idx in range(self.n):
            y1_y = self.conv_1xkx1[idx](y_x)
            y1_y = F.relu(y1_y, inplace=True)
            y1_y = torch.mul(mx_y_list[idx], y1_y)
            y_y = y1_y if y_y is None else y_y + y1_y

        # Z-axis convolutions
        y_z = None
        for idx in range(self.n):
            y1_z = self.conv_kx1x1[idx](y_y)
            y1_z = F.relu(y1_z, inplace=True)
            y1_z = torch.mul(mx_z_list[idx], y1_z)
            y_z = y1_z if y_z is None else y_z + y1_z

        y = F.relu(y_z + x, inplace=True) if self.residual else F.relu(y_z, inplace=True)
        return y


class BottleneckAnisotropic3d(nn.Module):
    """
AnisotropicConv3d 的瓶颈版本，具有 1x1x1 通道缩减/扩展。
    """
    def __init__(self, c_in, c_hidden, c_out, kernel=(3, 5, 7),
                 dilation=(1, 1, 1), residual=True):
        super(BottleneckAnisotropic3d, self).__init__()
        self.residual = residual
        self.conv_in = nn.Conv3d(c_in, c_hidden, kernel_size=1, bias=False)
        self.aniso_conv = AnisotropicConv3d(
            c_hidden, kernel=kernel, dilation=dilation, residual=True)
        self.conv_out = nn.Conv3d(c_hidden, c_out, kernel_size=1, bias=False)
        # If input and output channels differ, provide a 1x1 projection
        # for the residual connection so shapes match when adding.
        if c_in != c_out:
            self.proj = nn.Conv3d(c_in, c_out, kernel_size=1, bias=False)
        else:
            self.proj = None

    def forward(self, x):
        y = self.conv_in(x)
        y = F.relu(y, inplace=True)
        y = self.aniso_conv(y)
        y = self.conv_out(y)
        if self.residual:
            if self.proj is not None:
                skip = self.proj(x)
            else:
                skip = x
            y = F.relu(y + skip, inplace=True)
        else:
            y = F.relu(y, inplace=True)
        return y


# ==============================================================================
# Spatial Weight Network (adapted from GNNWR)
# ==============================================================================

class LinearLayer(nn.Module):
    """单个密集层，可选择批量归一化、激活和丢弃。"""

    def __init__(self, insize, outsize, drop_out=0.0,
                 activate_func=None, batch_norm=False):
        super(LinearLayer, self).__init__()
        self.layer = nn.Linear(insize, outsize)
        self.drop_out = nn.Dropout(drop_out) if drop_out > 0 else nn.Identity()
        # Use LayerNorm instead of BatchNorm to support batch size = 1 during training
        self.batch_norm = nn.LayerNorm(outsize) if batch_norm else nn.Identity()
        self.activate_func = activate_func if activate_func else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.layer.weight, a=0, mode='fan_in')
        if self.layer.bias is not None:
            self.layer.bias.data.fill_(0)

    def forward(self, x):
        x = x.to(torch.float32)
        x = self.layer(x)
        x = self.batch_norm(x)
        x = self.activate_func(x)
        x = self.drop_out(x)
        return x


class SpatialWeightNetwork(nn.Module):
    """
学习用于回归系数的空间可变权重。

给定空间坐标/距离，输出一个权重向量，用于修改每个空间位置的全局回归系数。

改编自 GNNWR 的 SWNN。

参数
----------
spatial_dim: int
空间输入的维度（例如，x, y, z 坐标为 3）
n_coefficients: int
回归系数的数量（特征 + 1 用于截距）
dense_layers: list of int 或 None
隐藏层尺寸；如果为 None，则自动确定
drop_out: float
Dropout 比例
activate_func: nn.Module
激活函数
batch_norm: bool
是否使用批量归一化
    """

    def __init__(self, spatial_dim, n_coefficients, dense_layers=None,
                 drop_out=0.2, activate_func=None, batch_norm=True):
        super(SpatialWeightNetwork, self).__init__()
        self.spatial_dim = spatial_dim
        self.n_coefficients = n_coefficients

        if activate_func is None:
            activate_func = nn.PReLU(init=0.1)

        if dense_layers is None:
            dense_layers = self._default_layers(spatial_dim, n_coefficients)

        self.dense_layers = dense_layers
        layers = []
        last_size = spatial_dim

        for size in dense_layers:
            layers.append(
                LinearLayer(last_size, size, drop_out, activate_func, batch_norm))
            last_size = size

        layers.append(LinearLayer(last_size, n_coefficients))
        self.fc = nn.Sequential(*layers)

    @staticmethod
    def _default_layers(insize, outsize):
        """Build dense layer sizes for SpatialWeightNetwork.

        Guarantees at least 2 hidden layers for non-trivial spatial weight
        functions, preventing single-layer bottleneck that limits GNNWR
        capacity to learn complex spatially-varying coefficients.
        """
        layers = []
        # Start from nearest power-of-2 above insize
        size = int(math.pow(2, int(math.log2(max(insize, 4))) + 1))
        while size > max(outsize, 16):
            layers.append(size)
            size = max(size // 2, 8)
        # Ensure minimum depth: at least 2 hidden layers
        if len(layers) < 2:
            layers = [max(insize * 2, 16), max(insize, 8)]
        return layers

    def forward(self, spatial_input):
        return self.fc(spatial_input)


# ==============================================================================
# Geological Feature Encoder (3D voxel-based)
# ==============================================================================

class GeologicalEncoder3D(nn.Module):
    """
使用各向异性卷积的多尺度三维地质特征编码器。

通过一系列各向异性卷积块处理地质特征的三维体素网格（岩石类型、断层、地球化学、地球物理等），以捕捉方向性的地质结构。

参数
----------
in_channels: int
输入地质特征通道数
base_channels: int
基础通道数（在每个下采样层翻倍）
n_levels: int
下采样层数
kernel_scales: tuple
各向异性卷积的多尺度卷积核大小
    """

    def __init__(self, in_channels, base_channels=8, n_levels=3,
                 kernel_scales=(3, 5, 7)):
        super(GeologicalEncoder3D, self).__init__()
        self.n_levels = n_levels
        c = base_channels

        # Input projection
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4 if c % 4 == 0 else (2 if c % 2 == 0 else 1), c),
            nn.ReLU(inplace=True)
        )

        # Encoder levels with downsampling
        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(n_levels):
            c_in = c
            c = c * 2
            self.encoders.append(
                nn.Sequential(
                    BottleneckAnisotropic3d(c_in, max(1, c_in // 2), c_in,
                                            kernel=kernel_scales,
                                            dilation=(1, 1, 1)),
                    BottleneckAnisotropic3d(c_in, max(1, c_in // 2), c_in,
                                            kernel=kernel_scales,
                                            dilation=(1, 1, 1)),
                )
            )
            self.downsamples.append(
                nn.Sequential(
                    nn.Conv3d(c_in, c, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(4 if c % 4 == 0 else (2 if c % 2 == 0 else 1), c),
                    nn.ReLU(inplace=True)
                )
            )

        # Decoder levels with upsampling
        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for i in range(n_levels):
            c_out = c // 2
            self.upsamples.append(
                nn.Sequential(
                    nn.ConvTranspose3d(c, c_out, kernel_size=2, stride=2, bias=False),
                    nn.GroupNorm(4 if c_out % 4 == 0 else (2 if c_out % 2 == 0 else 1), c_out),
                    nn.ReLU(inplace=True)
                )
            )
            self.decoders.append(
                nn.Sequential(
                    BottleneckAnisotropic3d(c, max(1, c_out // 2), c_out,
                                            kernel=kernel_scales,
                                            dilation=(1, 1, 1)),
                    BottleneckAnisotropic3d(c_out, max(1, c_out // 2), c_out,
                                            kernel=kernel_scales,
                                            dilation=(1, 1, 1)),
                )
            )
            c = c_out

    def forward(self, x):
        x = self.stem(x)
        skips = []

        # Encoder
        for i in range(self.n_levels):
            x = self.encoders[i](x)
            skips.append(x)
            x = self.downsamples[i](x)

        # Decoder
        # Decoder
        # The upsample/decoder modules were created in forward encoder-order
        # (i.e. low->high). During decoding we iterate high->low, so map the
        # indices accordingly: use index = n_levels - 1 - i for the modules
        for i in range(self.n_levels - 1, -1, -1):
            idx = self.n_levels - 1 - i
            x = self.upsamples[idx](x)
            # Handle size mismatch
            if x.shape[2:] != skips[i].shape[2:]:
                x = F.interpolate(x, size=skips[i].shape[2:],
                                  mode='trilinear', align_corners=True)
            x = torch.cat([x, skips[i]], dim=1)
            x = self.decoders[idx](x)

        return x


# ==============================================================================
# Attention-Weighted Fusion Module
# ==============================================================================

class GeologicalAttentionFusion(nn.Module):
    """
    3D邻域卷积 + 双向交叉注意力 地质-空间融合模块 (v0.5.0 精简版)

    结合多尺度3D邻域卷积与双向交叉注意力机制，使空间要素
    (位置、深度、矿段、局部特征)与地质体在局部邻域内
    进行双向交互。

    核心流程:
      1. 构建空间要素网格 (位置/深度/矿段/局部特征)
      2. 多尺度3D邻域卷积 → 空间特征编码
      3. 双向交叉注意力 (Geo→Spatial, Spatial→Geo)
      4. 融合门控 → per-voxel输出

    空间要素编码 (默认6通道, v0.5.0移除断层通道):
      通道0-2: 位置坐标场 (x, y, z, 归一化到[-1, 1])
      通道3:   深度场
      通道4:   矿段指示场
      通道5:   局部特征场

    参数
    ----------
    geo_channels : int
        地质特征通道数
    spatial_dim : int
        空间要素总通道数 (默认6, v0.5.0已移除断层通道)
    hidden_dim : int
        隐藏层维度
    neighborhood_kernels : tuple
        多尺度邻域卷积核大小
    """

    def __init__(self, geo_channels, spatial_dim=6, hidden_dim=64,
                 neighborhood_kernels=(3, 5, 7)):
        super(GeologicalAttentionFusion, self).__init__()
        self.geo_channels = geo_channels
        self.spatial_dim = spatial_dim
        self.hidden_dim = hidden_dim
        n_scales = len(neighborhood_kernels)
        scale_dim = hidden_dim // n_scales
        total_spatial = scale_dim * n_scales

        # ═══════════════════════════════════════════════════════════════
        # 1. 多尺度3D邻域空间卷积
        # ═══════════════════════════════════════════════════════════════
        self.spatial_convs = nn.ModuleList()
        for k in neighborhood_kernels:
            self.spatial_convs.append(nn.Sequential(
                nn.Conv3d(spatial_dim, scale_dim, kernel_size=k,
                          padding=k // 2, bias=False),
                nn.GroupNorm(3 if scale_dim % 3 == 0 else 1, scale_dim),
                nn.ReLU(inplace=True),
            ))

        self.spatial_proj = nn.Sequential(
            nn.Conv3d(total_spatial, hidden_dim, 1, bias=False),
            nn.GroupNorm(4, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # ═══════════════════════════════════════════════════════════════
        # 2. 地质特征投影
        # ═══════════════════════════════════════════════════════════════
        self.geo_proj = nn.Sequential(
            nn.Conv3d(geo_channels, hidden_dim, 1, bias=False),
            nn.GroupNorm(4, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # ═══════════════════════════════════════════════════════════════
        # 3. 双向交叉注意力 (Geo ↔ Spatial)
        # ═══════════════════════════════════════════════════════════════

        self.q_geo = nn.Conv3d(hidden_dim, hidden_dim, 1, bias=False)
        self.k_sp = nn.Conv3d(hidden_dim, hidden_dim, 1, bias=False)
        self.v_sp = nn.Conv3d(hidden_dim, hidden_dim, 1, bias=False)

        self.q_sp = nn.Conv3d(hidden_dim, hidden_dim, 1, bias=False)
        self.k_geo = nn.Conv3d(hidden_dim, hidden_dim, 1, bias=False)
        self.v_geo = nn.Conv3d(hidden_dim, hidden_dim, 1, bias=False)

        self.attn_g2s = nn.Sequential(
            nn.Conv3d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(4, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_dim, hidden_dim, 1),
            nn.Sigmoid()
        )
        self.attn_s2g = nn.Sequential(
            nn.Conv3d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(4, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_dim, hidden_dim, 1),
            nn.Sigmoid()
        )

        # ═══════════════════════════════════════════════════════════════
        # 4. 空间要素提取器 (v0.5.0: 移除 fault_extractor)
        # ═══════════════════════════════════════════════════════════════
        def _make_extractor():
            return nn.Sequential(
                nn.AvgPool3d(2),
                nn.Conv3d(geo_channels, hidden_dim, 3, padding=1, bias=False),
                nn.GroupNorm(4, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Conv3d(hidden_dim, 1, 1),
                nn.Sigmoid(),
                nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
            )
        self.ore_extractor = _make_extractor()
        self.local_extractor = _make_extractor()

        # ═══════════════════════════════════════════════════════════════
        # 5. 方向约束偏置 (v0.5.0 新增: 铀矿方向性约束)
        #    氧化色方向约束 / 还原色方向延申 / 断层方向切断
        # ═══════════════════════════════════════════════════════════════
        # 方向约束编码器: 将方向向量 (dx, dy, dz) 映射为空间注意力偏置
        self.direction_encoder = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, hidden_dim),
            nn.Tanh(),  # [-1, 1] 偏置, 正值增强/负值抑制
        )

        # ═══════════════════════════════════════════════════════════════
        # 6. 通道注意力 + 融合输出
        # ═══════════════════════════════════════════════════════════════
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(geo_channels, max(geo_channels // 4, 4), 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(max(geo_channels // 4, 4), geo_channels, 1),
            nn.Sigmoid()
        )

        self.fusion = nn.Sequential(
            nn.Conv3d(hidden_dim * 2 + geo_channels, hidden_dim, 1, bias=False),
            nn.GroupNorm(4, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_dim, geo_channels, 1),
            nn.Sigmoid()
        )

    def _extract_spatial_feature(self, extractor, geo_features):
        target_size = geo_features.shape[2:]
        pooled = extractor[0](geo_features)
        feature = extractor[1:](pooled)
        return F.interpolate(
            feature, size=target_size, mode='trilinear', align_corners=False)

    def _build_spatial_grid(self, geo_features, spatial_coords=None,
                            ore_grid=None, local_feat_grid=None):
        """构建空间要素网格 (B, spatial_dim, D, H, W) — v0.5.0 移除断层通道"""
        B, C, D, H, W = geo_features.shape
        device = geo_features.device

        # 1. 位置坐标场 (3通道: x, y, z, 归一化到[-1, 1])
        z = torch.linspace(-1, 1, D, device=device)
        y = torch.linspace(-1, 1, H, device=device)
        x = torch.linspace(-1, 1, W, device=device)
        zz, yy, xx = torch.meshgrid(z, y, x, indexing='ij')
        pos_grid = torch.stack([xx, yy, zz], dim=0).unsqueeze(0).expand(B, -1, -1, -1, -1)

        # 2. 深度场 (1通道)
        depth_grid = z.view(1, 1, D, 1, 1).expand(B, 1, D, H, W)

        # 3. 矿段场 (v0.5.0: 已移除 fault_grid)
        if ore_grid is None:
            ore_grid = self._extract_spatial_feature(
                self.ore_extractor, geo_features)
        elif ore_grid.shape[1] > 1:
            ore_grid = ore_grid.mean(dim=1, keepdim=True)

        # 4. 局部特征场
        if local_feat_grid is None:
            local_feat_grid = self._extract_spatial_feature(
                self.local_extractor, geo_features)
        elif local_feat_grid.shape[1] > 1:
            local_feat_grid = local_feat_grid.mean(dim=1, keepdim=True)

        spatial_grid = torch.cat([
            pos_grid,
            depth_grid,
            ore_grid,
            local_feat_grid,
        ], dim=1)

        if spatial_grid.shape[1] < self.spatial_dim:
            pad = torch.zeros(B, self.spatial_dim - spatial_grid.shape[1],
                              D, H, W, device=device)
            spatial_grid = torch.cat([spatial_grid, pad], dim=1)

        return spatial_grid[:, :self.spatial_dim, :, :, :]

    def _local_cross_attn(self, Q, K, V, attn_conv):
        """
        局部3D交叉注意力 (基于3D卷积的轻量实现)

        Q, K, V: (B, hidden_dim, D, H, W)

        计算 Q⊙K 逐元素相似度, 通过3D卷积在邻域内聚合注意力权重,
        等价于在局部3x3x3窗口内计算soft-attention加权和。
        """
        # 逐元素相似度 (Hadamard product)
        sim = Q * K  # (B, hidden_dim, D, H, W)

        # 3D邻域卷积 → 局部注意力权重
        attn = attn_conv(sim)  # (B, hidden_dim, D, H, W)

        # 注意力加权
        out = V * attn
        return out

    def forward(self, geo_features, spatial_coords=None,
                ore_grid=None, local_feat_grid=None,
                direction_prior=None):
        """
        参数:
            geo_features: (B, C, D, H, W) 地质特征体
            spatial_coords: (B, 3) 空间坐标 (可选)
            ore_grid: (B, *, D, H, W) 矿段空间场 (可选)
            local_feat_grid: (B, *, D, H, W) 局部特征空间场 (可选)
            direction_prior: (B, 3) 方向约束向量 (dx, dy, dz), v0.5.0新增
                正值=该方向延申, 负值=该方向抑制 (如断层切断方向)

        返回:
            fused: (B, C, D, H, W) 空间-地质融合特征
        """
        B, C, D, H, W = geo_features.shape

        # ── Step 1: 构建空间要素网格 ──
        spatial_grid = self._build_spatial_grid(
            geo_features, spatial_coords, ore_grid, local_feat_grid)

        # ── Step 2: 方向约束编码 (v0.5.0 新增) ──
        if direction_prior is not None:
            # 将方向先验扩展到与 batch 匹配 (patch 训练时 direction_prior 可能只有 1 行)
            if direction_prior.shape[0] == 1 and B > 1:
                direction_prior = direction_prior.expand(B, -1)
            dir_bias = self.direction_encoder(direction_prior)  # (B, H)
            dir_bias = dir_bias.view(B, self.hidden_dim, 1, 1, 1).expand(-1, -1, D, H, W)
        else:
            dir_bias = 0.0

        # ── Step 3: 多尺度3D邻域空间卷积 ──
        spatial_feats = []
        for conv in self.spatial_convs:
            spatial_feats.append(conv(spatial_grid))
        spatial_feat = torch.cat(spatial_feats, dim=1)
        S = self.spatial_proj(spatial_feat) + dir_bias  # 方向偏置注入

        # ── Step 4: 地质特征投影 ──
        G = self.geo_proj(geo_features)

        # ── Step 5: 双向交叉注意力 ──
        Qg = self.q_geo(G)
        Ks = self.k_sp(S)
        Vs = self.v_sp(S)
        g2s = self._local_cross_attn(Qg, Ks, Vs, self.attn_g2s)

        Qs = self.q_sp(S)
        Kg = self.k_geo(G)
        Vg = self.v_geo(G)
        s2g = self._local_cross_attn(Qs, Kg, Vg, self.attn_s2g)

        # ── Step 6: 通道注意力 + 融合 ──
        ch_attn = self.channel_attn(geo_features)
        geo_weighted = geo_features * ch_attn

        fused = self.fusion(torch.cat([g2s, s2g, geo_weighted], dim=1))

        return fused


# ==============================================================================
# ASPNN: Anisotropic Spatial-Pyramid Neural Network
#
# 结合 AICNet 的各向异性卷积与 WPCA 的加权PCA构造量化,
# 用于矿产前景绘图的地质约束数据驱动建模。
#
# 参考论文:
#   - 《用于三维语义场景完成的各向异性卷积网络》(AICNet)
#   - 《用于矿产前景绘图的地质约束数据驱动建模》(ACAWLR)
#
# 核心组件:
#   AnisotropyEstimator     — 基于加权PCA的地质构造方向量化
#   AnisotropyConditionedConv3d — 受各向异性先验约束的各向异性卷积
#   ASPPDecoder             — 多尺度各向异性空间金字塔解码器
#   ASPNN                   — 完整网络: 各向异性估计 + 金字塔编码-解码
# ==============================================================================


class AnisotropyEstimator(nn.Module):
    """
    基于加权结构张量的地质构造方向量化模块。

    对每个体素的局部邻域计算加权结构张量（梯度协方差矩阵），
    通过张量不变量（迹、Frobenius范数）直接量化各向异性强度
    和主构造方向，无需特征值分解。

    参考: WPCA (Weighted PCA) 中的加权协方差与结构张量方法。

    参数
    ----------
    in_channels: int
        输入地质特征通道数
    kernel_size: int
        局部邻域大小 (默认 5, 即 5×5×5 邻域)
    xi: float
        权重增强系数 (默认 0.5, 控制高权重特征对各向异性估计的影响)
    n_directions: int
        保留的主方向数 (默认 3, 对应 x/y/z 轴)
    """

    def __init__(self, in_channels, kernel_size=5, n_directions=3,
                 spacing=(1.0, 1.0, 1.0)):
        super(AnisotropyEstimator, self).__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.n_directions = n_directions
        self.register_buffer('voxel_spacing', torch.ones(3, dtype=torch.float32))
        self.set_spacing(spacing)

        # 局部平滑池化 (复用, 避免每次 forward 重建)
        self.smooth_pool = nn.AvgPool3d(
            kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

        # v0.8.1: 可学习特征权重 — Softmax 替代 Sigmoid+除和, 更稳定
        self.feature_weight_conv = nn.Conv3d(
            in_channels, in_channels, kernel_size=1, bias=False)

        # 各向异性强度编码器: structure tensor (6 components) → anisotropy embedding
        self.aniso_encoder = nn.Sequential(
            nn.Conv3d(6, 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 8, kernel_size=1),
        )

        # 主方向编码: structure tensor → direction attention bias
        self.direction_encoder = nn.Sequential(
            nn.Conv3d(6, 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 3, kernel_size=1),  # 3 axes attention bias
        )

    def set_spacing(self, spacing):
        """Set physical voxel spacing in metadata order (dx, dy, dz)."""
        spacing_tensor = torch.as_tensor(spacing, dtype=torch.float32).reshape(-1)
        if spacing_tensor.numel() != 3 or not torch.isfinite(spacing_tensor).all():
            raise ValueError(f'spacing 必须是 3 个有限值 (dx,dy,dz)，收到 {spacing}')
        if torch.any(spacing_tensor <= 0):
            raise ValueError(f'spacing 必须为正数，收到 {spacing}')
        self.voxel_spacing.copy_(spacing_tensor.to(self.voxel_spacing.device))

    def _extract_gradients(self, x):
        """
        使用前向差分提取各维度的梯度场。
        x: (B, C, D, H, W)
        返回: (dx, dy, dz) — 各维度梯度, 尺寸与输入严格一致
        """
        B, C, D, H, W = x.shape
        dx_spacing, dy_spacing, dz_spacing = self.voxel_spacing.to(
            device=x.device, dtype=x.dtype).unbind()
        # dx: 沿 W 方向 (X轴)，转换为每米变化率
        dx = torch.zeros_like(x)
        dx[:, :, :, :, :-1] = (
            x[:, :, :, :, 1:] - x[:, :, :, :, :-1]) / dx_spacing
        # dy: 沿 H 方向 (Y轴)
        dy = torch.zeros_like(x)
        dy[:, :, :, :-1, :] = (
            x[:, :, :, 1:, :] - x[:, :, :, :-1, :]) / dy_spacing
        # dz: 沿 D 方向 (Z轴/深度)
        dz = torch.zeros_like(x)
        dz[:, :, :-1, :, :] = (
            x[:, :, 1:, :, :] - x[:, :, :-1, :, :]) / dz_spacing
        return dx, dy, dz

    def _compute_anisotropy_tensor(self, dx, dy, dz, weights):
        """
        计算各向异性结构张量 (梯度协方差矩阵), WPCA加权风格。

        结构张量 T = [[dx^2, dx*dy, dx*dz],
                      [dy*dx, dy^2, dy*dz],
                      [dz*dx, dz*dy, dz^2]]

        使用可学习的特征权重进行通道加权, xi系数增强高权重特征的影响。

        返回:
          tensor: (B, 6, D, H, W) 对称张量的6个独立分量
        """
        B, C, D, H, W = dx.shape
        # 确保梯度尺寸一致
        assert dx.shape == dy.shape == dz.shape == weights.shape, \
            f"Shape mismatch: dx={dx.shape}, dy={dy.shape}, dz={dz.shape}, w={weights.shape}"

        # 通道加权 (Softmax 已归一化, 无需再除和+sqrt)
        w = weights

        # 加权梯度聚合
        dx_w = (dx * w).sum(dim=1, keepdim=True)  # (B, 1, D, H, W)
        dy_w = (dy * w).sum(dim=1, keepdim=True)
        dz_w = (dz * w).sum(dim=1, keepdim=True)

        # 结构张量分量
        t_xx = dx_w * dx_w
        t_yy = dy_w * dy_w
        t_zz = dz_w * dz_w
        t_xy = dx_w * dy_w
        t_xz = dx_w * dz_w
        t_yz = dy_w * dz_w

        # 局部平滑 (模拟邻域聚合, 复用持久化模块)
        sp = self.smooth_pool
        tensor = torch.cat([
            sp(t_xx), sp(t_yy), sp(t_zz),
            sp(t_xy), sp(t_xz), sp(t_yz),
        ], dim=1)  # (B, 6, D, H, W)

        return tensor

    def _tensor_to_structure_features(self, tensor):
        """
        从结构张量直接提取各向异性特征, 无需特征值分解。

        使用张量不变量 (迹、Frobenius范数) 推导各向异性强度,
        并对张量分量进行迹归一化以获得尺度不变的构造特征。

        tensor: (B, 6, D, H, W) — [t_xx, t_yy, t_zz, t_xy, t_xz, t_yz]

        返回:
          structure_feat: (B, 6, D, H, W) 迹归一化的结构张量分量
          anisotropy: (B, 1, D, H, W) 各向异性强度 (基于不变量)
        """
        t_xx = tensor[:, 0:1]
        t_yy = tensor[:, 1:2]
        t_zz = tensor[:, 2:3]
        t_xy = tensor[:, 3:4]
        t_xz = tensor[:, 4:5]
        t_yz = tensor[:, 5:6]

        # 张量不变量
        # I1 = trace = t_xx + t_yy + t_zz
        # I2 = Frobenius norm squared = sum of squares of all elements
        trace = t_xx + t_yy + t_zz
        frob2 = t_xx**2 + t_yy**2 + t_zz**2 + 2*t_xy**2 + 2*t_xz**2 + 2*t_yz**2

        # 分数各向异性 (Fractional Anisotropy), 稳定化:
        #   仅在有足够张量能量的位置计算, 弱信号区直接返回0
        frob_sq = torch.clamp(frob2, min=1e-4)
        signal_mask = (frob2 > 1e-3).float()  # 有效信号掩膜
        anisotropy = signal_mask * (1.0 - (trace**2) / (3.0 * frob_sq))
        anisotropy = torch.nan_to_num(anisotropy, nan=0.0)
        anisotropy = torch.clamp(anisotropy, 0.0, 1.0)

        # 迹归一化: 大分母防梯度尖峰
        trace_eps = trace.clamp(min=1e-4)
        structure_feat = torch.cat([
            t_xx / trace_eps, t_yy / trace_eps, t_zz / trace_eps,
            t_xy / trace_eps, t_xz / trace_eps, t_yz / trace_eps,
        ], dim=1)

        return structure_feat, anisotropy

    def forward(self, x):
        """
        参数:
          x: (B, C, D, H, W) 地质特征体

        返回:
          anisotropy_magnitude: (B, 1, D, H, W) 各向异性强度
          struct_features: (B, 6, D, H, W) 结构张量特征 (迹归一化分量)
          direction_bias: (B, 3, D, H, W) 用于偏置各向异性卷积注意力的方向编码
          aniso_features: (B, 8, D, H, W) 各向异性特征嵌入
        """
        # 计算特征权重: Softmax(dim=1) 替代 Sigmoid+除和+sqrt, 更稳定
        scores = self.feature_weight_conv(x)  # (B, C, D, H, W)
        weights = torch.softmax(scores, dim=1)

        # 提取梯度
        dx, dy, dz = self._extract_gradients(x)

        # 计算各向异性结构张量
        tensor = self._compute_anisotropy_tensor(dx, dy, dz, weights)

        # 结构张量不变量分析 (替代特征值分解)
        struct_features, anisotropy_magnitude = self._tensor_to_structure_features(tensor)

        # 编码各向异性特征
        aniso_features = self.aniso_encoder(struct_features)

        # 方向编码 (用于偏置后续各向异性卷积的注意力)
        direction_bias = self.direction_encoder(struct_features)

        return anisotropy_magnitude, struct_features, direction_bias, aniso_features


class AnisotropyConditionedConv3d(nn.Module):
    """
    受各向异性先验约束的各向异性卷积。

    在标准 AnisotropicConv3d 的基础上，将 AnisotropyEstimator 输出的
    方向偏置注入到注意力机制中，使网络倾向于关注地质构造的主方向。

    参考: AICNet 的 BasicAIC3d + WPCA 的方向量化

    参数
    ----------
    channel: int
        输入/输出通道数
    kernel: tuple
        多尺度核大小 (默认 (3, 5, 7))
    dilation: tuple
        膨胀率 (默认 (1, 1, 1))
    residual: bool
        是否使用残差连接
    aniso_condition_dim: int
        方向偏置的通道数 (来自 AnisotropyEstimator)
    """

    def __init__(self, channel, kernel=(3, 5, 7), dilation=(1, 1, 1),
                 residual=True, aniso_condition_dim=3):
        super(AnisotropyConditionedConv3d, self).__init__()
        self.channel = channel
        self.residual = residual
        self.n = len(kernel)

        # 注意力预测 (特征驱动 + 方向偏置驱动)
        self.conv_mx = nn.Conv3d(channel, 3 * self.n, (1, 1, 1),
                                 stride=1, padding=0, bias=False, dilation=1)
        # 方向偏置到注意力的映射
        self.aniso_to_attn = nn.Sequential(
            nn.Conv3d(aniso_condition_dim, 3 * self.n, (1, 1, 1), bias=False),
            nn.Tanh()  # Tanh 控制偏置幅度在 [-1, 1]
        )
        self.softmax = nn.Softmax(dim=2)

        # 方向卷积 (kernel D,H,W → Z,Y,X) 多尺度
        self.conv_1x1xk = nn.ModuleList()  # X-axis (W)
        self.conv_1xkx1 = nn.ModuleList()  # Y-axis (H)
        self.conv_kx1x1 = nn.ModuleList()  # Z-axis (D)

        for idx in range(self.n):
            k = kernel[idx]
            d = dilation[idx]
            p = k // 2 * d
            self.conv_1x1xk.append(nn.Sequential(
                nn.Conv3d(channel, channel, (1, 1, k), stride=1,
                          padding=(0, 0, p), bias=False, dilation=(1, 1, d),
                          groups=channel),
                nn.Conv3d(channel, channel, 1, bias=True)))
            self.conv_1xkx1.append(nn.Sequential(
                nn.Conv3d(channel, channel, (1, k, 1), stride=1,
                          padding=(0, p, 0), bias=False, dilation=(1, d, 1),
                          groups=channel),
                nn.Conv3d(channel, channel, 1, bias=True)))
            self.conv_kx1x1.append(nn.Sequential(
                nn.Conv3d(channel, channel, (k, 1, 1), stride=1,
                          padding=(p, 0, 0), bias=False, dilation=(d, 1, 1),
                          groups=channel),
                nn.Conv3d(channel, channel, 1, bias=True)))

    def forward(self, x, direction_bias=None):
        """
        参数:
          x: (B, C, D, H, W) 输入特征
          direction_bias: (B, 3, D, H, W) 或 None — AnisotropyEstimator 的方向偏置

        返回:
          y: (B, C, D, H, W) 输出特征
        """
        # 注意力: 特征驱动 + 方向偏置
        mx = self.conv_mx(x)  # (B, 3n, D, H, W)
        if direction_bias is not None:
            aniso_bias = self.aniso_to_attn(direction_bias)  # (B, 3n, D, H, W)
            mx = mx + aniso_bias

        _bs, _tn, _d, _h, _w = mx.size()
        mx = mx.view(_bs, 3, -1, _d, _h, _w)
        mx = self.softmax(mx)

        # 展开注意力到通道维度
        mx_c = mx.unsqueeze(dim=3).expand(-1, -1, -1, self.channel, -1, -1, -1)
        mx_list = torch.split(mx_c, 1, dim=2)

        mx_z_list, mx_y_list, mx_x_list = [], [], []
        for i in range(self.n):
            mx_z, mx_y, mx_x = torch.split(
                torch.squeeze(mx_list[i], dim=2), 1, dim=1)
            mx_z_list.append(torch.squeeze(mx_z, dim=1))
            mx_y_list.append(torch.squeeze(mx_y, dim=1))
            mx_x_list.append(torch.squeeze(mx_x, dim=1))

        # X-axis
        y_x = None
        for idx in range(self.n):
            y1_x = self.conv_1x1xk[idx](x)
            y1_x = F.relu(y1_x, inplace=True)
            y1_x = torch.mul(mx_x_list[idx], y1_x)
            y_x = y1_x if y_x is None else y_x + y1_x

        # Y-axis
        y_y = None
        for idx in range(self.n):
            y1_y = self.conv_1xkx1[idx](y_x)
            y1_y = F.relu(y1_y, inplace=True)
            y1_y = torch.mul(mx_y_list[idx], y1_y)
            y_y = y1_y if y_y is None else y_y + y1_y

        # Z-axis
        y_z = None
        for idx in range(self.n):
            y1_z = self.conv_kx1x1[idx](y_y)
            y1_z = F.relu(y1_z, inplace=True)
            y1_z = torch.mul(mx_z_list[idx], y1_z)
            y_z = y1_z if y_z is None else y_z + y1_z

        y = F.relu(y_z + x, inplace=True) if self.residual else F.relu(y_z, inplace=True)
        return y


class BottleneckAnisotropyConditioned3d(nn.Module):
    """
    AnisotropyConditionedConv3d 的瓶颈版本。
    """

    def __init__(self, c_in, c_hidden, c_out, kernel=(3, 5, 7),
                 dilation=(1, 1, 1), residual=True, aniso_condition_dim=3):
        super(BottleneckAnisotropyConditioned3d, self).__init__()
        self.residual = residual
        self.conv_in = nn.Conv3d(c_in, c_hidden, kernel_size=1, bias=False)
        self.aniso_conv = AnisotropyConditionedConv3d(
            c_hidden, kernel=kernel, dilation=dilation,
            residual=True, aniso_condition_dim=aniso_condition_dim)
        self.conv_out = nn.Conv3d(c_hidden, c_out, kernel_size=1, bias=False)
        if c_in != c_out:
            self.proj = nn.Conv3d(c_in, c_out, kernel_size=1, bias=False)
        else:
            self.proj = None

    def forward(self, x, direction_bias=None):
        y = self.conv_in(x)
        y = F.relu(y, inplace=True)
        y = self.aniso_conv(y, direction_bias)
        y = self.conv_out(y)
        if self.residual:
            skip = self.proj(x) if self.proj is not None else x
            y = F.relu(y + skip, inplace=True)
        else:
            y = F.relu(y, inplace=True)
        return y


class ASPPDecoder(nn.Module):
    """
    多尺度各向异性空间金字塔解码器。

    参考 DDRNet 的 ASPP 模块设计，使用 AnisotropyConditionedConv3d
    在不同膨胀率下提取多尺度地质特征，然后融合。

    参数
    ----------
    in_channels: int
        输入特征通道数
    out_channels: int
        输出特征通道数
    dilations: tuple
        膨胀率序列 (默认 (1, 6, 12, 18))
    """

    def __init__(self, in_channels, out_channels, dilations=(1, 6, 12, 18)):
        super(ASPPDecoder, self).__init__()
        c_hidden = in_channels // 4

        # 多尺度分支 (各向异性条件卷积, 不同膨胀率)
        self.branches = nn.ModuleList()
        for d in dilations:
            self.branches.append(
                BottleneckAnisotropyConditioned3d(
                    in_channels, c_hidden, c_hidden,
                    kernel=(3, 5, 7),
                    dilation=(d, d, d),
                    residual=True,
                    aniso_condition_dim=3,
                )
            )

        # 全局池化分支
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_channels, c_hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        # 融合层
        total_channels = in_channels + c_hidden * (len(dilations) + 1)
        self.fusion = nn.Sequential(
            nn.Conv3d(total_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(4 if out_channels % 4 == 0 else 2, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, direction_bias=None):
        """
        参数:
          x: (B, C, D, H, W) 编码器输出特征
          direction_bias: (B, 3, D, H, W) 方向偏置

        返回:
          y: (B, out_channels, D, H, W) 融合后的多尺度特征
        """
        _bs, _c, D, H, W = x.shape

        branch_outputs = [x]
        for branch in self.branches:
            out = branch(x, direction_bias)
            branch_outputs.append(out)

        # 全局池化分支
        glob = self.global_branch(x)
        glob = glob.expand(-1, -1, D, H, W)
        branch_outputs.append(glob)

        y = torch.cat(branch_outputs, dim=1)
        y = self.fusion(y)
        return y


class AnisotropicVoxelBackbone3D(nn.Module):
    """
    AnisotropicVoxelBackbone3D: 三维各向异性空间金字塔体素骨干。

    旧名称 ASPNN 保留为文件末尾的兼容别名；该类不是论文中的二维
    Anisotropic Spatial Proximity Neural Network。

    整合 AICNet 的各向异性卷积与 WPCA 的加权PCA构造量化,
    用于矿产前景绘图的地质约束数据驱动建模。

    架构:
      1. AnisotropyEstimator: 对地质体进行WPCA风格的特征值分解,
         输出各向异性强度 + 主方向编码
      2. GeologicalEncoder3D: 多尺度各向异性地质特征编码
      3. ASPPDecoder: 受方向偏置约束的多尺度金字塔解码
      4. SpatialWeightNetwork: 空间位置 → 回归权重
      5. 融合 + 预测头 → 矿化概率体 (model probability)
      6. proportion_head: 岩性分配比例预测 (3类: mud/silt/sand)
      7. redox_head: 氧化还原状态预测

    参数
    ----------
    geo_channels: int
        输入地质特征通道数
    base_channels: int
        编码器基础通道数
    n_levels: int
        编码器/解码器层数
    n_coefficients: int
        空间权重网络的回归系数数
    spatial_dim: int
        空间坐标维度 (2 或 3)
    aniso_kernel: int
        各向异性估计的局部邻域大小
    aspp_dilations: tuple
        ASPP 膨胀率
    use_attention_fusion: bool
        是否使用注意力融合
    use_checkpoint: bool
        是否对注意力融合使用梯度检查点 (节省显存, 默认开启)
    n_lithologies: int
        岩性类别数 (默认 3: mudstone/siltstone/sandstone)
    """

    def __init__(self, geo_channels, base_channels=8, n_levels=3,
                 n_coefficients=8, spatial_dim=3, aniso_kernel=5,
                 aspp_dilations=(1, 6, 12, 18),
                 use_attention_fusion=True, use_checkpoint=True,
                 attention_hidden_dim=64,
                 attention_neighborhood_kernels=(3, 5, 7),
                 n_lithologies=3, voxel_spacing=(1.0, 1.0, 1.0)):
        super(AnisotropicVoxelBackbone3D, self).__init__()
        self.architecture_kind = 'anisotropic_voxel_backbone_3d'
        self.geo_channels = geo_channels
        self.spatial_dim = spatial_dim
        self.n_coefficients = n_coefficients
        self.use_attention_fusion = use_attention_fusion
        self.use_checkpoint = use_checkpoint
        self.attention_hidden_dim = int(attention_hidden_dim)
        self.attention_neighborhood_kernels = tuple(attention_neighborhood_kernels)

        # ── 1. 各向异性估计器 (WPCA 风格) ──
        self.aniso_estimator = AnisotropyEstimator(
            geo_channels, kernel_size=aniso_kernel, n_directions=3,
            spacing=voxel_spacing)

        # ── 2. 地质特征编码器 ──
        self.geo_encoder = GeologicalEncoder3D(
            in_channels=geo_channels,
            base_channels=base_channels,
            n_levels=n_levels,
            kernel_scales=(3, 5, 7),
        )

        # ── 3. 各向异性空间金字塔解码器 ──
        encoder_out_channels = base_channels
        self.aspp_decoder = ASPPDecoder(
            in_channels=encoder_out_channels,
            out_channels=encoder_out_channels,
            dilations=aspp_dilations,
        )

        # ── 4. 空间权重网络 (点级 GNNWR, 保留用于 Tabular 兼容) ──
        self.spatial_weight_net = SpatialWeightNetwork(
            spatial_dim=spatial_dim,
            n_coefficients=n_coefficients + 1,
            drop_out=0.2,
            activate_func=nn.PReLU(init=0.1),
            batch_norm=True,
        )

        # ── 4b. 体素级空间编码器 (v0.5.1: 替代 [0,0,0] 固定坐标) ──
        # 将归一化坐标场 (3,D,H,W) 映射为逐体素空间特征 (n_coef+1,D,H,W)
        # 每个体素获得独立的位置编码, GNNWR 不再退化到全图共享权重
        self.spatial_coord_encoder = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, n_coefficients + 1, kernel_size=1),
        )

        # ── 5. 注意力融合 (可选, v0.5.0: spatial_dim 6, 移除断层通道) ──
        if use_attention_fusion:
            self.attention_fusion = GeologicalAttentionFusion(
                geo_channels=encoder_out_channels,
                spatial_dim=6,
                hidden_dim=self.attention_hidden_dim,
                neighborhood_kernels=self.attention_neighborhood_kernels,
            )

        # ── 6. 预测头 (二元矿化概率) ──
        # 输入通道: decoded(encoder_out_channels) + aniso_feat(8) + spatial_3d(n_coefficients+1)
        pred_in_channels = encoder_out_channels + 8 + n_coefficients + 1
        self.pred_head = nn.Sequential(
            nn.Conv3d(pred_in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 1, kernel_size=1),
        )

        # ── 7. 比例预测头 — 输出 n_lithologies 个岩性分配 logits ──
        self.n_lithologies = n_lithologies
        self.proportion_head = nn.Sequential(
            nn.Conv3d(pred_in_channels, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, n_lithologies, kernel_size=1),
        )

        # ── 8. 氧化还原预测头 (v0.8.0: 预测空白区域 redox) ──
        # 输出 1 通道, 值域 [-1, 1] (redox_index)
        # 受 voxel_meta.name_to_idx['redox_index'] 通道监督
        self.redox_head = nn.Sequential(
            nn.Conv3d(pred_in_channels, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 1, kernel_size=1),
            nn.Tanh(),  # legacy signed proxy output
        )
        # 正式颜色代理氧化/还原分类头，logits顺序=[reduced, oxidized]。
        self.redox_class_head = nn.Sequential(
            nn.Conv3d(pred_in_channels, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 2, kernel_size=1),
        )

        # ── 9. 矿化占据率/厚度头 ──
        # Predicts a bounded fraction of the vertical voxel occupied by
        # mineralization. Physical thickness is fraction × voxel dz.
        self.mineralized_thickness_head = nn.Sequential(
            nn.Conv3d(pred_in_channels, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 1, kernel_size=1),
        )

        # ── 10. 条件品位头：冻结主干后预测均值和异方差 ──
        # 输入附加 OOF prior / support / normalized distance 三个通道。
        self.grade_head = nn.Sequential(
            nn.Conv3d(pred_in_channels + 3, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 2, kernel_size=1),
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

    def encode_combined(self, geo_grid, spatial_coords=None, direction_prior=None):
        """计算共享三维主干特征，供矿化、岩性、redox 和品位头复用。"""
        if direction_prior is None and hasattr(self, '_direction_prior'):
            direction_prior = self._direction_prior
        B, _, D, H, W = geo_grid.shape
        aniso_mag, struct_features, direction_bias, aniso_feat = \
            self.aniso_estimator(geo_grid)
        geo_feat = self.geo_encoder(geo_grid)
        decoded = self.aspp_decoder(geo_feat, direction_bias)

        z = torch.linspace(-1, 1, D, device=geo_grid.device, dtype=geo_grid.dtype)
        y = torch.linspace(-1, 1, H, device=geo_grid.device, dtype=geo_grid.dtype)
        x = torch.linspace(-1, 1, W, device=geo_grid.device, dtype=geo_grid.dtype)
        zz, yy, xx = torch.meshgrid(z, y, x, indexing='ij')
        coord_grid = torch.stack([xx, yy, zz], dim=0).unsqueeze(0).expand(
            B, -1, -1, -1, -1)
        spatial_3d = self.spatial_coord_encoder(coord_grid)

        if self.use_attention_fusion:
            if self.use_checkpoint and self.training:
                try:
                    fused = torch.utils.checkpoint.checkpoint(
                        self.attention_fusion, decoded, spatial_coords,
                        None, None, direction_prior, use_reentrant=False)
                except TypeError:
                    fused = self.attention_fusion(
                        decoded, spatial_coords, direction_prior=direction_prior)
            else:
                fused = self.attention_fusion(
                    decoded, spatial_coords, direction_prior=direction_prior)
            decoded = decoded * fused
        combined = torch.cat([decoded, aniso_feat, spatial_3d], dim=1)
        return combined, {
            'aniso_mag': aniso_mag,
            'struct_features': struct_features,
            'direction_bias': direction_bias,
            'aniso_feat': aniso_feat,
            'spatial_3d': spatial_3d,
        }

    def forward_heads(self, combined, return_logits=False,
                      return_proportions=False, return_redox=False,
                      return_redox_class=False,
                      return_grade=False, grade_prior=None,
                      return_mineralized_thickness=False,
                      thickness_dz=None):
        """在已编码的共享特征上运行所需预测头。

        ``return_mineralized_thickness`` returns a ``(fraction, metres)``
        pair.  The fraction is bounded to ``[0, 1]`` within one vertical
        voxel; metres is only a unit conversion using ``thickness_dz`` and
        is not conflated with the binary mineralization probability.
        """
        B, _, D, H, W = combined.shape
        logits = self.pred_head(combined)
        result = [logits if return_logits else torch.sigmoid(logits)]
        if return_proportions:
            result.append(self.proportion_head(combined))
        if return_redox:
            result.append(self.redox_head(combined))
        if return_redox_class:
            result.append(self.redox_class_head(combined))
        if return_mineralized_thickness:
            fraction = torch.sigmoid(self.mineralized_thickness_head(combined))
            dz = 1.0 if thickness_dz is None else float(thickness_dz)
            if not math.isfinite(dz) or dz <= 0:
                raise ValueError(f'thickness_dz must be a positive finite value, got {thickness_dz!r}')
            result.append((fraction, fraction * dz))
        if return_grade:
            if grade_prior is None:
                grade_prior = combined.new_zeros(B, 3, D, H, W)
            if grade_prior.shape[1] != 3 or grade_prior.shape[-3:] != (D, H, W):
                raise ValueError(
                    f'grade_prior 应为 (B,3,D,H,W)，收到 {tuple(grade_prior.shape)}')
            grade_raw = self.grade_head(torch.cat([combined.detach(), grade_prior], dim=1))
            grade_mu = F.softplus(grade_raw[:, 0:1])
            grade_log_sigma = grade_raw[:, 1:2].clamp(-7.0, 2.0)
            result.append((grade_mu, grade_log_sigma))
        return result[0] if len(result) == 1 else tuple(result)

    def forward(self, geo_grid, spatial_coords=None, return_logits=False,
                direction_prior=None,
                return_proportions=False,
                return_redox=False,
                return_redox_class=False,
                return_grade=False,
                grade_prior=None,
                return_mineralized_thickness=False,
                thickness_dz=None):
        """保持旧 API；共享主干只计算一次，再按需运行各预测头。"""
        combined, _ = self.encode_combined(
            geo_grid, spatial_coords=spatial_coords,
            direction_prior=direction_prior)
        return self.forward_heads(
            combined, return_logits=return_logits,
            return_proportions=return_proportions,
            return_redox=return_redox,
            return_redox_class=return_redox_class,
            return_mineralized_thickness=return_mineralized_thickness,
            thickness_dz=thickness_dz,
            return_grade=return_grade,
            grade_prior=grade_prior)


# Backward-compatible legacy name.  The paper's proximity ASPNN is implemented
# separately in spatial_proximity.py as PaperASPNN2D.
ASPNN = AnisotropicVoxelBackbone3D
