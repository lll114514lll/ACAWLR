#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 三层厚度守恒架构 (v0.8.0)

核心约束:
  1. 钻井点守恒: 在钻井位置, 模型输出的总厚度必须等于原始钻井厚度
  2. 岩性加和守恒: 泥岩、粉砂岩、砂岩三类厚度之和必须等于该位置的总厚度

三层输出:
  Layer 0 (Truth):       T_obs[h] = Σ|seg_to - seg_from|  — 来自原始数据, 不可变
  Layer 1 (Total Field): T(x,y) = IDW(T_obs) + 锚点修正    — 无参数守恒总厚度场
  Layer 2 (Proportion):  p_l(x,y) = softmax(r_l' × ellipsoid) — 岩性分配比例
  Layer 3 (Reconstruct): t_l(x,y) = T(x,y) × p_l(x,y)     — 各岩性厚度

训练约束损失:
  L = λ_cls·L_cls + λ1·L_anchor + λ2·L_sum + λ3·L_smooth + λ4·L_frac

  L_anchor: T(x_h,y_h) 在钻孔位置等于 T_obs[h]（仅诊断，Layer 1 无参数）
  L_sum:    Σp_l = 1 (比例归一化)
  L_smooth: t_l 空间梯度惩罚 (防止棋盘格伪影)
  L_frac:   Σt_l = T (重建守恒, 数值校验)

关键设计原则:
  - 总厚度由守恒层控制, 不能被椭球或平滑直接改写
  - 各向异性编码和 GNNWR 只能控制分配比例, 不能改变总量
  - 梯度只传回 ASPNN.proportion_head (Layer 2), 不传回 Layer 1
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from collections import defaultdict

# ==============================================================================
# 岩性定义 — 与 thickness_conservation.py 保持一致
# ==============================================================================

LITHOLOGY_KEYS = ['mudstone', 'siltstone', 'sandstone']

LITH_LABELS = {
    'mudstone': '泥岩',
    'siltstone': '粉砂岩',
    'sandstone': '砂岩',
}

# ==============================================================================
# Layer 1: 总厚度场 T(x,y) — 可微分 IDW + 锚点修正
# ==============================================================================

class TotalThicknessField(nn.Module):
    """
    Layer 1: 可微分总厚度场 T(x,y).

    T(x,y) = Σ_i w_i(x,y) · T_i / Σ_i w_i(x,y)
    其中 w_i = 1 / d(x,y; h_i)^power

    高斯平滑 + 锚点约束: T(x_h, y_h) = T_obs[h]

    参数:
      hole_pts: (N_holes, 2) float32 — 钻孔 (x,y) 网格坐标
      hole_T:   (N_holes,)  float32 — 钻孔总厚度实测值 (米)
      grid_shape: (H, W) — 输出网格尺寸
      power: IDW 幂次 (默认 2.0)
      smooth_sigma: 高斯平滑 σ (像素单位, 默认 1.5)
      k_nearest: IDW 最近邻数 (默认 12)
    """

    def __init__(self, hole_pts, hole_T, grid_shape,
                 power=2.0, smooth_sigma=1.5, k_nearest=12):
        super(TotalThicknessField, self).__init__()
        self.H, self.W = grid_shape
        self.power = power
        self.smooth_sigma = smooth_sigma
        self.k_nearest = min(k_nearest, len(hole_pts))

        # 钻孔数据注册为 buffer (不参与梯度)
        self.register_buffer('hole_pts',
            torch.as_tensor(hole_pts, dtype=torch.float32))
        self.register_buffer('hole_T',
            torch.as_tensor(hole_T, dtype=torch.float32))

        # 预计算高斯平滑核
        self._build_smooth_kernel()

    def _build_smooth_kernel(self):
        """构建 2D 高斯平滑核."""
        sigma = max(self.smooth_sigma, 0.5)
        ksize = int(np.ceil(sigma * 4)) * 2 + 1
        # 确保 ksize 为奇数
        if ksize % 2 == 0:
            ksize += 1
        half = ksize // 2
        xs = torch.arange(-half, half + 1, dtype=torch.float32)
        ys = torch.arange(-half, half + 1, dtype=torch.float32)
        gx = torch.exp(-xs**2 / (2 * sigma**2))
        gy = torch.exp(-ys**2 / (2 * sigma**2))
        kernel = torch.outer(gy, gx)
        kernel = kernel / kernel.sum()
        self.register_buffer('smooth_kernel',
            kernel.view(1, 1, ksize, ksize))

    def forward(self, grid_x, grid_y):
        """
        计算总厚度场 T_grid (H, W).

        参数:
          grid_x: (W,) tensor/ndarray — X 方向网格坐标 (米, 实际投影坐标)
          grid_y: (H,) tensor/ndarray — Y 方向网格坐标 (米, 实际投影坐标)

        返回:
          T_grid: (H, W) tensor — 总厚度场 (米)
        """
        device = self.hole_pts.device
        H, W = self.H, self.W

        # ── 构建查询网格 ──
        if not isinstance(grid_x, torch.Tensor):
            grid_x = torch.as_tensor(grid_x, dtype=torch.float32, device=device)
        if not isinstance(grid_y, torch.Tensor):
            grid_y = torch.as_tensor(grid_y, dtype=torch.float32, device=device)

        # v0.8.0: 存储网格坐标元信息, 供 anchor loss 的世界坐标→索引映射
        self._grid_x_vals = grid_x
        self._grid_y_vals = grid_y
        self._x_min, self._x_max = float(grid_x.min()), float(grid_x.max())
        self._y_min, self._y_max = float(grid_y.min()), float(grid_y.max())

        gy, gx = torch.meshgrid(grid_y, grid_x, indexing='ij')
        grid_flat = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)  # (H*W, 2)

        # ── IDW: 使用 torch.cdist 计算距离 ──
        # dists: (H*W, N_holes)
        dists = torch.cdist(grid_flat, self.hole_pts)

        # 仅保留 k_nearest 个最近邻
        if self.k_nearest < self.hole_pts.shape[0]:
            dists_topk, idxs = torch.topk(
                dists, self.k_nearest, dim=1, largest=False)
            T_topk = self.hole_T[idxs]  # (H*W, K)
        else:
            dists_topk = dists
            T_topk = self.hole_T.unsqueeze(0).expand(
                grid_flat.shape[0], -1)

        # 权重: w = 1 / (d + eps)^power
        eps = 1e-6
        w = 1.0 / (dists_topk.clamp(min=eps) ** self.power)
        w_sum = w.sum(dim=1, keepdim=True).clamp(min=eps)

        T_flat = (w * T_topk).sum(dim=1) / w_sum.squeeze(1)
        T_grid = T_flat.reshape(H, W)

        # ── 高斯平滑 ──
        T_grid = F.conv2d(
            T_grid.view(1, 1, H, W),
            self.smooth_kernel,
            padding=self.smooth_kernel.shape[2] // 2)
        T_grid = T_grid.squeeze(0).squeeze(0)

        # ── 锚点修正: 钻孔位置强制等于实测值 ──
        T_grid = self._apply_anchor_correction(T_grid, grid_x, grid_y)

        return T_grid

    def _apply_anchor_correction(self, T_grid, grid_x, grid_y):
        """
        锚点修正: 在每个钻孔的实际网格位置, 将 T 强制设为 T_obs。
        使用最近网格点近似。
        """
        device = T_grid.device
        gx = torch.as_tensor(grid_x, dtype=torch.float32, device=device)
        gy = torch.as_tensor(grid_y, dtype=torch.float32, device=device)

        for i in range(self.hole_pts.shape[0]):
            hx, hy = self.hole_pts[i]
            # 找最近网格点
            ix = torch.argmin(torch.abs(gx - hx))
            iy = torch.argmin(torch.abs(gy - hy))
            # 只有距离在一个网格单元内才修正
            cell_dx = gx[1] - gx[0] if len(gx) >= 2 else torch.tensor(1.0, device=device)
            cell_dy = gy[1] - gy[0] if len(gy) >= 2 else torch.tensor(1.0, device=device)
            if torch.abs(gx[ix] - hx) <= cell_dx and torch.abs(gy[iy] - hy) <= cell_dy:
                T_grid[iy, ix] = self.hole_T[i]

        return T_grid


# ==============================================================================
# Layer 2: 岩性分配比例预测 — GNNWR + 椭球调制 + Softmax
# ==============================================================================

class ProportionPredictor(nn.Module):
    """
    Layer 2: 预测岩性分配比例 p_l(x,y)。

    输入 ASPNN 输出的 per-pixel raw scores r_l(x,y),
    经过椭球调制和 softmax 得到归一化比例。

    流程:
      r_l' = r_l × ellipsoid_l     (各向异性椭球调制)
      p_l  = softmax(r_l')         (归一化, 保证 Σp_l = 1)

    关键: 这个模块只修改分配比例, 永远不改总量。

    参数:
      n_lithologies: int — 岩性类别数 (默认 3)
      lithology_keys: list[str] — 岩性名称
      ellipsoid_grids: dict {key: (H,W) ndarray} 或 None — 各向异性椭球
      modulation_mode: str — 'multiplicative' (×) 或 'additive' (+β)
      modulation_beta: float — additive 模式的 β 系数
    """

    def __init__(self, n_lithologies=3, lithology_keys=None,
                 ellipsoid_grids=None, modulation_mode='additive',
                 modulation_beta=0.1):
        super(ProportionPredictor, self).__init__()
        self.n_lithologies = n_lithologies
        self.lithology_keys = lithology_keys or LITHOLOGY_KEYS[:n_lithologies]
        self.modulation_mode = modulation_mode
        self.modulation_beta = modulation_beta

        # 注册椭球网格为 buffer (不参与梯度)
        if ellipsoid_grids is not None:
            for key in self.lithology_keys:
                if key in ellipsoid_grids:
                    grid = np.asarray(ellipsoid_grids[key], dtype=np.float32)
                    self.register_buffer(
                        f'ellipsoid_{key}',
                        torch.from_numpy(grid))
                else:
                    self.register_buffer(
                        f'ellipsoid_{key}',
                        torch.ones(1, 1))

    def forward(self, raw_scores, temperature=1.0):
        """
        参数:
          raw_scores: (B, n_lithologies, H, W) — ASPNN proportion_head 输出
          temperature: float — softmax 温度 (>1 均匀, <1 尖锐)

        返回:
          p_grids: dict {lith_key: (B, H, W) tensor} — 归一化比例 (Σ=1)
          r_modulated: (B, n_lithologies, H, W) — 调制后的得分
        """
        B, L, H, W = raw_scores.shape
        assert L == self.n_lithologies, \
            f"raw_scores has {L} channels, expected {self.n_lithologies}"

        # v0.9.2: 逐通道构建后拼接, 避免 in-place slice assignment 切断梯度
        parts = []
        for i, key in enumerate(self.lithology_keys):
            channel = raw_scores[:, i:i+1]  # (B, 1, H, W)
            ellip = getattr(self, f'ellipsoid_{key}', None)
            if ellip is not None:
                if ellip.dim() == 2:
                    ellip = ellip.unsqueeze(0).unsqueeze(0)
                elif not (ellip.shape[0] == 1 and ellip.shape[1] == 1):
                    ellip = ellip.view(1, 1, *ellip.shape[-2:])

                if ellip.shape[-2:] != (H, W):
                    ellip = F.interpolate(
                        ellip, size=(H, W), mode='bilinear',
                        align_corners=True)

                # 椭球各向异性调制 (v0.9.3: 乘法→加法, 防止压缩logit动态范围)。
                # 旧版乘法 r'=r×ellip: ellip钳制≥1e-2, 远离钻孔处三个通道≈0,
                # softmax退化为均匀1/3, 摧毁比例头bias初始化效果。
                # 新版加法 r'=r+β×(ellip-0.5): 高密度区(ellip≈1)微提+0.05,
                # 低密度区(ellip≈0.01)微压-0.05, 保留logit动态范围不变,
                # 仅沿地质方向施加轻微空间偏置。
                ellip_safe = torch.clamp(ellip, min=0.3, max=1.0)
                if self.modulation_mode == 'multiplicative':
                    # 乘法仅保留作兼容, 不推荐
                    channel = channel * ellip_safe
                elif self.modulation_mode == 'additive':
                    channel = channel + self.modulation_beta * (ellip_safe - 0.5)
            parts.append(channel)

        r_modulated = torch.cat(parts, dim=1)  # (B, L, H, W)

        # ── Softmax 归一化 (沿岩性维度) ──
        r_scaled = r_modulated / max(temperature, 1e-6)
        # 数值稳定: 减去 max
        r_scaled = r_scaled - r_scaled.max(dim=1, keepdim=True)[0]
        p_stack = F.softmax(r_scaled, dim=1)  # (B, n_lithologies, H, W)

        # ── 构建输出字典 ──
        p_grids = {}
        for i, key in enumerate(self.lithology_keys):
            p_grids[key] = p_stack[:, i, :, :]  # (B, H, W)

        return p_grids, r_modulated


# ==============================================================================
# Layer 3: 岩性厚度重建 — 纯代数, 保证 Σt_l = T
# ==============================================================================

class ThicknessReconstructor(nn.Module):
    """
    Layer 3: 从总厚度场和岩性比例重建各岩性厚度。

    t_l(x,y) = T(x,y) × p_l(x,y)

    由构造保证: Σ_l t_l(x,y) = T(x,y) × Σ_l p_l(x,y) = T(x,y)

    参数:
      lithology_keys: list[str] — 岩性名称
    """

    def __init__(self, lithology_keys=None):
        super(ThicknessReconstructor, self).__init__()
        self.lithology_keys = lithology_keys or LITHOLOGY_KEYS

    def forward(self, T_grid, p_grids):
        """
        参数:
          T_grid: (H, W) tensor — 总厚度场
          p_grids: dict {key: (B,H,W)} — 岩性比例

        返回:
          t_grids: dict {key: (B,H,W)} — 各岩性厚度 (米)
          t_sum:   (B,H,W) — 所有岩性之和 (应等于 T_grid)
        """
        t_grids = {}
        t_sum = None

        for key in self.lithology_keys:
            if key in p_grids:
                t_grids[key] = T_grid.unsqueeze(0) * p_grids[key]
                if t_sum is None:
                    t_sum = t_grids[key].clone()
                else:
                    t_sum = t_sum + t_grids[key]

        return t_grids, t_sum


# ==============================================================================
# 约束损失函数
# ==============================================================================

class ConservationLoss(nn.Module):
    """
    五项约束损失。

    L = λ_cls·L_cls + λ1·L_anchor + λ2·L_sum + λ3·L_smooth + λ4·L_frac

    L_cls:    二元矿化分类损失 (AdaptiveFocalLoss / BCEWithLogits)
    L_anchor: 锚点约束 — T(x_h,y_h) 在钻孔位置等于 T_obs[h]
    L_sum:    比例归一化 — Σp_l = 1
    L_smooth: 空间平滑 — t_l 的 Laplacian 惩罚
    L_frac:   重建守恒 — Σt_l = T (数值校验)
    """

    def __init__(self, cls_loss=None,
                 lambda_cls=1.0, lambda_anchor=0.0,
                 lambda_sum=10.0, lambda_smooth=0.5,
                 lambda_frac=10.0, lambda_prop=5.0,
                 lambda_kl=2.0):
        super(ConservationLoss, self).__init__()
        self.cls_loss = cls_loss if cls_loss is not None else nn.BCEWithLogitsLoss()
        self.lambda_cls = lambda_cls
        self.lambda_anchor = lambda_anchor
        self.lambda_sum = lambda_sum
        self.lambda_smooth = lambda_smooth
        self.lambda_frac = lambda_frac
        self.lambda_prop = lambda_prop
        self.lambda_kl = lambda_kl

        # Laplacian 核 (3×3)
        lap_kernel = torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0],
        ], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('laplacian_kernel', lap_kernel)

        # 网格坐标元信息由调用方通过 set_grid_coords() 注入。
        # 不再依赖 ConservationLoss 自身预置 _x_min/_x_max 等私有属性，
        # 避免直接调用 anchor loss 时 AttributeError。
        self._grid_x_vals = None
        self._grid_y_vals = None

    def set_grid_coords(self, grid_x, grid_y):
        """设置守恒网格真实 X/Y 坐标，供 anchor loss 做世界坐标→网格索引映射。"""
        if grid_x is None or grid_y is None:
            self._grid_x_vals = None
            self._grid_y_vals = None
            return
        device = self.laplacian_kernel.device
        self._grid_x_vals = torch.as_tensor(grid_x, dtype=torch.float32, device=device).flatten()
        self._grid_y_vals = torch.as_tensor(grid_y, dtype=torch.float32, device=device).flatten()
        if len(self._grid_x_vals) > 0:
            self._x_min = float(self._grid_x_vals.min())
            self._x_max = float(self._grid_x_vals.max())
        if len(self._grid_y_vals) > 0:
            self._y_min = float(self._grid_y_vals.min())
            self._y_max = float(self._grid_y_vals.max())

    def forward(self, cls_logits, cls_targets,
                T_grid, p_grids, t_grids,
                hole_xy_grid, hole_T_grid,
                valid_mask_2d=None):
        """
        参数:
          cls_logits: (N, 1) 或 (B, 1, D, H, W) — 矿化分类 logits
          cls_targets: (N, 1) 或 (B, 1, D, H, W) — 二元标签
          T_grid: (H, W) — 总厚度场
          p_grids: dict {key: (B, H, W)} — 岩性比例
          t_grids: dict {key: (B, H, W)} — 各岩性厚度
          hole_xy_grid: (N_holes, 2) — 钻孔网格坐标
          hole_T_grid: (N_holes,) — 钻孔实测总厚度
          valid_mask_2d: (H, W) 或 None — 有效区域掩膜

        返回:
          total_loss: 标量
          loss_dict: dict — 各损失分量值 (用于日志)
        """
        device = cls_logits.device

        # ── L_cls: 分类损失 ──
        L_cls = self.cls_loss(cls_logits, cls_targets)

        # ── L_anchor: 锚点误差 ──
        L_anchor = self._compute_anchor_loss(
            T_grid, hole_xy_grid, hole_T_grid)

        # ── L_sum: 比例守恒 ──
        L_sum = self._compute_sum_loss(p_grids)

        # ── L_smooth: 空间平滑 ──
        L_smooth = self._compute_smooth_loss(
            t_grids, valid_mask_2d)

        # ── L_frac: 重建守恒 ──
        L_frac = self._compute_frac_loss(
            t_grids, T_grid, valid_mask_2d)

        # Layer 1 无参数且执行硬锚点；L_anchor 只返回诊断，不加入优化目标。
        total = (self.lambda_cls * L_cls +
                 self.lambda_sum * L_sum +
                 self.lambda_smooth * L_smooth +
                 self.lambda_frac * L_frac)

        loss_dict = {
            'cls': float(L_cls.item()),
            'anchor': float(L_anchor.item()),
            'sum': float(L_sum.item()),
            'smooth': float(L_smooth.item()),
            'frac': float(L_frac.item()),
            'total': float(total.item()),
        }

        return total, loss_dict

    def _compute_anchor_loss(self, T_grid, hole_xy_grid, hole_T_grid):
        """
        L_anchor = (1/N_holes) * Σ_h |T(x_h, y_h) - T_obs[h]|

        使用世界坐标 → 数组索引映射 + 手动双线性插值,
        在钻孔的世界坐标位置精确采样 T_grid。

        hole_xy_grid: (N_holes, 2) — 钻孔世界坐标 (x_meters, y_meters)
        hole_T_grid:  (N_holes,)  — 钻孔实测总厚度 (米)
        """
        N = hole_xy_grid.shape[0]
        if N == 0:
            return torch.tensor(0.0, device=T_grid.device)

        H, W = T_grid.shape

        # ── 世界坐标 → 最近网格点索引 (与 _apply_anchor_correction 一致) ──
        x_world = hole_xy_grid[:, 0].float().to(T_grid.device)
        y_world = hole_xy_grid[:, 1].float().to(T_grid.device)
        hole_T_grid = hole_T_grid.float().to(T_grid.device)

        gx = getattr(self, '_grid_x_vals', None)
        gy = getattr(self, '_grid_y_vals', None)
        if gx is not None and gy is not None and len(gx) == W and len(gy) == H:
            gx = gx.to(T_grid.device)
            gy = gy.to(T_grid.device)
            col_i = torch.argmin(torch.abs(gx.view(1, -1) - x_world.view(-1, 1)), dim=1)
            row_i = torch.argmin(torch.abs(gy.view(1, -1) - y_world.view(-1, 1)), dim=1)
        else:
            # 回退: 若没有显式网格坐标，则从 hole_xy 自身范围构建线性映射。
            # 这保证独立调用 ConservationLoss._compute_anchor_loss() 不会因缺少
            # TotalThicknessField 的运行时私有属性而崩溃。
            x_min = getattr(self, '_x_min', None)
            x_max = getattr(self, '_x_max', None)
            y_min = getattr(self, '_y_min', None)
            y_max = getattr(self, '_y_max', None)
            if x_min is None or x_max is None:
                x_min, x_max = float(x_world.min()), float(x_world.max())
            if y_min is None or y_max is None:
                y_min, y_max = float(y_world.min()), float(y_world.max())
            x_span = max(float(x_max) - float(x_min), 1.0)
            y_span = max(float(y_max) - float(y_min), 1.0)
            col_i = torch.clamp(
                ((x_world - float(x_min)) / x_span * (W - 1)).round().long(), 0, W - 1)
            row_i = torch.clamp(
                ((y_world - float(y_min)) / y_span * (H - 1)).round().long(), 0, H - 1)

        # 最近邻采样 (与锚点修正的修正位置一致)
        T_at_holes = T_grid[row_i, col_i]

        return F.l1_loss(T_at_holes, hole_T_grid)

    def _compute_sum_loss(self, p_grids):
        """
        L_sum = mean_{x,y} |Σ_l p_l(x,y) - 1|
        """
        keys = list(p_grids.keys())
        if not keys:
            return torch.tensor(0.0, device=next(iter(p_grids.values())).device
                               if p_grids else torch.device('cpu'))

        B = p_grids[keys[0]].shape[0]
        p_stack = torch.stack([p_grids[k] for k in keys], dim=1)  # (B, L, H, W)
        p_sum = p_stack.sum(dim=1)  # (B, H, W)
        return (p_sum - 1.0).abs().mean()

    def _compute_smooth_loss(self, t_grids, valid_mask_2d=None):
        """
        L_smooth = (1/L) * Σ_l mean|Laplacian(t_l)| within valid region
        """
        keys = list(t_grids.keys())
        if not keys:
            return torch.tensor(0.0, device=self.laplacian_kernel.device)

        device = self.laplacian_kernel.device
        loss = torch.tensor(0.0, device=device)
        lap_k = self.laplacian_kernel
        n_valid = 0

        for key in keys:
            t = t_grids[key]  # (B, H, W)
            # conv2d expects (N, C, H, W)
            t_in = t.unsqueeze(1)  # (B, 1, H, W)
            lap = F.conv2d(t_in, lap_k, padding=1)
            lap_abs = lap.abs()

            if valid_mask_2d is not None:
                vm = valid_mask_2d.view(1, 1, *valid_mask_2d.shape[-2:])
                lap_abs = lap_abs * vm.float()
                denominator = max(int(vm.sum()), 1) * lap_abs.shape[0]
                loss = loss + lap_abs.sum() / denominator
            else:
                loss = loss + lap_abs.mean()

        return loss / max(len(keys), 1)

    def _compute_frac_loss(self, t_grids, T_grid, valid_mask_2d=None):
        """
        L_frac = mean_{x,y} |Σ_l t_l(x,y) - T(x,y)|
        """
        keys = list(t_grids.keys())
        if not keys:
            return torch.tensor(0.0, device=T_grid.device)

        t_sum = torch.zeros_like(T_grid).unsqueeze(0)
        for key in keys:
            t_sum = t_sum + t_grids[key]

        diff = (t_sum - T_grid.unsqueeze(0)).abs()
        if valid_mask_2d is not None:
            vm = valid_mask_2d.view(1, *valid_mask_2d.shape[-2:])
            diff = diff * vm.float()
            denominator = max(int(vm.sum()), 1) * diff.shape[0]
            return diff.sum() / denominator
        return diff.mean()

    def _compute_proportion_loss(self, p_grids, p_target_grids, valid_mask_2d=None):
        """
        v0.8.0: 岩性比例监督损失 — 将钻孔处的真实岩性比例 IDW 插值为目标网格,
        与 proportion_head 预测的比例对比。

        L_prop = (1/L) Σ_l mean|p_l_pred - p_l_target| within valid_mask

        p_grids: dict {key: (B, H, W)} — 预测比例
        p_target_grids: dict {key: (H, W)} — IDW 目标比例
        """
        keys = list(p_grids.keys())
        if not keys or not p_target_grids:
            return torch.tensor(0.0, device=next(iter(p_grids.values())).device
                               if p_grids else torch.device('cpu'))

        loss = torch.tensor(0.0, device=next(iter(p_grids.values())).device)
        n_valid = 0

        for key in keys:
            if key not in p_target_grids:
                continue
            p_pred = p_grids[key]  # (B, H, W)
            p_tgt = torch.as_tensor(p_target_grids[key],
                                    dtype=torch.float32,
                                    device=p_pred.device)  # (H, W)

            diff = (p_pred - p_tgt.unsqueeze(0)).abs()
            if valid_mask_2d is not None:
                vm = valid_mask_2d.view(1, *valid_mask_2d.shape[-2:])
                n_vm = vm.sum().clamp(min=1) * diff.shape[0]  # B × 有效像素数
                loss = loss + (diff * vm.float()).sum() / n_vm
            else:
                loss = loss + diff.mean()
            n_valid += 1

        return loss / max(n_valid, 1)

    def _compute_kl_loss(self, p_grids, p_target_grids, valid_mask_2d=None, eps=1e-8):
        """
        KL(p_target || p_pred) = Σ_l p_target_l × log(p_target_l / p_pred_l)

        以目标比例为先验分布的逐像素 KL 散度。
        """
        keys = list(p_grids.keys())
        if not keys or not p_target_grids:
            return torch.tensor(0.0, device=next(iter(p_grids.values())).device
                               if p_grids else torch.device('cpu'))

        device = next(iter(p_grids.values())).device
        p_pred_stack = torch.stack([p_grids[k] for k in keys], dim=1)  # (B, L, H, W)
        p_tgt_list = []
        for k in keys:
            if k not in p_target_grids:
                return torch.tensor(0.0, device=device)
            tgt = torch.as_tensor(p_target_grids[k], dtype=torch.float32, device=device)
            if tgt.dim() == 2:
                tgt = tgt.unsqueeze(0)  # (H,W) → (1,H,W)
            p_tgt_list.append(tgt)
        p_tgt_stack = torch.stack(p_tgt_list, dim=1)  # (1, L, H, W)

        p_pred_stack = p_pred_stack.clamp(min=eps, max=1.0 - eps)
        p_tgt_stack = p_tgt_stack.clamp(min=eps, max=1.0 - eps)

        kl = (p_tgt_stack * (p_tgt_stack.log() - p_pred_stack.log())).sum(dim=1)  # (B, H, W)

        if valid_mask_2d is not None:
            vm = valid_mask_2d.view(1, *valid_mask_2d.shape[-2:]).float()
            return (kl * vm).sum() / vm.sum().clamp(min=1)
        return kl.mean()

    def update_alpha(self):
        """委托内部 AdaptiveFocalLoss 更新 α (如果有)。"""
        if hasattr(self.cls_loss, 'update_alpha'):
            self.cls_loss.update_alpha()

    def get_alpha(self):
        if hasattr(self.cls_loss, 'get_alpha'):
            return self.cls_loss.get_alpha()
        return None


# ==============================================================================
# 三层层叠模块 (Orchestrator)
# ==============================================================================

class ThreeLayerConservation(nn.Module):
    """
    三层厚度守恒架构的端到端封装。

    用法:
      cons = ThreeLayerConservation(hole_pts, hole_T, grid_shape,
                                     lithology_keys=..., ellipsoid_grids=...,
                                     p_target_grids=...)
      T_grid = cons.layer1(grid_x, grid_y)
      p_grids, _ = cons.layer2(raw_scores)
      t_grids, _ = cons.layer3(T_grid, p_grids)

    参数:
      hole_pts: (N_holes, 2) — 钻孔网格坐标
      hole_T:   (N_holes,)  — 钻孔总厚度
      grid_shape: (H, W) — 输出网格尺寸
      lithology_keys: list[str]
      ellipsoid_grids: dict 或 None
      p_target_grids: dict {key: (H,W) ndarray} 或 None — v0.8.0 比例监督目标
    """

    def __init__(self, hole_pts, hole_T, grid_shape,
                 lithology_keys=None, ellipsoid_grids=None,
                 p_target_grids=None, p_target_valid_mask=None,
                 global_prior=None, p_target_source=None,
                 idw_power=2.0, smooth_sigma=1.5,
                 modulation_mode='additive',
                 modulation_beta=0.1):
        super(ThreeLayerConservation, self).__init__()

        self.lithology_keys = lithology_keys or LITHOLOGY_KEYS
        self.n_lithologies = len(self.lithology_keys)
        self.grid_shape = grid_shape

        # Layer 1: 总厚度场
        self.layer1 = TotalThicknessField(
            hole_pts, hole_T, grid_shape,
            power=idw_power, smooth_sigma=smooth_sigma)

        # Layer 2: 比例预测
        self.layer2 = ProportionPredictor(
            n_lithologies=self.n_lithologies,
            lithology_keys=self.lithology_keys,
            ellipsoid_grids=ellipsoid_grids,
            modulation_mode=modulation_mode,
            modulation_beta=modulation_beta)

        # Layer 3: 厚度重建
        self.layer3 = ThicknessReconstructor(
            lithology_keys=self.lithology_keys)

        # 空间比例监督目标与区域 prior 使用不同字段和损失语义。
        self.p_target_grids = {}
        self.p_target_source = p_target_source or 'unspecified'
        self.global_prior = dict(global_prior or {})
        if p_target_valid_mask is not None:
            self.register_buffer(
                'p_target_valid_mask',
                torch.from_numpy(np.asarray(p_target_valid_mask, dtype=np.float32)))
        if p_target_grids is not None:
            for key in self.lithology_keys:
                if key in p_target_grids:
                    self.register_buffer(
                        f'p_target_{key}',
                        torch.from_numpy(
                            np.asarray(p_target_grids[key], dtype=np.float32)))

    def forward(self, grid_x, grid_y, raw_scores,
                softmax_temperature=1.0):
        """
        执行完整的三层守恒正向。

        参数:
          grid_x: (W,) — X 网格坐标
          grid_y: (H,) — Y 网格坐标
          raw_scores: (B, n_lithologies, H, W) — ASPNN proportion_head 输出
          softmax_temperature: float

        返回:
          T_grid: (H, W) — 总厚度场
          p_grids: dict {key: (B, H, W)} — 岩性比例
          t_grids: dict {key: (B, H, W)} — 各岩性厚度
        """
        with torch.no_grad():
            # Layer 1: T(x,y) — 不参与梯度 (来自数据)
            T_grid = self.layer1(grid_x, grid_y)

        # Layer 2: p_l(x,y) — 训练参数在此
        p_grids, _ = self.layer2(raw_scores, temperature=softmax_temperature)

        # Layer 3: t_l = T × p_l — 纯代数
        t_grids, _ = self.layer3(T_grid, p_grids)

        return T_grid, p_grids, t_grids


# ==============================================================================
# 工厂函数: 从钻孔元数据构建 ThreeLayerConservation
# ==============================================================================

def build_conservation_from_holes(conservation_meta, grid_x, grid_y):
    """
    从 conservation_meta (voxel_meta 子字段) 构建 ThreeLayerConservation。

    参数:
      conservation_meta: dict — 来自 build_voxel_from_tabular 的输出
        必须包含:
          - 'hole_xy': dict {hole_id: (x_meters, y_meters)} — 实际投影坐标
          - 'hole_totals': dict {hole_id: T_obs} — 钻孔总厚度 (米)
        可选:
          - 'lithology_keys': list[str]
          - 'ellipsoid_grids': dict {key: (ny,nx) ndarray}
          - 'idw_power': float
          - 'smooth_sigma': float
      grid_x: (W,) ndarray — X 网格坐标 (米)
      grid_y: (H,) ndarray — Y 网格坐标 (米)

    返回:
      conservation_module: ThreeLayerConservation
      hole_data: dict — 用于后续诊断
    """
    lithology_keys = conservation_meta.get(
        'lithology_keys', LITHOLOGY_KEYS)
    ellipsoid_grids = conservation_meta.get('ellipsoid_grids', None)

    # ── 提取钻孔数据 ──
    # hole_xy 存储实际投影坐标 (x_meters, y_meters), 不是网格索引
    hole_xy_dict = conservation_meta['hole_xy']
    hole_totals_dict = conservation_meta['hole_totals']

    hole_ids = sorted(set(hole_totals_dict).intersection(hole_xy_dict))
    hole_pts_list = []
    hole_T_list = []

    for hid in hole_ids:
        hx, hy = hole_xy_dict[hid]
        hole_pts_list.append([float(hx), float(hy)])
        hole_T_list.append(float(hole_totals_dict[hid]))

    hole_pts = np.array(hole_pts_list, dtype=np.float32)
    hole_T = np.array(hole_T_list, dtype=np.float32)
    grid_shape = (len(grid_y), len(grid_x))

    print(f"  [conservation] 构建 ThreeLayerConservation: "
          f"{len(hole_ids)} 钻孔, grid={grid_shape}")

    module = ThreeLayerConservation(
        hole_pts=hole_pts,
        hole_T=hole_T,
        grid_shape=grid_shape,
        lithology_keys=lithology_keys,
        ellipsoid_grids=ellipsoid_grids,
        p_target_grids=conservation_meta.get('p_target_grids'),
        p_target_valid_mask=conservation_meta.get('p_target_valid_mask'),
        global_prior=conservation_meta.get('global_prior'),
        p_target_source=conservation_meta.get('p_target_source'),
        idw_power=conservation_meta.get('idw_power', 2.0),
        smooth_sigma=conservation_meta.get('smooth_sigma', 1.5),
        modulation_mode=conservation_meta.get('modulation_mode', 'additive'),
        modulation_beta=conservation_meta.get('modulation_beta', 0.1),
    )

    hole_data = {
        'hole_ids': hole_ids,
        'hole_pts': hole_pts,
        'hole_T': hole_T,
        'grid_shape': grid_shape,
        'grid_x': grid_x,
        'grid_y': grid_y,
    }

    return module, hole_data
