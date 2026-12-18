#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Shapley 值计算与可视化模块

基于《用于矿产前景绘图的地质约束数据驱动建模》补充材料公式:
  S13-S18: 线性回归 (OLS) Shapley 推导  →  φ_j = β̂_j * x_j
  S19-S24: GWR Shapley 推导              →  φ_ik = β_k(u_i,v_i) * x_ik
  S25-S30: ACAWLR Shapley 推导           →  sigmoid-based marginal contributions

核心实现:
  - compute_shapley_ols()       : OLS模型 Shapley (精确解)
  - compute_shapley_gwr()       : GWR模型 Shapley (精确解)
  - compute_shapley_acawlr()    : ACAWLR模型 Shapley (S25-S30, 采样近似)
  - ShapleyExplainer            : 统一解释器接口

可视化:
  - plot_shapley_summary()      : 全局特征重要性 + beeswarm
  - plot_shapley_spatial()      : Shapley值空间分布
  - plot_shapley_waterfall()    : 单个预测的瀑布图
  - plot_shapley_dependence()   : 特征值 vs Shapley值的依赖图
"""

import itertools
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from scipy.special import expit as sigmoid
import os

from ..cli_logging import vprint

import warnings


def _add_equal_colorbar(fig, mappable, ax, width='3%', pad=0.05):
    """添加与 axes 等高的色标带."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    try:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size=width, pad=pad)
        return fig.colorbar(mappable, cax=cax)
    except Exception:
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + pad, pos.y0, 0.02, pos.height])
        return fig.colorbar(mappable, cax=cax)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 特征名翻译映射
_FEATURE_NAME_CN = {
    'depth_norm': '深度(归一化)',
    'elevation_norm': '高程(归一化)',
    'dist_to_mineralization': '到矿化距离',
    'mineralization_thickness': '矿化厚度',
    'n_mineralization_segments': '矿化段数',
    'mineralized': '矿化标记',
    'au_ppm': '金品位(ppm)',
    'mag_susceptibility': '磁化率',
    'em_resistivity': '电阻率',
    'rock_type': '岩石类型',
    'alteration_index': '蚀变指数',
    'dist_to_contact': '到接触带距离',
    # 铁染/氡气 (v0.9.3)
    'dist_to_iron': '铁染距离(log1p)',
    'dist_to_radon': '氡气距离',
    'radon_value': '氡气值(IDW)',
    'dist_to_fault': '断层距离',
    'nearest_fault_dip': '最近断层倾角',
    # 碳质/还原
    'lith_carbonaceous': '碳质标记',
    'redox_index': '氧化还原指数',
    'redox_mean': '氧化还原均值',
    'redox_std': '氧化还原标准差',
    'oxidized_ratio': '氧化段比例',
    # 段厚/坐标
    'seg_thickness': '段厚度',
    'depth_from': '段顶深度',
    'depth_to': '段底深度',
    'elevation': '标高',
}
_HIDDEN_PREFIXES = ('area_',)
_STRIP_PREFIXES = {'lith_color_', 'lith_grain_', 'lith_special_', 'lith_group_'}
_HIDDEN_NAMES = {
    'dist_to_mineralization', 'mineralization_thickness', 'n_mineralization_segments',
}

# v0.9.3: 中英文对照表 — 所有英文特征名在此翻译
_FEATURE_CN_MAP = {
    # 岩性/颜色 (strip 后)
    '灰色': '灰色',
    '灰白色': '灰白色',
    '红色': '红色',
    '褐色': '褐色',
    '紫红色': '紫红色',
    '黄色': '黄色',
    '黄褐色': '黄褐色',
    '灰褐色': '灰褐色',
    '褐红色': '褐红色',
    '红棕色': '红棕色',
    '紫灰色': '紫灰色',
    '绿色': '绿色',
    '灰绿色': '灰绿色',
    '黑色': '黑色',
    '深灰色': '深灰色',
    '浅灰色': '浅灰色',
    '砂岩类': '砂岩类',
    '泥岩类': '泥岩类',
    '粉砂岩类': '粉砂岩类',
    '砾岩': '砾岩',
    '砂砾岩': '砂砾岩',
    '粗砾岩': '粗砾岩',
    '粗砂岩': '粗砂岩',
    '中砂岩': '中砂岩',
    '细砂岩': '细砂岩',
    '砂岩': '砂岩',
    '粉砂岩': '粉砂岩',
    '泥岩': '泥岩',
    '炭质泥岩': '炭质泥岩',
    '碳质泥岩': '碳质泥岩',
    '砂质泥岩': '砂质泥岩',
    '炭': '炭(碳质)',
    # 常见英文特征
    'grain_size': '粒度',
    'color': '颜色',
    'lithology': '岩性',
    'rock_type': '岩石类型',
    'alteration': '蚀变',
    'permeability': '渗透率',
    'porosity': '孔隙度',
}


def _translate_feature_name(name):
    """将英文特征名翻译为中文, 去除冗余前缀, 隐藏不需要显示的特征."""
    if name in _HIDDEN_NAMES:
        return None
    if name.startswith(_HIDDEN_PREFIXES):
        return None
    if name in _FEATURE_NAME_CN:
        return _FEATURE_NAME_CN[name]
    # lith_* 去除前缀
    for prefix in _STRIP_PREFIXES:
        if name.startswith(prefix):
            stripped = name[len(prefix):]
            return _FEATURE_CN_MAP.get(stripped, stripped)
    # 查找中英对照表
    if name in _FEATURE_CN_MAP:
        return _FEATURE_CN_MAP[name]
    # 无匹配: 返回原始名 (但警告)
    return name


def _filter_display_features(fnames):
    """返回需要显示的特征索引和翻译后名称列表."""
    display = []
    for i, fn in enumerate(fnames):
        cn = _translate_feature_name(fn)
        if cn is not None:
            display.append((i, cn))
    return display


def _display_column(explainer, feature_idx, display_values=None, expected_len=None):
    """Convert one display column to finite-safe values while retaining labels."""
    name = explainer.feature_names[feature_idx]
    raw = None
    if isinstance(display_values, pd.DataFrame) and name in display_values.columns:
        raw = display_values[name]
    elif display_values is not None:
        arr = np.asarray(display_values, dtype=object)
        if arr.ndim == 2 and arr.shape[1] > feature_idx:
            raw = pd.Series(arr[:, feature_idx])
    if raw is None or (expected_len is not None and len(raw) != expected_len):
        values = np.asarray(explainer.X[:, feature_idx], dtype=np.float64)
        return values, False, {}, True

    series = pd.Series(raw).reset_index(drop=True)
    if pd.api.types.is_bool_dtype(series.dtype):
        values = series.astype(float).to_numpy()
        return values, True, {0.0: 'False', 1.0: 'True'}, False
    numeric = pd.to_numeric(series, errors='coerce')
    nonempty = series.notna() & series.astype('string').str.strip().ne('')
    invalid_numeric = nonempty & numeric.isna()
    if not invalid_numeric.any():
        values = numeric.to_numpy(dtype=float)
        return values, False, {}, False
    labels = series.astype('string').fillna('<missing>')
    categories = sorted(labels.unique().tolist())
    codes = labels.map({label: i for i, label in enumerate(categories)}).to_numpy(float)
    return codes, True, {float(i): label for i, label in enumerate(categories)}, False


def _display_matrix(explainer, display_values=None):
    return [_display_column(explainer, i, display_values, len(explainer.X))
            for i in range(len(explainer.feature_names))]


def _numeric_model_matrix(X, label='X'):
    try:
        arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label} 必须是二维且全部有限的数值矩阵') from exc
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError(f'{label} 必须是二维且全部有限的数值矩阵')
    return arr.astype(np.float32)


# ============================================================================
# Part 1: Shapley Value Computation (S13-S30)
# ============================================================================

def compute_shapley_ols(beta, X, feature_names=None):
    """
    线性回归 Shapley 值 (公式 S13–S18).

    推导结果: φ_j = β̂_j * x_j

    参数:
      beta: (p+1,) OLS系数 [β₀, β₁, ..., βₚ]
      X: (n, p) 特征矩阵 (不含截距列)
      feature_names: list of str 特征名

    返回:
      shap_values: (n, p) 每个样本每个特征的 Shapley 值
      base_value: float 基准值 (截距 β₀ 的平均贡献)
      feature_names: list
    """
    n, p = X.shape
    if feature_names is None:
        feature_names = [f'x{i}' for i in range(p)]

    # S18: φ_j = β̂_j * x_j
    shap_values = X * beta[1:p+1]  # (n, p)

    # 截距作为 base_value (S14: β̂₀ = baseline prediction)
    base_value = beta[0]

    return shap_values, base_value, list(feature_names)


def compute_shapley_gwr(spatial_betas, X, feature_names=None):
    """
    GWR Shapley 值 (公式 S19–S24).

    推导结果: φ_ik = β_k(u_i, v_i) * x_ik

    对于 GWR, 回归系数随空间位置变化。每个样本点 i 有自己的一组系数。

    参数:
      spatial_betas: (n, p+1) 每个样本点的 [β_i0, β_i1, ..., β_ip]
      X: (n, p) 特征矩阵
      feature_names: list of str

    返回:
      shap_values: (n, p) 每个样本每个特征的 Shapley 值
      base_values: (n,) 每个样本的基准值 (本地截距)
      feature_names: list
    """
    n, p = X.shape
    if feature_names is None:
        feature_names = [f'x{i}' for i in range(p)]

    # S24: φ_ik = β_k(u_i, v_i) * x_ik
    shap_values = X * spatial_betas[:, 1:p+1]  # (n, p)

    # S21: 截距 β₀(u_i, v_i) 是本地基准值
    base_values = spatial_betas[:, 0]  # (n,)

    return shap_values, base_values, list(feature_names)


def _model_logits(model, X, spatial_coords, aniso_encoding=None,
                  prior_probability=None, prior_available=None):
    """Run the current model contract without legacy attention gates."""
    import torch
    kwargs = {'return_logits': True}
    if aniso_encoding is not None:
        kwargs['aniso_encoding'] = aniso_encoding
    if prior_probability is not None:
        kwargs['prior_probability'] = prior_probability
    if prior_available is not None:
        kwargs['prior_available'] = prior_available
    try:
        out = model(X, spatial_coords, **kwargs)
    except TypeError:
        for key in ('aniso_encoding', 'prior_probability', 'prior_available'):
            kwargs.pop(key, None)
        out = model(X, spatial_coords, **kwargs)
    if isinstance(out, tuple):
        out = out[0]
    return out.reshape(-1)


def compute_shapley_acawlr(model, X, spatial_coords, feature_names=None,
                            n_samples=200, aniso_encoding=None,
                            prior_probability=None, prior_available=None,
                            seed=42):
    """Probability-space permutation Shapley with row-specific conditions.

    Only tabular features are permuted; each row keeps its spatial, anisotropy,
    and prior conditions. This is a Monte-Carlo permutation estimate, not a
    leave-one-feature-out rescaling.
    """
    import torch
    X = np.asarray(X, dtype=np.float32)
    spatial_coords = np.asarray(spatial_coords, dtype=np.float32)
    if X.ndim != 2 or spatial_coords.ndim != 2 or len(X) != len(spatial_coords):
        raise ValueError('X and spatial_coords must be aligned 2-D arrays')
    n, p = X.shape
    feature_names = list(feature_names or [f'x{i}' for i in range(p)])
    if len(feature_names) != p:
        raise ValueError('feature_names length must match X columns')

    def aligned(value, dtype=np.float32):
        if value is None:
            return None
        value = np.asarray(value, dtype=dtype)
        if value.ndim == 1:
            value = value[:, None]
        if value.shape[0] != n:
            raise ValueError('conditioning arrays must align with X')
        return value

    aniso_encoding = aligned(aniso_encoding)
    prior_probability = aligned(prior_probability)
    prior_available = aligned(prior_available, dtype=bool)
    device = next(model.parameters()).device
    model.eval()
    rng = np.random.RandomState(seed)
    shap_values = np.zeros((n, p), dtype=np.float64)
    base_values = np.zeros(n, dtype=np.float64)
    with torch.no_grad():
        for i in range(n):
            x = torch.as_tensor(X[i:i + 1], device=device)
            s = torch.as_tensor(spatial_coords[i:i + 1], device=device)
            a = (torch.as_tensor(aniso_encoding[i:i + 1], device=device)
                 if aniso_encoding is not None else None)
            prior = (torch.as_tensor(prior_probability[i:i + 1], device=device)
                     if prior_probability is not None else None)
            available = (torch.as_tensor(prior_available[i:i + 1], device=device)
                         if prior_available is not None else None)
            state = torch.zeros_like(x)
            base = torch.sigmoid(_model_logits(
                model, state, s, a, prior, available)[0])
            base_values[i] = float(base.cpu())
            for _ in range(max(1, int(n_samples))):
                state.zero_()
                previous = base
                for k in rng.permutation(p):
                    state[:, k] = x[:, k]
                    current = torch.sigmoid(_model_logits(
                        model, state, s, a, prior, available)[0])
                    shap_values[i, k] += float((current - previous).cpu())
                    previous = current
            shap_values[i] /= max(1, int(n_samples))
    return shap_values, base_values, feature_names


def compute_shapley_acawlr_legacy(model, X, spatial_coords, feature_names=None,
                                   n_samples=200):
    """
    ACAWLR Shapley 值 (公式 S25–S30).

    由于 ACAWLR 使用 sigmoid 非线性, Shapley 值通过采样近似计算。
    对每个样本, 随机采样特征排列, 计算加入各特征前后的 sigmoid 概率变化。

    S29 边际贡献:
      Δφ_k = σ(z_{S ∪ {k}}) - σ(z_S)
    其中 z_S = β₀ + Σ_{j∈S} w_j x_j  (logit before sigmoid)

    参数:
      model: ACAWLR_Tabular (已训练)
      X: (n, p) 特征矩阵
      spatial_coords: (n, d) 空间坐标
      feature_names: list of str
      n_samples: 每个样本的排列采样数 (越大越精确, 200 折中)

    返回:
      shap_values: (n, p) 概率空间中的 Shapley 值
      base_value: (n,) 基准值 (所有特征置零时的预测概率)
      feature_names: list
    """
    import torch

    n, p = X.shape
    if feature_names is None:
        feature_names = [f'x{i}' for i in range(p)]

    device = next(model.parameters()).device
    model.eval()

    shap_values = np.zeros((n, p), dtype=np.float64)
    base_values = np.zeros(n, dtype=np.float64)

    # 获取基准预测 (所有特征=0 时的概率)
    X_zero = np.zeros((1, p), dtype=np.float32)
    s_zero = spatial_coords[:1].astype(np.float32)

    with torch.no_grad():
        base_prob = model(
            torch.tensor(X_zero).to(device),
            torch.tensor(s_zero).to(device)
        ).cpu().numpy().item()
    base_values[:] = base_prob

    # 对每个样本计算 Shapley 值
    for i in range(n):
        x_i = X[i:i+1].astype(np.float32)
        s_i = spatial_coords[i:i+1].astype(np.float32)

        # 获取各特征的权重 (用于计算 logit 中各特征的贡献)
        with torch.no_grad():
            weights = model.spatial_weight_net(
                torch.tensor(s_i).to(device)
            ).cpu().numpy().flatten()
        feature_weights = weights[:p]  # (p,)
        bias = weights[p] if len(weights) > p else 0.0

        # S26-S30: 在 logit 空间中, 每个特征的线性贡献 = w_k * x_k
        # Shapley for sigmoid: Δσ = σ(z + w_k x_k) - σ(z)
        contributions = feature_weights * X[i]  # (p,) in logit space

        # 通过采样排列近似 Shapley 值
        for _ in range(n_samples):
            perm = np.random.permutation(p)
            z_without = bias  # logit without any feature
            for k_idx, k in enumerate(perm):
                wkxk = contributions[k]
                z_with = z_without + wkxk

                # S29: marginal in probability space
                prob_without = sigmoid(z_without)
                prob_with = sigmoid(z_with)

                shap_values[i, k] += (prob_with - prob_without)

                z_without = z_with  # include k in the set going forward

        shap_values[i] /= n_samples

    return shap_values, base_values, list(feature_names)


def compute_acawlr_shapley_fast(model, X, spatial_coords, feature_names=None):
    """
    ACAWLR Shapley 近似快速版。

    利用 ACAWLR_Tabular 的线性特性: logit = Σ_k w_k(x,y,z) · x_k + b(x,y,z)
    在 logit 空间中, 特征贡献是线性的 (类似线性回归)。

    S26-S28: 在线性 logit 中, 每个特征对 logit 的贡献是 w_k * x_k
    S30: sigmoid(logit_S) - sigmoid(logit_S - w_k*x_k) 作为近似 Shapley

    快速近似: 取平均边际贡献 = σ(logit_all) · (1-σ(logit_all)) · w_k · x_k
    (sigmoid 的 Taylor 展开一阶近似)

    参数:
      model: ACAWLR_Tabular
      X: (n, p) 特征矩阵
      spatial_coords: (n, d) 空间坐标
      feature_names: list

    返回:
      shap_values: (n, p) Shapley 值
      base_values: (n,) 基准值
      feature_names: list
    """
    import torch

    n, p = X.shape
    if feature_names is None:
        feature_names = [f'x{i}' for i in range(p)]

    device = next(model.parameters()).device
    model.eval()

    X_t = torch.tensor(X.astype(np.float32)).to(device)
    S_t = torch.tensor(spatial_coords.astype(np.float32)).to(device)

    with torch.no_grad():
        # v0.9.1: 检测 GeologicalGNNWR 并适配
        is_geological = hasattr(model, 'geo_attention_gate')

        if is_geological:
            # GeologicalGNNWR: 需要 aniso_encoding — 填零
            aniso_dim = getattr(model.spatial_weight_net, 'spatial_dim', 3) - 3
            if aniso_dim < 0:
                aniso_dim = 8  # fallback
            aniso_zero = torch.zeros(n, aniso_dim, device=device)
            prospect_zero = torch.zeros(n, 1, device=device)

            logits = model(X_t, S_t, aniso_zero,
                           aspnn_prospect=prospect_zero,
                           return_logits=True)

            # 获取有效权重: spatial_weight_net(增强坐标) × attention_gate
            enhanced_S = torch.cat([S_t, aniso_zero], dim=1)
            raw_weights = model.spatial_weight_net(enhanced_S).cpu().numpy()
            raw_w = raw_weights[:, :p]
            raw_b = raw_weights[:, p]

            attn = model.geo_attention_gate(X_t, aniso_zero, prospect_zero)
            attn_np = attn.cpu().numpy()
            feature_weights = raw_w * attn_np
            biases = raw_b + float(model.effective_anchor_scale().detach().cpu()) * prospect_zero.cpu().numpy()[:, 0]
        else:
            # ACAWLR_Tabular / ACAWLR_Voxel: 标准调用
            logits = model(X_t, S_t, return_logits=True)
            weights_all = model.spatial_weight_net(S_t).cpu().numpy()
            feature_weights = weights_all[:, :p]
            biases = weights_all[:, p]

        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        base_probs = sigmoid(biases)

    # S30 精确计算: 对每个特征, 计算去掉它后的 sigmoid 变化
    logits_np = logits.cpu().numpy().flatten()
    contributions = feature_weights * X  # (n, p) in logit space

    # 精确 Shapley: φ_k = σ(z_all) - σ(z_all - w_k x_k)
    shap_values = np.zeros((n, p), dtype=np.float64)
    for k in range(p):
        logit_without_k = logits_np - contributions[:, k]
        prob_without_k = sigmoid(logit_without_k)
        shap_values[:, k] = probs - prob_without_k  # (n,)

    # 重新归一化到总和 = prob - base_prob
    shap_sum = shap_values.sum(axis=1, keepdims=True)  # (n, 1)
    target_sum = (probs - base_probs).reshape(-1, 1)    # (n, 1)
    mask_1d = (np.abs(shap_sum) > 1e-10).flatten()      # (n,)
    if mask_1d.any():
        ratio = np.ones_like(shap_sum)
        ratio[mask_1d] = target_sum[mask_1d] / shap_sum[mask_1d]
        shap_values *= ratio  # (n, p) * (n, 1)

    return shap_values, base_probs, list(feature_names)


# ============================================================================
# Part 1b: 岩性段厚度对矿体的 Shapley 归因 (v0.9.2)
# ============================================================================
# 主 GNNWR 表格模型的输入特征不含分岩性厚度通道 (thick_mudstone/siltstone/sandstone
# 是体素级通道, 超出 n_features), 因此 compute_acawlr_shapley_fast 无法直接归因。
# 这里在高值体素上拟合一个岭回归: ore_prob ≈ Σ_k β_k · thick_lith_k + b,
# 用线性 Shapley φ_ik = β_k · (x_ik - mean_k) 量化每种岩性段厚度对矿体概率的边际贡献。

def compute_lith_thickness_shapley(thick_lith, ore_prob, feature_names=None,
                                   alpha=1.0):
    """
    岩性段厚度 → 矿体概率 的 Shapley 归因 (辅助岭回归)。

    参数:
      thick_lith: (n, K) 各高值体素处分岩性段厚度 (体素厚度场值, 已平滑/log1p)
      ore_prob: (n,) 矿体概率 (GNNWR 预测或 ASPNN 前景)
      feature_names: list[str], 长度 K
      alpha: 岭回归正则系数

    返回:
      shap_values: (n, K) 每个岩性厚度对矿体概率的 Shapley 贡献
      coef: (K,) 标准化空间下的回归系数 (正=促矿, 负=抑矿)
      feature_names: list[str]
    """
    from sklearn.linear_model import Ridge

    X = np.asarray(thick_lith, dtype=np.float64)
    y = np.asarray(ore_prob, dtype=np.float64).ravel()
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f'thick_lith/ore_prob shape mismatch: {X.shape}, {y.shape}')
    finite = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[finite], y[finite]
    if len(X) < 2 or np.unique(y).size < 2:
        raise ValueError('厚度归因需要至少两个有限样本且 ore_prob 具有变化')
    n, K = X.shape
    if feature_names is None:
        feature_names = [f'lith_thick_{i}' for i in range(K)]

    # 标准化 (恒定列置 std=1 防爆炸)
    x_mean = X.mean(axis=0)
    x_std = X.std(axis=0)
    x_std_safe = np.where(x_std < 1e-8, 1.0, x_std)
    Xs = (X - x_mean) / x_std_safe
    y_centered = y - y.mean()

    ridge = Ridge(alpha=alpha)
    ridge.fit(Xs, y_centered)
    coef = ridge.coef_  # (K,)

    # 线性 Shapley (中心化): φ_ik = β_k · x_ik_standardized
    shap_values = Xs * coef[None, :]
    return shap_values, coef, list(feature_names)


def plot_lith_thickness_shapley(thick_lith, ore_prob, spatial_coords,
                                feature_names, save_dir,
                                prefix='ore_lith_'):
    """
    绘制岩性段厚度对矿体影响的 Shapley 图:
      1. 摘要条形图 — 各岩性段厚度 mean|Shapley| + 正负方向 (促矿/抑矿)
      2. 空间散点图 — 各岩性厚度 Shapley 值的 XY 分布
      3. 依赖图 — 厚度值 vs Shapley 值

    返回保存的文件路径列表。
    """
    os.makedirs(save_dir, exist_ok=True)
    X = np.asarray(thick_lith, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(ore_prob, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f'thick_lith/ore_prob shape mismatch: {X.shape}, {y.shape}')
    finite = np.isfinite(X).all(axis=1) & np.isfinite(y)
    if finite.sum() < 2 or np.unique(y[finite]).size < 2:
        raise ValueError('厚度归因需要至少两个有限样本且 ore_prob 具有变化')
    X = X[finite]
    y = np.clip(y[finite], 0.0, 1.0)
    shap_values, coef, fnames = compute_lith_thickness_shapley(
        X, y, feature_names)
    n, K = shap_values.shape
    importance = np.abs(shap_values).mean(axis=0)
    ore_prob = y
    saved = []

    # 中文岩性名
    _cn = {'thick_mudstone': '泥岩段厚度', 'thick_siltstone': '粉砂岩段厚度',
           'thick_sandstone': '砂岩段厚度'}
    labels = [_cn.get(f, f) for f in fnames]

    # ── 1. 摘要条形图 (带正负方向) ──
    fig, ax = plt.subplots(figsize=(9, max(4, 2 + K * 0.8)))
    mean_shap = shap_values.mean(axis=0)  # 正=促矿, 负=抑矿
    order = np.argsort(importance)
    colors = ['#d62728' if v >= 0 else '#1f77b4' for v in mean_shap[order]]
    ax.barh(range(K), mean_shap[order], color=colors, edgecolor='gray', linewidth=0.5)
    ax.set_yticks(range(K))
    ax.set_yticklabels([labels[i] for i in order])
    ax.axvline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.6)
    ax.set_xlabel('mean(Shapley)  [红=促矿, 蓝=抑矿]', fontsize=11)
    ax.set_title('岩性段厚度对矿体的影响 (Shapley 归因)\n'
                 f'[高值体素 n={n}, 岭回归 β 标准化]', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    for rank, i in enumerate(order):
        ax.text(mean_shap[i] + (0.02 * (abs(mean_shap).max() or 1)) * (1 if mean_shap[i] >= 0 else -1),
                rank, f'β={coef[i]:+.3f}', va='center', fontsize=9,
                ha='left' if mean_shap[i] >= 0 else 'right')
    plt.tight_layout()
    p1 = os.path.join(save_dir, f'{prefix}lith_thickness_shapley_summary.png')
    fig.savefig(p1, dpi=150, bbox_inches='tight')
    plt.close(fig)
    saved.append(p1)
    vprint(f"  [shapley] 岩性厚度归因摘要图: {p1}")

    # ── 2. 空间散点图 (各岩性厚度 Shapley 的 XY 分布) ──
    sp = np.asarray(spatial_coords)
    if sp.ndim == 2 and sp.shape[0] == n and sp.shape[1] >= 2:
        fig, axes = plt.subplots(1, K, figsize=(6 * K, 5), squeeze=False)
        for k in range(K):
            ax = axes[0, k]
            sc = ax.scatter(sp[:, 0], sp[:, 1], c=shap_values[:, k],
                            cmap='RdBu_r', s=8, alpha=0.7, edgecolors='none')
            ax.set_title(f'{labels[k]}\nShapley (促矿↑/抑矿↓)', fontsize=11)
            ax.set_xlabel('X'); ax.set_ylabel('Y')
            from matplotlib.ticker import ScalarFormatter
            ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            ax.grid(True, alpha=0.3)
            _add_equal_colorbar(fig, sc, ax)
        plt.suptitle('岩性段厚度 Shapley 值空间分布 (高值体素)', fontsize=13, fontweight='bold')
        plt.tight_layout()
        p2 = os.path.join(save_dir, f'{prefix}lith_thickness_shapley_spatial.png')
        fig.savefig(p2, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved.append(p2)
        vprint(f"  [shapley] 岩性厚度归因空间图: {p2}")

    # ── 3. 依赖图 (厚度值 vs Shapley) ──
    fig, axes = plt.subplots(1, K, figsize=(6 * K, 4.5), squeeze=False)
    for k in range(K):
        ax = axes[0, k]
        ax.scatter(X[:, k], shap_values[:, k], c=ore_prob, cmap='YlOrRd',
                   s=8, alpha=0.7, edgecolors='none')
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.6)
        ax.set_xlabel(labels[k])
        ax.set_ylabel('Shapley value')
        from matplotlib.ticker import ScalarFormatter
        ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.set_title(f'{labels[k]} 依赖图', fontsize=11)
        ax.grid(True, alpha=0.3)
    plt.suptitle('岩性段厚度 → Shapley 依赖图 (颜色=矿体概率)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    p3 = os.path.join(save_dir, f'{prefix}lith_thickness_shapley_dependence.png')
    fig.savefig(p3, dpi=150, bbox_inches='tight')
    plt.close(fig)
    saved.append(p3)
    vprint(f"  [shapley] 岩性厚度归因依赖图: {p3}")

    # 打印归因结论
    _dir = {k: ('促矿' if coef[k] > 0 else '抑矿') for k in range(K)}
    vprint(f"  [shapley] 岩性厚度归因: " + ', '.join(
        f'{labels[k]}(β={coef[k]:+.3f},{_dir[k]})' for k in range(K)))
    return saved


# ============================================================================
# Part 2: Unified Explainer
# ============================================================================

class ShapleyExplainer:
    """
    统一的 Shapley 值解释器。

    支持三种模型:
      - 'ols':    线性回归 (S18)
      - 'gwr':    GWR (S24)
      - 'acawlr': ACAWLR (S30)
      - 'acawlr_fast': ACAWLR 快速近似
    """

    def __init__(self, model_type='acawlr'):
        self.model_type = model_type
        self.shap_values = None
        self.base_values = None
        self.feature_names = None
        self.X = None
        self.spatial = None

    def fit(self, model, X, spatial_coords=None, feature_names=None, **kwargs):
        """
        计算 Shapley 值。

        参数:
          model: 模型 (OLS: ndarray beta; GWR: ndarray spatial_betas;
                 ACAWLR: ACAWLR_Tabular nn.Module)
          X: (n, p) 特征矩阵
          spatial_coords: (n, d) 空间坐标 (GWR/ACAWLR 需要)
          feature_names: 特征名列表
        """
        self.X = _numeric_model_matrix(X, 'Shapley模型输入 X')
        self.spatial = (None if spatial_coords is None else
                        _numeric_model_matrix(spatial_coords, 'Shapley空间输入'))

        if self.model_type == 'ols':
            self.shap_values, self.base_values, self.feature_names = \
                compute_shapley_ols(model, X, feature_names)

        elif self.model_type == 'gwr':
            self.shap_values, self.base_values, self.feature_names = \
                compute_shapley_gwr(model, X, feature_names)

        elif self.model_type == 'acawlr':
            n_samples = kwargs.get('n_samples', 200)
            self.shap_values, self.base_values, self.feature_names = \
                compute_shapley_acawlr(model, X, spatial_coords, feature_names,
                                       n_samples=n_samples,
                                       aniso_encoding=kwargs.get('aniso_encoding'),
                                       prior_probability=kwargs.get('prior_probability'),
                                       prior_available=kwargs.get('prior_available'),
                                       seed=kwargs.get('seed', 42))

        elif self.model_type == 'acawlr_legacy':
            n_samples = kwargs.get('n_samples', 200)
            self.shap_values, self.base_values, self.feature_names = \
                compute_shapley_acawlr_legacy(model, X, spatial_coords, feature_names,
                                              n_samples=n_samples)

        elif self.model_type == 'acawlr_fast':
            self.shap_values, self.base_values, self.feature_names = \
                compute_shapley_acawlr(model, X, spatial_coords, feature_names,
                                       n_samples=kwargs.get('n_samples', 64),
                                       aniso_encoding=kwargs.get('aniso_encoding'),
                                       prior_probability=kwargs.get('prior_probability'),
                                       prior_available=kwargs.get('prior_available'),
                                       seed=kwargs.get('seed', 42))

        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        return self

    def global_importance(self):
        """返回全局特征重要性 (Shapley 绝对值均值)."""
        return np.abs(self.shap_values).mean(axis=0)

    def mineralization_importance(self, y_true):
        """Return mean absolute attribution for an explicit binary mask."""
        if y_true is None:
            return self.global_importance()
        mask = np.asarray(y_true).reshape(-1)
        if len(mask) != len(self.shap_values):
            raise ValueError('y_true length must match explanation rows')
        if not np.all(np.isin(mask[~pd.isna(mask)], [0, 1, False, True])):
            raise ValueError('y_true must be a binary label; screening probabilities are not labels')
        mask = mask.astype(bool)
        if not mask.any():
            return np.zeros(self.shap_values.shape[1])
        return np.abs(self.shap_values[mask]).mean(axis=0)


    def summary(self):
        """打印特征重要性排序 (翻译+过滤)."""
        importance = self.global_importance()
        display = _filter_display_features(self.feature_names)
        if not display:
            return
        display_idx = [d[0] for d in display]
        display_names = [d[1] for d in display]
        display_imp = importance[display_idx]
        order = np.argsort(-display_imp)
        vprint(f"\n  Shapley 特征重要性 ({self.model_type.upper()}):")
        vprint(f"  {'特征':<20s} {'|Shap|':>10s}  {'排名':>5s}")
        vprint(f"  {'-'*35}")
        for rank, i in enumerate(order):
            idx = display_idx[i]
            name = display_names[i]
            vprint(f"  {name:<20s} {importance[idx]:10.4f}  {rank+1:5d}")


# ============================================================================
# Part 3: Visualization
# ============================================================================

def plot_shapley_summary(explainer, save_dir='./figures', prefix='', y_true=None,
                         display_values=None):
    """
    Shapley 摘要图: 矿化特异性重要性 + beeswarm 分布。

    左侧: 水平条形图 (矿化样本 mean |Shapley|)
    右侧: beeswarm 散点 (每个特征的所有样本 Shapley 值分布)

    参数:
      explainer: ShapleyExplainer (已 fit)
      save_dir: 保存目录
      prefix: 文件名前缀
      y_true: (N,) 真实标签, 用于计算矿化特异性重要性。若为 None 则使用全局重要性。
    """
    os.makedirs(save_dir, exist_ok=True)
    sv = explainer.shap_values
    fnames = explainer.feature_names
    n, p = sv.shape

    # 矿化特异性重要性
    if y_true is not None:
        importance = explainer.mineralization_importance(y_true)
    else:
        importance = np.abs(sv).mean(axis=0)
    order = np.argsort(importance)

    # 过滤+翻译特征名
    display = _filter_display_features(fnames)
    display_idx = [d[0] for d in display]
    display_names = [d[1] for d in display]
    # 按重要性排序 (仅显示特征)
    display_importance = importance[display_idx]
    display_order = np.argsort(display_importance)
    ordered_idx = [display_idx[i] for i in display_order]
    ordered_names = [display_names[i] for i in display_order]
    p_display = len(ordered_idx)

    fig, axes = plt.subplots(1, 2, figsize=(16, max(5, 3 + p_display * 0.3)))

    # ── 左: 全局重要性 ──
    imp_vals = importance[ordered_idx]
    imp_colors = plt.cm.RdYlGn(imp_vals / imp_vals.max() if imp_vals.max() > 0 else 1)
    axes[0].barh(range(p_display), imp_vals, color=imp_colors, edgecolor='gray', linewidth=0.5)
    axes[0].set_yticks(range(p_display))
    axes[0].set_yticklabels(ordered_names)
    axes[0].set_xlabel('mean(|Shapley value|)', fontsize=11)
    axes[0].set_title('Mineralization Feature Importance', fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='x')

    explainer._display_values = display_values
    display_columns = _display_matrix(explainer, display_values)
    # ── 右: beeswarm ──
    for rank, feat_idx in enumerate(ordered_idx):
        vals = sv[:, feat_idx]
        feature_values = display_columns[feat_idx][0]
        finite = np.isfinite(vals) & np.isfinite(feature_values)
        if not finite.any():
            continue
        vals = vals[finite]
        feature_values = feature_values[finite]
        x_norm = (feature_values - feature_values.min()) / \
                 (feature_values.max() - feature_values.min() + 1e-8)
        offsets = np.random.uniform(-0.35, 0.35, len(vals))
        scatter = axes[1].scatter(vals, rank + offsets, c=x_norm,
                                  cmap='RdBu_r', s=3, alpha=0.6,
                                  edgecolors='none', vmin=0, vmax=1)
    axes[1].set_yticks(range(p_display))
    axes[1].set_yticklabels(ordered_names)
    axes[1].axvline(x=0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Shapley value', fontsize=11)
    axes[1].set_title('Shapley Value Distribution', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='x')
    if p_display > 0:
        cbar = _add_equal_colorbar(fig, scatter, axes[1])
        cbar.set_label('Feature value (normalized)', fontsize=9)

    plt.tight_layout()
    fname = os.path.join(save_dir, f'{prefix}shapley_summary.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [shapley] 摘要图已保存: {fname}")
    return fname


def aggregate_shapley_by_hole(shap_values, data, feature_idx, value='signed_weighted_mean'):
    """Aggregate segment contributions to composite-hole contributions."""
    frame = data.reset_index(drop=True).copy()
    phi = np.asarray(shap_values)[:, feature_idx].reshape(-1)
    if len(frame) != len(phi):
        raise ValueError('data and shap_values row counts differ')
    area = frame['mining_area'].astype(str) if 'mining_area' in frame else pd.Series('all', index=frame.index)
    hole = frame['hole_id'].astype(str) if 'hole_id' in frame else pd.Series(np.arange(len(frame)), index=frame.index)
    if 'seg_thickness' in frame:
        thickness = np.abs(pd.to_numeric(frame['seg_thickness'], errors='coerce').to_numpy(float))
    elif {'depth_from', 'depth_to'} <= set(frame):
        thickness = np.abs(pd.to_numeric(frame['depth_to'], errors='coerce').to_numpy(float) -
                           pd.to_numeric(frame['depth_from'], errors='coerce').to_numpy(float))
    else:
        thickness = np.ones(len(frame), dtype=float)
    thickness = np.where(np.isfinite(thickness) & (thickness > 0), thickness, 1.0)
    work = pd.DataFrame({'mining_area': area, 'hole_id': hole, 'phi': phi,
                         'thickness': thickness, 'x': frame.get('x', np.nan),
                         'y': frame.get('y', np.nan)})
    rows = []
    for key, g in work.groupby(['mining_area', 'hole_id'], sort=True):
        tw = float(g['thickness'].sum())
        rows.append({'mining_area': key[0], 'hole_id': key[1],
                     'x': float(pd.to_numeric(g['x'], errors='coerce').mean()),
                     'y': float(pd.to_numeric(g['y'], errors='coerce').mean()),
                     'n_segments': int(len(g)), 'total_thickness_m': tw,
                     'signed_total': float((g['thickness'] * g['phi']).sum()),
                     'signed_weighted_mean': float((g['thickness'] * g['phi']).sum() / max(tw, 1e-12)),
                     'magnitude_weighted_mean': float((g['thickness'] * g['phi'].abs()).sum() / max(tw, 1e-12))})
    result = pd.DataFrame(rows)
    if value not in result:
        raise ValueError(f'unknown aggregate value: {value}')
    return result


def robust_symmetric_limit(values, quantile=0.99, minimum=1e-6):
    values = np.asarray(values, dtype=float)
    values = np.abs(values[np.isfinite(values)])
    return max(float(np.quantile(values, quantile)) if values.size else 0.0, minimum)


def plot_shapley_spatial(explainer, spatial_coords, feature_idx=0,
                          save_dir='./figures', prefix='', display_values=None,
                          spatial_data=None, shared_limit=None,
                          aggregate_value='signed_weighted_mean'):
    """
    Shapley 值空间分布图。

    在地图/平面上展示每个特征 Shapley 值的地理变异。
    XY轴使用实际地理坐标 (米), 不采用科学计数法。

    参数:
      explainer: ShapleyExplainer
      spatial_coords: (n, 2) 或 (n, 3) 实际空间坐标 (x, y, 单位: 米)
      feature_idx: 要展示的特征索引 (0-based)
      save_dir: 保存目录
      prefix: 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)
    sv = explainer.shap_values
    fname = explainer.feature_names[feature_idx]
    fname_cn = _translate_feature_name(fname) or fname
    vals = sv[:, feature_idx]
    if spatial_data is not None:
        agg = aggregate_shapley_by_hole(sv, spatial_data, feature_idx, aggregate_value)
        spatial_coords = agg[['x', 'y']].to_numpy(float)
        vals = agg[aggregate_value].to_numpy(float)
        raw_display, is_cat, labels, _ = _display_column(
            explainer, feature_idx, display_values, len(spatial_data))
        if len(raw_display) == len(spatial_data):
            keys = pd.DataFrame({
                'mining_area': spatial_data.get('mining_area', 'all').astype(str),
                'hole_id': spatial_data.get('hole_id', np.arange(len(spatial_data))).astype(str),
                'value': raw_display,
            })
            display_values = keys.groupby(['mining_area', 'hole_id'], sort=False)['value'].first().to_numpy(float)
        else:
            display_values = raw_display

    if shared_limit is None:
        shared_limit = robust_symmetric_limit(vals)
    else:
        shared_limit = max(float(shared_limit), 1e-6)

    fig, axes = plt.subplots(2, 1, figsize=(12, 16))

    # ── 上: Shapley 值空间分布 ──
    from matplotlib.colors import TwoSlopeNorm
    sc1 = axes[0].scatter(spatial_coords[:, 0], spatial_coords[:, 1],
                          c=np.clip(vals, -shared_limit, shared_limit), cmap='RdBu_r', s=45,
                          edgecolors='black', linewidth=0.3,
                          norm=TwoSlopeNorm(vmin=-shared_limit, vcenter=0.0,
                                            vmax=shared_limit))
    axes[0].set_xlabel('X', fontsize=11)
    axes[0].set_ylabel('Y', fontsize=11)
    from matplotlib.ticker import FormatStrFormatter
    axes[0].xaxis.set_major_formatter(FormatStrFormatter('%d'))
    axes[0].yaxis.set_major_formatter(FormatStrFormatter('%d'))
    fname_display = _translate_feature_name(fname) or fname
    axes[0].set_title(f'Shapley value: {fname_cn} [孔级聚合, ±{shared_limit:.4g}]', fontsize=12, fontweight='bold')
    axes[0].set_aspect('equal')
    cbar1 = _add_equal_colorbar(fig, sc1, axes[0])
    cbar1.set_label('Shapley value', fontsize=9)

    # ── 下: 特征值空间分布 ──
    feat_vals = (np.asarray(display_values, dtype=float)
                 if display_values is not None else explainer.X[:, feature_idx])
    if spatial_data is not None and len(feat_vals) != len(spatial_coords):
        raise ValueError('display_values must align with aggregated holes')
    sc2 = axes[1].scatter(spatial_coords[:, 0], spatial_coords[:, 1],
                          c=feat_vals, cmap='viridis', s=45, edgecolors='black',
                          linewidth=0.3)
    axes[1].set_xlabel('X', fontsize=11)
    axes[1].set_ylabel('Y', fontsize=11)
    axes[1].xaxis.set_major_formatter(FormatStrFormatter('%d'))
    axes[1].yaxis.set_major_formatter(FormatStrFormatter('%d'))
    axes[1].set_title(f'Feature Value: {fname_display}', fontsize=12, fontweight='bold')
    axes[1].set_aspect('equal')
    cbar2 = _add_equal_colorbar(fig, sc2, axes[1])
    cbar2.set_label('Feature value', fontsize=9)

    plt.tight_layout()
    fname_out = os.path.join(save_dir, f'{prefix}shapley_spatial_{fname}.png')
    fig.savefig(fname_out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [shapley] 空间分布图已保存: {fname_out}")
    return fname_out


def plot_shapley_waterfall(explainer, sample_idx=0, save_dir='./figures', prefix=''):
    """
    单个预测的瀑布图 (Waterfall Plot)。

    展示每个特征如何将基准预测推高或拉低到最终的预测值。

    参数:
      explainer: ShapleyExplainer
      sample_idx: 样本索引
      save_dir: 保存目录
      prefix: 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)
    sv = explainer.shap_values[sample_idx]
    if isinstance(explainer.base_values, np.ndarray) and explainer.base_values.ndim == 1:
        base_val = explainer.base_values[sample_idx]
    else:
        base_val = explainer.base_values
    fnames = explainer.feature_names
    p = len(fnames)

    # 过滤+翻译特征名, 按贡献绝对值排序
    display = _filter_display_features(fnames)
    display_idx = [d[0] for d in display]
    display_names = [d[1] for d in display]
    filtered_sv = sv[display_idx]
    filtered_feat = explainer.X[sample_idx][display_idx]
    order = np.argsort(np.abs(filtered_sv))
    sorted_names = [display_names[i] for i in order]
    sorted_sv = filtered_sv[order]
    sorted_feat = filtered_feat[order]
    p_display = len(order)

    fig, ax = plt.subplots(figsize=(10, 4 + p_display * 0.25))

    cumsum = base_val
    ax.barh(0, base_val, height=0.5, color='gray', alpha=0.6)
    ax.text(base_val / 2, 0, f'{base_val:.4f}', ha='center', va='center', fontsize=9)

    for i in range(p_display):
        cumsum += sorted_sv[i]
        y_pos = i + 1
        color = '#d73027' if sorted_sv[i] > 0 else '#4575b4'
        ax.barh(y_pos, sorted_sv[i], height=0.5, left=cumsum - sorted_sv[i],
                color=color, alpha=0.8, edgecolor='gray', linewidth=0.5)
        ax.text(cumsum - sorted_sv[i] / 2, y_pos,
                f'{sorted_sv[i]:+.4f}\n({sorted_feat[i]:.2f})',
                ha='center', va='center', fontsize=7)

    final_pred = cumsum
    ax.barh(p_display + 1, final_pred, height=0.5, color='black', alpha=0.8)
    ax.text(final_pred / 2, p_display + 1, f'Prediction = {final_pred:.4f}',
            ha='center', va='center', fontsize=10, fontweight='bold', color='white')

    ax.set_yticks(range(p_display + 2))
    ax.set_yticklabels(['Base value'] + sorted_names + ['Prediction'])
    ax.axvline(x=base_val, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_xlabel('Probability', fontsize=11)
    ax.set_title(f'Shapley Waterfall Plot - Sample #{sample_idx}', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.2, axis='x')

    plt.tight_layout()
    fname = os.path.join(save_dir, f'{prefix}shapley_waterfall_{sample_idx}.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [shapley] 瀑布图已保存: {fname}")
    return fname


def _safe_filename(value):
    value = str(value)
    return re.sub(r'[^0-9A-Za-z一-鿿_.-]+', '_', value).strip('_') or 'feature'


def plot_shapley_dependence(explainer, feature_idx=0, interaction_idx=None,
                             save_dir='./figures', prefix='', display_values=None,
                             feature_units=None, split_name=None,
                             interaction_label=None):
    """
    Shapley 值依赖图 (Dependence Plot)。

    展示某个特征的 Shapley 值与特征值的关系, 可选标注交互特征。

    参数:
      explainer: ShapleyExplainer
      feature_idx: 主特征索引
      interaction_idx: 交互特征索引 (可选)
      save_dir: 保存目录
      prefix: 文件名前缀
    """
    fname = explainer.feature_names[feature_idx]
    sv = np.asarray(explainer.shap_values[:, feature_idx], dtype=float)
    feat_vals, is_categorical, category_labels, _ = _display_column(
        explainer, feature_idx, display_values, len(explainer.X))
    finite = np.isfinite(feat_vals) & np.isfinite(sv)
    if not finite.any():
        raise ValueError(f'特征 {fname} 没有可绘制的有限值')
    feat_vals, sv = feat_vals[finite], sv[finite]
    fname_cn = _translate_feature_name(fname) or fname
    unique = np.unique(feat_vals)
    is_categorical = (is_categorical or len(unique) <= 8)

    interaction_values = None
    interaction_is_categorical = False
    interaction_labels = {}
    if interaction_idx is not None:
        interaction_values, interaction_is_categorical, interaction_labels, _ = \
            _display_column(explainer, interaction_idx, display_values, len(explainer.X))
        interaction_values = interaction_values[finite]
        joint = np.isfinite(interaction_values)
        feat_vals, sv = feat_vals[joint], sv[joint]
        interaction_values = interaction_values[joint]
        unique = np.unique(feat_vals)
        if not len(feat_vals):
            raise ValueError(f'特征 {fname} 与交互字段没有联合有限行')

    fig, ax = plt.subplots(figsize=(9, 6))
    if is_categorical:
        rng = np.random.RandomState(42)
        x_plot = feat_vals.astype(float) + rng.uniform(-0.08, 0.08, len(feat_vals))
        sc = ax.scatter(x_plot, sv, c='#4c78a8', s=24, alpha=0.7,
                        edgecolors='black', linewidth=0.2)
        ticks = sorted(unique)
        ax.set_xticks(ticks)
        if category_labels:
            ax.set_xticklabels([category_labels.get(float(v), str(v)) for v in ticks])
        ax.set_xlabel(f'{fname_cn} (category/value)', fontsize=11)
    else:
        color_vals = (interaction_values if interaction_values is not None
                      else np.full(len(feat_vals), 0.5))
        sc = ax.scatter(feat_vals, sv, c=color_vals, cmap='viridis',
                        s=20, alpha=0.7, edgecolors='black', linewidth=0.2)
        order = np.argsort(feat_vals)
        xs, ys = feat_vals[order], sv[order]
        bins = np.unique(np.quantile(xs, np.linspace(0, 1, min(12, len(xs)))))
        if len(bins) > 2:
            centers, means = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (xs >= lo) & (xs <= hi if hi == bins[-1] else xs < hi)
                if mask.any():
                    centers.append(float(np.median(xs[mask])))
                    means.append(float(np.median(ys[mask])))
            if len(centers) >= 2:
                ax.plot(centers, means, color='#d62728', linewidth=2,
                        marker='o', markersize=3, label='binned median')
                ax.legend(fontsize=9)
        ax.set_xlabel(f'{fname_cn}' + (f' ({feature_units})' if feature_units else ' (raw value)'), fontsize=11)
        if interaction_idx is not None:
            cbar = _add_equal_colorbar(fig, sc, ax)
            if interaction_is_categorical and interaction_labels:
                ticks = sorted(interaction_labels)
                cbar.set_ticks(ticks)
                cbar.set_ticklabels([interaction_labels[t] for t in ticks])
            cbar.set_label(interaction_label or _translate_feature_name(explainer.feature_names[interaction_idx]) or explainer.feature_names[interaction_idx], fontsize=9)
    ax.axhline(y=0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_ylabel(f'Probability contribution ({fname_cn})', fontsize=11)
    title = f'Dependence: {fname_cn}'
    if interaction_idx is not None:
        title += f' | colored by {_translate_feature_name(explainer.feature_names[interaction_idx]) or explainer.feature_names[interaction_idx]}'
    if split_name:
        title += f' [{split_name}]'
    ax.set_title(title, fontsize=13, fontweight='bold')
    from matplotlib.ticker import ScalarFormatter
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    suffix = '' if interaction_idx is None else f'__by__{_safe_filename(explainer.feature_names[interaction_idx])}'
    kind = 'interaction_dependence' if interaction_idx is not None else 'dependence'
    fname_out = os.path.join(save_dir, f'{prefix}shapley_{kind}_{_safe_filename(fname)}{suffix}.png')
    fig.savefig(fname_out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    vprint(f"  [shapley] 依赖图已保存: {fname_out}")
    return fname_out


def plot_all_shapley(explainer, spatial_coords=None, sample_idx=0,
                      save_dir='./figures', prefix='', y_true=None,
                      split_name=None, split_role=None, display_values=None,
                      feature_units=None, spatial_data=None):
    """
    一键生成所有 Shapley 可视化图表。

    参数:
      explainer: ShapleyExplainer (已 fit)
      spatial_coords: (n, 2) 空间坐标
      sample_idx: 瀑布图样本索引
      save_dir: 保存目录
      prefix: 文件名前缀
      y_true: (N,) 真实标签, 用于矿化特异性重要性

    返回:
      paths: list of 保存的文件路径
    """
    vprint("\n[shapley] 生成 Shapley 解释性图表...")
    os.makedirs(save_dir, exist_ok=True)
    paths = []

    # 1. 摘要图 (矿化特异性)
    paths.append(plot_shapley_summary(
        explainer, save_dir, prefix, y_true=y_true,
        display_values=display_values))

    # 2. 空间分布 (矿化相关 top-3 特征)
    if spatial_coords is not None:
        if y_true is not None:
            importance = explainer.mineralization_importance(y_true)
        else:
            importance = explainer.global_importance()
        display = _filter_display_features(explainer.feature_names)
        display_idx = [d[0] for d in display]
        if display_idx:
            display_imp = importance[display_idx]
            top_k = np.argsort(-display_imp)[:3]
            for k in top_k:
                feat_idx = display_idx[k]
                paths.append(plot_shapley_spatial(
                    explainer, spatial_coords, feat_idx, save_dir, prefix,
                    display_values=display_values, spatial_data=spatial_data))

    # 3. 瀑布图
    paths.append(plot_shapley_waterfall(explainer, sample_idx, save_dir, prefix))
    if len(explainer.X) > 1:
        another = min(sample_idx + 1, len(explainer.X) - 1)
        if another != sample_idx:
            paths.append(plot_shapley_waterfall(explainer, another, save_dir, prefix))

    # 4. 依赖图 (矿化相关 top-2 特征)
    if y_true is not None:
        importance = explainer.mineralization_importance(y_true)
    else:
        importance = explainer.global_importance()
    display = _filter_display_features(explainer.feature_names)
    display_idx = [d[0] for d in display]
    if display_idx:
        display_imp = importance[display_idx]
        top_k = np.argsort(-display_imp)[:2]
    else:
        top_k = []
    for ki in range(len(top_k)):
        k = display_idx[top_k[ki]]
        paths.append(plot_shapley_dependence(
            explainer, k, save_dir=save_dir, prefix=prefix,
            display_values=display_values, feature_units=feature_units,
            split_name=split_name))
        if len(top_k) >= 2 and ki == 0:
            other = display_idx[top_k[1]]
            paths.append(plot_shapley_dependence(
                explainer, k, interaction_idx=other,
                save_dir=save_dir, prefix=prefix,
                display_values=display_values, feature_units=feature_units,
                split_name=split_name))

    if paths:
        print(f"  Shapley 图表 {len(paths)} 张 → {save_dir}")
    return paths


def plot_thickness_contribution(df, save_dir='./figure', prefix=''):
    """
    岩性段厚度对矿化的贡献分析 — 四方格布局。

    委托给独立模块 thickness_mineralization_analysis,
    仅做薄封装以保持 API 兼容。

    参数:
      df: DataFrame, 需含 grain_size, depth_from, depth_to, target
      save_dir: 保存目录
      prefix: 文件名前缀
    """
    import sys, os as _os
    _mod_dir = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    if _mod_dir not in sys.path:
        sys.path.insert(0, _mod_dir)
    from thickness_mineralization_analysis import make_figure as _make

    # 适配列名并在当前主流程的深度列上显式构造厚度。
    df_in = df.copy()
    for src, dst in [('seg_from', 'depth_from'), ('seg_to', 'depth_to')]:
        if src in df_in.columns and dst not in df_in.columns:
            df_in[dst] = df_in[src]
    if 'thickness' not in df_in.columns:
        if {'depth_from', 'depth_to'} <= set(df_in.columns):
            depth_from = pd.to_numeric(df_in['depth_from'], errors='coerce')
            depth_to = pd.to_numeric(df_in['depth_to'], errors='coerce')
            df_in['thickness'] = (depth_to - depth_from).abs()
        elif 'seg_thickness' in df_in.columns:
            df_in['thickness'] = pd.to_numeric(
                df_in['seg_thickness'], errors='coerce').abs()
        else:
            raise ValueError('缺少 depth_from/depth_to 或 seg_thickness，无法计算厚度')
    if 'target' not in df_in.columns and 'mineralized' in df_in.columns:
        df_in['target'] = (
            pd.to_numeric(df_in['mineralized'], errors='coerce').fillna(0) > 0
        ).astype(np.float32)
    if 'lith_class' not in df_in.columns:
        grain_source = 'grain_size' if 'grain_size' in df_in.columns else (
            'lithology' if 'lithology' in df_in.columns else None)
        if grain_source is not None:
            from thickness_mineralization_analysis import GRAIN_MAP
            def _classify_grain(value):
                text = str(value)
                for lith, patterns in GRAIN_MAP.items():
                    if any(pattern in text for pattern in patterns):
                        return lith
                return None
            df_in['lith_class'] = df_in[grain_source].map(_classify_grain)
    if 'hole_id' not in df_in.columns:
        df_in['hole_id'] = 'unknown_hole'
    required = ['thickness', 'target', 'lith_class']
    df_in = df_in.dropna(subset=[col for col in required if col in df_in.columns])
    if 'lith_class' not in df_in.columns:
        raise ValueError('缺少 grain_size/lithology，无法建立 lith_class')
    df_in = df_in[np.isfinite(pd.to_numeric(df_in['thickness'], errors='coerce'))]
    df_in = df_in[df_in['thickness'] > 0].copy()
    if len(df_in) < 2 or df_in['target'].nunique(dropna=True) < 2:
        print('  [shapley] 厚度贡献数据不足或仅单一类别，跳过')
        return None

    path = _make(df_in, output_dir=save_dir)
    # 匹配 run_example 期望的文件名前缀
    if prefix and prefix != 'ore_':
        import shutil
        expected = _os.path.join(save_dir, f'{prefix}thickness_mineralization.png')
        if path != expected:
            try:
                shutil.copy(path, expected)
                path = expected
            except Exception:
                pass
    return path
