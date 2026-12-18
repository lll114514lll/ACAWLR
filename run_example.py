#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 矿产前景预测

流程:
  Step 0: Excel 直读岩性段 (load_interval_data, 无缓存, 无采样)
  Step 1: ASPNN 矿化概率体 (各向异性空间金字塔网络)
  Step 2: 固定配置的 GeologicalGNNWR 训练与验证
  Step 3: 概率和厚度结果成图
  Step 4: 统一导出

可选诊断（需设置 ACAWLR_OPTIONAL_DIAGNOSTICS=1）：空间场精化、
优化器/调度器 benchmark、钻孔级 GNNWR、Shapley 等。
Sheet7 铀矿接受量对比默认启用，可用 ACAWLR_SHEET7_COMPARISON=0 关闭。
"""

import sys
import os
import hashlib
import json
import warnings
# 抑制 CJK 字体缺失警告 (DejaVu Sans 不支持中文)
warnings.filterwarnings('ignore', message='Glyph.*missing from font')
# 抑制 PyTorch TypedStorage 弃用警告
warnings.filterwarnings('ignore', message='TypedStorage is deprecated')
# 减少 CUDA 内存碎片 (8GB 及以下显存建议设置)
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')
# 确保 ACAWLR 包可被导入 (从任意目录运行时)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ACAWLR import (
    ACAWLR_Tabular, TabularProspectDataset,
    GeologicalGNNWR, AugmentedTabularDataset,
    split_data, split_data_stratified, ProspectMetrics,
    ACAWLR_TabularTrainer,
    load_split_config, apply_split_config,
    feature_independence_report,
)
from ACAWLR.visual import (
    plot_all_quantitative, plot_3d_drillhole_comparison, plot_spatial_comparison,
    ShapleyExplainer, plot_all_shapley,
    compute_pv_curve, plot_pv_curve,
)
from ACAWLR.visual.lithology_mapper import (
    draw_lithology_dashboard, draw_lithology_thickness_direct,
)
from ACAWLR.voxel_prediction import run_voxel_prediction
from ACAWLR.cli_logging import vprint
from ACAWLR.oof_spatial_support import (
    DEFAULT_SUPPORT_CONFIG, PRIOR_COLUMNS, PRIOR_MASK_COLUMNS, SUPPORT_COLUMNS,
    Sheet7SoftReference, fold_spatial_support,
    shortcut_feature, availability_audit,
)

# ── 数据路径 ──
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SPLIT_CONFIG_YAML = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'split_config.yaml')
PRETRAINED_BEST_PATH = os.path.join(DATA_DIR, 'pretrained_best.pt')  # Step2→Step3 权重继承

# ==============================================================================
# 矿区二维平面图成图范围配置 (v0.5.1)
#   各矿区二维平面图使用预定义的坐标范围, 而非数据驱动的自动范围,
#   确保不同运行间成图范围一致, 便于对比分析。
# ==============================================================================
AREA_PLOT_BOUNDS = {
    1: {'x_range': (698000, 704500), 'y_range': (4664400, 4666250)},
    2: {'x_range': (707000, 709000), 'y_range': (4671000, 4672500)},
    3: {'x_range': (706000, 710000), 'y_range': (4664400, 4668000)},
    '__ALL__': {'x_range': (697000, 711000), 'y_range': (4664000, 4673000)},
}


def _has_formal_independent_test(result):
    return (
        _reported_voxel_metrics(result)[1] == 'test'
        and _reported_voxel_metrics(result)[0] is not None
        and result.get('test_available', False)
        and result.get('model_selection_validated') is not False
        and result.get('checkpoint_status') != 'last_epoch_diagnostic'
        and (result.get('test_support') is None
             or bool(result['test_support'].get('ok', False)))
        and (result.get('test_metric_role') == 'formal'
             or (result.get('test_metric_role') is None
                 and (result.get('test_support') or {}).get('ok', False))))


def _reported_voxel_metrics(result):
    test_metrics = result.get('test_metrics')
    if test_metrics is None:
        test_metrics = (result.get('metrics_by_split') or {}).get('test')
    if test_metrics is not None:
        return test_metrics, 'test'
    return result.get('metrics'), result.get('metrics_split', 'train')


def _print_voxel_result_summary(label, result):
    metrics, metrics_split = _reported_voxel_metrics(result)
    if result.get('failed') or result.get('skipped'):
        reason = result.get('error') or result.get('skip_reason') or '无可用评估指标'
        print(f"  {label}: 训练失败/跳过 ({reason})")
        return False
    if metrics is None:
        print(f"  {label}: 无可用评估指标")
        return False
    validation_status = result.get('training_validation_status', 'unknown')
    checkpoint_status = result.get('checkpoint_status') or (
        'best_validation' if result.get('best_checkpoint_written') is True
        else 'unavailable')
    if _has_formal_independent_test(result):
        n_holes = result.get('n_drillholes', '?')
        print(f"  {label} ({n_holes}钻孔, independent test, "
              f"validation={validation_status}, checkpoint={checkpoint_status}): "
              f"AUC={metrics.auc:.4f} F1={metrics.f1:.4f}")
    else:
        print(f"  {label}: 无正式独立测试指标 "
              f"(validation={validation_status}, checkpoint={checkpoint_status})")
        diagnostic_split = metrics_split
        if metrics_split == 'test':
            diagnostic_split = ('test(unvalidated_checkpoint)'
                                if checkpoint_status == 'last_epoch_diagnostic'
                                else 'test(low_support)')
        print(f"    诊断[{diagnostic_split}]: AUC={metrics.auc:.4f} F1={metrics.f1:.4f}")
    return True


def _same_metric_domain(left_mask, right_mask):
    return np.array_equal(left_mask, right_mask)


def _get_area_entry(mapping, area_key, default=None):
    """Look up an area entry without relying on int/str key identity."""
    if not mapping:
        return default
    if area_key in mapping:
        return mapping[area_key]
    area_text = str(area_key)
    for candidate, value in mapping.items():
        if str(candidate) == area_text:
            return value
    return default


def _tabular_feature_contract(train_df, feature_columns, aug_config=None):
    config = dict(aug_config or {})
    configured_geo = bool(config.get('use_geological', False))
    prior_available = bool(train_df.get(
        'aspnn_prior_available', pd.Series(False, index=train_df.index)).fillna(False).any())
    sheet7_available = bool(train_df.get(
        'aspnn_sheet7_available', pd.Series(False, index=train_df.index)).fillna(False).any())
    prior_available = prior_available or sheet7_available
    dual_schema = 'aspnn_sheet7_prior' in config.get('aspnn_cols', [])
    use_geo = configured_geo and (prior_available or dual_schema)
    base_columns = list(config.get('original_feat_cols', feature_columns))
    shortcut_columns = [column for column in base_columns if shortcut_feature(column)]
    shortcut_columns += [column for column in config.get('aspnn_cols', [])
                         if shortcut_feature(column)]
    base_columns = [column for column in base_columns
                    if not shortcut_feature(column) and column not in PRIOR_MASK_COLUMNS]
    if not use_geo:
        base_columns = [column for column in base_columns if not column.startswith('aspnn_')]
    kept, dropped = [], []
    for column in base_columns:
        values = train_df[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        scale = max(float(np.max(np.abs(finite))), 1.0) if finite.size else 1.0
        if not finite.size or np.ptp(finite) <= 1e-13 * scale:
            dropped.append(column)
        else:
            kept.append(column)
    if not kept:
        raise ValueError('no nonconstant train-fitted tabular features')
    config['use_geological'] = use_geo
    config['original_feat_cols'] = kept
    config['aspnn_cols'] = [column for column in config.get('aspnn_cols', [])
                            if not shortcut_feature(column)] if use_geo else []
    return kept + config['aspnn_cols'], config, {
        'fit_source': 'train',
        'availability_shortcut_audit': availability_audit(train_df,
            [column for column in train_df.columns if shortcut_feature(column)]),
        'dropped_shortcut_features': shortcut_columns,
        'prior_availability_policy': 'fusion_only_not_residual_condition',
        'dropped_constant_features': dropped,
        'prior_available': prior_available,
        'prior_requested': configured_geo,
        'prior_mode': ('dual_spatial_sheet7_soft' if use_geo and
                       'aspnn_sheet7_prior' in config['aspnn_cols'] else
                       'available_oof' if use_geo else 'disabled'),
        'sheet7_semantics': 'planar_between_borehole_controls_only',
        'sheet7_available': sheet7_available,
        'prior_contributes': prior_available,
        'spatial_constant_axes': [column for column in ('x', 'y', 'z_absolute')
                                  if column in train_df and train_df[column].nunique() <= 1],
    }


def _normalise_comparison_grid(field, gx, gy, label):
    values = np.asarray(field, dtype=float)
    gx = np.asarray(gx, dtype=float)
    gy = np.asarray(gy, dtype=float)
    if values.ndim != 2:
        raise ValueError(f'{label} must be 2-D, got {values.shape}')
    if gx.ndim != 1 or gy.ndim != 1:
        raise ValueError(f'{label} coordinates must be 1-D')
    if values.shape != (len(gy), len(gx)):
        raise ValueError(
            f'{label} shape {values.shape} does not match coordinates '
            f'{(len(gy), len(gx))}')
    if len(gx) < 2 or len(gy) < 2 or not np.isfinite(gx).all() or not np.isfinite(gy).all():
        raise ValueError(f'{label} coordinates are invalid')
    dx, dy = np.diff(gx), np.diff(gy)
    if np.all(dx < 0):
        gx, values = gx[::-1], values[:, ::-1]
    elif not np.all(dx > 0):
        raise ValueError(f'{label} x coordinates are not strictly monotonic')
    if np.all(dy < 0):
        gy, values = gy[::-1], values[::-1, :]
    elif not np.all(dy > 0):
        raise ValueError(f'{label} y coordinates are not strictly monotonic')
    return values, gx, gy

def _safe_correlations(left, right):
    from scipy.stats import pearsonr, spearmanr

    near_constant = any(
        np.ptp(values) <= 1e-13 * max(float(np.max(np.abs(values))), 1.0)
        for values in (left, right))
    if near_constant:
        return np.nan, np.nan, np.nan, np.nan
    pearson_value, pearson_p = pearsonr(left, right)
    spearman_value, spearman_p = spearmanr(left, right)
    return (float(pearson_value), float(pearson_p),
            float(spearman_value), float(spearman_p))


# ==============================================================================
# Step 0: 统一数据集划分 (按钻孔划分防止空间泄漏)
# ==============================================================================

def split_dataset_by_hole(df, hole_col='hole_id', test_ratio=0.20, valid_ratio=0.10,
                          seed=42, mining_area_col='mining_area',
                          test_only_areas=None,
                          stratify_ore_holes=True,
                          ore_target_col='target'):
    """
    按钻孔 (hole_id) 统一划分训练/验证/测试集, 确保同一钻孔的所有样本在同一集合中。

    若存在 mining_area_col, 在每个矿区内划分; 默认进一步按含矿孔/非含矿孔分层,
    使每个矿区的 train/val/test 尽量保留含矿孔。test_only_areas 优先级最高。

    返回:
      split_info: dict {
        'train_holes': set, 'val_holes': set, 'test_holes': set,
        'train_df': DataFrame, 'val_df': DataFrame, 'test_df': DataFrame,
        'seed': int, 'test_ratio': float, 'valid_ratio': float,
        'ore_hole_summary': dict,
      }
    """
    if test_only_areas is None:
        test_only_areas = []

    from ACAWLR.datasets import make_hole_key_series, split_frames_by_hole_key
    from ACAWLR.spatial_training import (
        spatial_train_validation_test, support_aware_spatial_split)
    from ACAWLR.voxel_prediction_config import (
        AREA_VOXEL_CONFIG, area_validation_support_kwargs)

    train_holes, val_holes, test_holes = set(), set(), set()
    ore_hole_summary = {}
    stratification_warnings = []

    def _add_split_for_area(area_value, area_df):
        def _area_keys(hole_values):
            scope = area_value if mining_area_col in df.columns else None
            return {(scope, h) for h in hole_values}

        area_holes_all = set(area_df[hole_col].dropna().unique())
        if area_value in test_only_areas:
            test_holes.update(_area_keys(area_holes_all))
            ore_total = int(area_df[area_df.get(ore_target_col, 0) > 0][hole_col].nunique()) if ore_target_col in area_df.columns else 0
            ore_hole_summary[area_value] = {
                'ore_holes_total': ore_total,
                'ore_holes_train': 0,
                'ore_holes_val': 0,
                'ore_holes_test': ore_total,
                'non_ore_holes_total': len(area_holes_all) - ore_total,
                'warning': 'test_only_area',
            }
            return

        n_holes = len(area_holes_all)
        ore_holes = set(area_df[area_df[ore_target_col] > 0][hole_col].unique()) \
            if ore_target_col in area_df.columns else set()
        split_audit = None
        voxel_label_columns = {'x', 'y', 'z_top_absolute', 'z_bottom_absolute', ore_target_col}
        if n_holes >= 3 and stratify_ore_holes and voxel_label_columns.issubset(area_df.columns):
            # Same spatial XY blocks, chosen so validation/test voxel labels
            # meet the support gates the pipeline later enforces.
            try:
                area_key = int(area_value)
            except (TypeError, ValueError):
                area_key = area_value
            area_cfg = AREA_VOXEL_CONFIG.get(area_key) or AREA_VOXEL_CONFIG['__ALL__']
            train_part, val_part, test_part, split_audit = support_aware_spatial_split(
                area_df, test_ratio, valid_ratio, dz=area_cfg['voxel_size_m'][2],
                hole_col=hole_col, area_col=mining_area_col, target_col=ore_target_col,
                validation_gates=area_validation_support_kwargs(area_key))
            tr, va, te = (set(part[hole_col]) for part in (train_part, val_part, test_part))
            warning = ('' if split_audit['support_feasible'] else
                       f"无空间块组合同时满足 validation/test 支持门槛; "
                       f"worst_ratio={split_audit.get('worst_support_ratio', 0):.2f}")
            split_policy = split_audit['policy']
        elif n_holes >= 3:
            train_part, val_part, test_part = spatial_train_validation_test(
                area_df, test_ratio, valid_ratio, hole_col, mining_area_col)
            tr, va, te = (set(part[hole_col]) for part in (train_part, val_part, test_part))
            warning = ''
            split_policy = 'recursive_physical_xy_blocks_whole_holes'
        elif n_holes == 2:
            ordered = sorted(area_holes_all, key=str)
            tr, va, te = {ordered[0]}, {ordered[1]}, set()
            warning = '空间折仅有2孔，无法同时保留独立test；test为空'
            split_policy = 'physical_xy_blocks_two_hole_train_validation_only'
        else:
            tr, va, te = set(area_holes_all), set(), set()
            warning = '空间折仅有1孔，无法建立独立validation/test'
            split_policy = 'single_hole_train_only'
        if warning:
            stratification_warnings.append(f'矿区{area_value}: {warning}')

        train_holes.update(_area_keys(tr))
        val_holes.update(_area_keys(va))
        test_holes.update(_area_keys(te))
        ore_hole_summary[area_value] = {
            'ore_holes_total': len(ore_holes),
            'ore_holes_train': len(set(tr) & ore_holes),
            'ore_holes_val': len(set(va) & ore_holes),
            'ore_holes_test': len(set(te) & ore_holes),
            'non_ore_holes_total': len(area_holes_all - ore_holes),
            'warning': warning,
            'split_policy': split_policy,
            'split_support_audit': split_audit,
        }

    if mining_area_col in df.columns:
        areas = sorted(df[mining_area_col].dropna().unique())
        for area in areas:
            _add_split_for_area(area, df[df[mining_area_col] == area])
    else:
        _add_split_for_area('__ALL__', df)

    base_split = {
        'schema_version': 2,
        'split_schema_version': 2,
        'hole_key_columns': ((mining_area_col, hole_col)
                             if mining_area_col in df.columns else (hole_col,)),
        'train_holes': train_holes,
        'val_holes': val_holes,
        'test_holes': test_holes,
    }
    train_df, val_df, test_df, normalized_split = split_frames_by_hole_key(
        df, base_split, hole_col=hole_col,
        mining_area_col=mining_area_col)
    train_holes = normalized_split['train_holes']
    val_holes = normalized_split['val_holes']
    test_holes = normalized_split['test_holes']

    all_keys = set(make_hole_key_series(df, hole_col, mining_area_col))
    assigned = train_holes | val_holes | test_holes
    if assigned != all_keys:
        raise RuntimeError(
            f'钻孔划分未完整覆盖: missing={sorted(all_keys-assigned, key=str)} '
            f'extra={sorted(assigned-all_keys, key=str)}')
    if (set(train_df.index) & set(val_df.index) or
            set(train_df.index) & set(test_df.index) or
            set(val_df.index) & set(test_df.index)):
        raise RuntimeError('训练/验证/测试 DataFrame 行索引交叉')
    if len(train_df) + len(val_df) + len(test_df) != len(df):
        raise RuntimeError('训练/验证/测试 DataFrame 未完整覆盖输入行')

    for warning in stratification_warnings:
        print(f"  [WARN] {warning}")

    return {
        'schema_version': 2, 'split_schema_version': 2,
        'hole_key_columns': normalized_split['hole_key_columns'],
        'train_holes': train_holes, 'val_holes': val_holes, 'test_holes': test_holes,
        'train_df': train_df, 'val_df': val_df, 'test_df': test_df,
        'seed': seed, 'test_ratio': test_ratio, 'valid_ratio': valid_ratio,
        'hole_col': hole_col,
        'ore_hole_summary': ore_hole_summary,
        'stratification_warnings': stratification_warnings,
        'split_policy': ('support_aware_recursive_physical_xy_blocks_whole_holes'
                         if stratify_ore_holes else
                         'recursive_physical_xy_blocks_whole_holes'),
        'random_voxel_split': False,
        'spatial_split_audit': {
            str(area): {'policy': summary.get('split_policy'),
                        'warning': summary.get('warning'),
                        'support': summary.get('split_support_audit')}
            for area, summary in ore_hole_summary.items()},
    }


# ==============================================================================
# Step 0: 直接从Excel加载岩性段数据 (无缓存, 无采样)
# ==============================================================================

def load_interval_data(excel_path=None, load_iron_radon=True, load_uranium_ref=False):
    """
    直接从钻孔编录 Excel 加载岩性段数据, 无缓存, 无采样 (v0.9.1)。

    特性:
      - 直接从 Excel 读取, 不依赖预构建 CSV 缓存
      - 不进行 0.05m/2.0m 密集采样
      - 每个岩性段 = 一个 tabular 样本 (天然粒度)
      - 特征来自岩性段本身的属性 (颜色/粒度/氧化还原)
      - 含坐标诊断、gone 状态、NaN 完整性检查

    参数:
      excel_path: Excel 路径, None 则使用 data_utils 中的 DRILLHOLE_PATH
      load_iron_radon: 是否加载铁染/氡气/断层辅助信息 (需访问 Sheet4/5/2)
      load_uranium_ref: 是否加载 Sheet7 铀矿接受量参考网格

    返回:
      df: DataFrame — 每个岩性段一行, 含全部特征 + target
      feature_columns: list — 特征列名
      spatial_columns: list — ['x', 'y', 'z_absolute']
      target_column: str — 'target'
      area_list: list — 矿区列表
      split_info: dict — 钻孔级划分
    """
    from ACAWLR.cli_utils import configure_windows_utf8
    configure_windows_utf8()
    from ACAWLR.data_utils import (
        read_drillhole_data, _compress_lithology, filter_allowed_lithologies, DRILLHOLE_PATH,
        load_iron_staining_from_excel, compute_iron_distance,
        load_radon_from_excel, compute_radon_distance,
        encode_redox_color, assign_orebody_event_ids, derive_redox_supervision,
    )
    from ACAWLR.spatial_priors import compute_channel_distances
    from ACAWLR.grade_data import load_grade_data
    from ACAWLR.truth_evidence import fuse_interval_truth

    if excel_path is None:
        excel_path = DRILLHOLE_PATH
    df = read_drillhole_data(excel_path)

    # ── Step 2: 显式垂向坐标 (绝对高程 + 每矿区基准深度) ──
    # 冻结原始矿区参考高程；过滤和合并后仍复用同一 reference source。
    from ACAWLR.data_utils import derive_interval_geometry
    geometry_reference = df[[c for c in ('mining_area', 'elevation')
                             if c in df.columns]].copy()
    df = derive_interval_geometry(df, reference_source=geometry_reference)
    from ACAWLR.sedimentary_interface import experiment_config
    sedimentary_config = experiment_config()
    sedimentary_source = df.copy() if sedimentary_config['enabled'] else None

    # ── Step 2b: 沉积界面先验 (预测安全) ──
    # 只根据岩性区间识别砂岩—非砂岩转换；不读取 mineralized 标签。
    # 在过滤非目标岩性之前计算，避免删除中间记录后制造伪界面。
    df, _ = compute_channel_distances(
        df, z_col='z_center_absolute', lithology_col='rock_type',
        grain_col='grain_size', depth_from_col='depth_from',
        depth_to_col='depth_to', include_label_diagnostics=False)

    # ── Step 3: 颜色 one-hot 编码 ──
    if 'color' in df.columns:
        color_dummies = pd.get_dummies(df['color'], prefix='lith_color', drop_first=True)
        df = pd.concat([df, color_dummies], axis=1)

    # ── Step 4: 岩性压缩、非目标记录过滤 + one-hot ──
    if 'grain_size' in df.columns:
        # 原始 rock_type 优先，避免“蚀变砂岩”等记录在解析后退化成普通砂岩。
        df['lith_group'] = (df['rock_type'].apply(_compress_lithology)
                            if 'rock_type' in df.columns
                            else df['grain_size'].apply(_compress_lithology))
        df = filter_allowed_lithologies(df, group_col='lith_group', verbose=False)
        lith_dummies = pd.get_dummies(df['lith_group'], prefix='lith_group', drop_first=True)
        df = pd.concat([df, lith_dummies], axis=1)
    elif 'rock_type' in df.columns:
        df['lith_group'] = df['rock_type'].apply(_compress_lithology)
        df = filter_allowed_lithologies(df, group_col='lith_group', verbose=False)
        lith_dummies = pd.get_dummies(df['lith_group'], prefix='lith_group', drop_first=True)
        df = pd.concat([df, lith_dummies], axis=1)

    # ── Step 5: 碳质标记 ──
    if 'rock_type' in df.columns:
        df['lith_carbonaceous'] = df['rock_type'].apply(
            lambda x: 1 if ('炭' in str(x) or '碳质' in str(x)) else 0).astype('uint8')

    # ── Step 6: 氧化还原编码与独立正式监督 ──
    if 'color' in df.columns:
        df = derive_redox_supervision(df, mode='color_proxy_binary_v1')
        df = encode_redox_color(df)
        if 'redox_oxidized' in df.columns and 'redox_reduced' in df.columns:
            df['redox_index'] = (df['redox_oxidized'].astype(float) -
                                 df['redox_reduced'].astype(float)).astype(np.float32)
            df.drop(columns=['redox_oxidized', 'redox_reduced'], inplace=True, errors='ignore')
        elif 'redox_oxidized' in df.columns:
            df['redox_index'] = df['redox_oxidized'].astype(np.float32)
        elif 'redox_reduced' in df.columns:
            df['redox_index'] = (-df['redox_reduced'].astype(np.float32))

    # ── Step 7: 原子区间目标 + 连续矿体事件标识 ──
    # 分类训练保留每个原始岩性区间，避免跨岩性合并吞掉正样本地质属性。
    # orebody_event_id 只描述连续矿化事件，不复制或合并分类样本。
    if 'mineralized' in df.columns:
        df = assign_orebody_event_ids(df)
        df['target'] = (df['mineralized'] > 0).astype(np.float32)
    else:
        df['target'] = 0.0

    grade_data = None
    try:
        grade_data = load_grade_data(excel_path, df)
        df, truth_audit = fuse_interval_truth(df, grade_data.get('intersections'))
        df = derive_interval_geometry(df, reference_source=geometry_reference)
        grade_data['real_evidence_audit'] = truth_audit
        grade_data.setdefault('diagnostics', {})['real_evidence'] = truth_audit
        print('  真实矿化证据: Sheet1 ∪ Sheet10/11；冲突保留并审计')
    except Exception as exc:
        raise RuntimeError(f'Sheet1/10/11真实证据加载或融合失败，禁止静默忽略数据: {exc}') from exc

    # ── Step 8: 可选: 铁染/氡气辅助特征 ──
    if load_iron_radon and os.path.exists(excel_path):
        try:
            iron_pts, _ = load_iron_staining_from_excel(excel_path, sheet_name='Sheet4')
            if len(iron_pts) > 0:
                df = compute_iron_distance(df, iron_pts)
        except Exception as e:
            print(f"  铁染加载跳过: {e}")
        try:
            radon_pts, radon_vals = load_radon_from_excel(excel_path, sheet_name='Sheet5')
            if len(radon_pts) > 0:
                df = compute_radon_distance(df, radon_pts, radon_vals)
        except Exception as e:
            print(f"  氡气加载跳过: {e}")

    # ── 清理 Excel 残留列 (必须在特征识别之前) ──
    stray_cols = [c for c in df.columns if c.startswith('Unnamed:')]
    if stray_cols:
        df.drop(columns=stray_cols, inplace=True)
        vprint(f"  已清理 Excel 残留列: {stray_cols}")

    # ── Step 9: 识别特征列 ──
    exclude_cols = {'hole_id', 'x', 'y', 'z',
                    'elevation',
                    'z_top_absolute', 'z_bottom_absolute', 'z_center_absolute',
                    'z_absolute', 'reference_elevation', 'reference_elevation_scope',
                    'depth_ref_top', 'depth_ref_bottom', 'depth_ref_center',
                    'depth_from_reference',
                    'mining_area', 'lithology', 'color', 'grain_size',
                    'rock_type', 'lith_group', 'mineralized', 'target',
                    'source_interval_id', 'orebody_event_id',
                    'redox_class_target', 'redox_target_mask',
                    'redox_conflict', 'redox_source_code', 'redox_label_mode',
                    'truth_source_mask', 'truth_positive_source_mask',
                    'truth_negative_source_mask', 'truth_conflict',
                    'truth_sheet1_mineralized', 'real_evidence_source',
                    'gone', 'nearest_fault_dip', 'dist_to_fault',
                    'dist_to_interface', 'dist_to_min_center',
                    'min_continuity_score', 'lateral_connectivity',
                    'prior_weight',
                    'depth_from', 'depth_to'}
    # 仅在全表存在至少一个可识别界面时启用界面预测通道；
    # 无界面证据时保留诊断列，但不把常量/全缺失列送入模型。
    interface_feature_enabled = bool(
        'interface_available' in df.columns and
        df['interface_available'].astype(bool).any())
    if not interface_feature_enabled:
        exclude_cols.update({'dist_to_interface_log', 'interface_available'})
    feature_dtypes = {'float64', 'float32', 'int64', 'int32', 'uint8', 'bool'}
    feature_columns = [c for c in df.columns
                       if c not in exclude_cols and df[c].dtype.name in feature_dtypes]
    # 排除 area_* 前缀
    feature_columns = [c for c in feature_columns if not c.startswith('area_')]
    feature_columns = [c for c in feature_columns if not shortcut_feature(c)]

    # ── Step 10: 钻孔级划分后，仅用训练集拟合缺失值填充值 ──
    from ACAWLR.visual.feature_metadata import build_feature_metadata
    feature_schema = build_feature_metadata(feature_columns, dataframe=df)
    spatial_columns = ['x', 'y', 'z']
    target_column = 'target'
    mining_area_col = 'mining_area'
    area_list = sorted(df[mining_area_col].dropna().unique()) if mining_area_col in df.columns else []

    split_info = split_dataset_by_hole(
        df, hole_col='hole_id', test_ratio=0.25, valid_ratio=0.10,
        seed=42, mining_area_col=mining_area_col, test_only_areas=[])
    split_info['source_drillhole_excel'] = os.path.abspath(excel_path)
    split_info['grade_data'] = grade_data
    split_info['real_evidence_audit'] = truth_audit
    split_info['real_evidence_policy'] = (
        'Sheet1_Sheet10_Sheet11_union_positive_conflicts_retained')
    if sedimentary_source is not None:
        split_info['sedimentary_source_intervals'] = sedimentary_source
        split_info['sedimentary_config'] = sedimentary_config
    train_df_for_fill = split_info['train_df']
    if train_df_for_fill.empty:
        raise RuntimeError('训练集为空，无法拟合缺失值填充参数')

    fill_values = {}
    all_nan_columns = []
    for col in feature_columns:
        if df[col].dtype.name == 'bool':
            fill_val = 0.0
        else:
            train_values = pd.to_numeric(train_df_for_fill[col], errors='coerce')
            fill_val = train_values.median()
            if pd.isna(fill_val):
                fill_val = 0.0
                all_nan_columns.append(col)
        fill_values[col] = float(fill_val)
        if df[col].isna().any():
            df[col] = df[col].fillna(fill_val)

    preprocessing = {
        'version': 2,
        'fit_source': 'train_composite_holes',
        'feature_columns': list(feature_columns),
        'feature_schema': feature_schema,
        'feature_schema_hash': feature_schema['hash'],
        'fill_values': fill_values,
        'all_nan_train_columns': all_nan_columns,
        'interface': {
            'interface_feature_version': 'lithologic_interface_v2',
            'interface_definition': 'within-hole sandstone/non-sandstone lithologic transition',
            'interface_predictor_columns': [],
            'interface_input_policy': 'raw_within_hole_geometry_excluded_use_fold_local_geometry',
            'interface_available_rows': int(df.get(
                'interface_available', pd.Series(dtype=bool)).sum()),
            'interface_total_rows': int(len(df)),
            'interface_feature_status': (
                'audit_only' if interface_feature_enabled else 'unavailable'),
            'half_life_m': None,
            'half_life_source': 'not_used_default_log_distance',
            'half_life_candidates_m': [],
        },
    }
    # 划分中的 DataFrame 必须指向使用同一 train-fitted 参数转换后的数据。
    from ACAWLR.datasets import split_frames_by_hole_key
    train_df, val_df, test_df, _ = split_frames_by_hole_key(
        df, split_info, hole_col='hole_id', mining_area_col=mining_area_col)
    split_info.update({
        'train_df': train_df, 'val_df': val_df, 'test_df': test_df,
        'preprocessing': preprocessing,
        'feature_schema': feature_schema,
        'feature_schema_hash': feature_schema['hash'],
    })
    if all_nan_columns:
        print(f"  [WARN] 训练集全 NaN 特征使用 0 回退: {all_nan_columns}")

    # ── Step 12: 条件独立性诊断仅使用训练数据 ──
    feature_independence_report(
        train_df, feature_columns, target_column=target_column,
        vif_exclude=['depth_from', 'depth_to'])

    # Sheet9 钻孔分类仅用于可视化，不进入模型特征或监督标签。
    try:
        from ACAWLR.hole_classification import load_sheet9_hole_classification
        classified_holes = load_sheet9_hole_classification(
            excel_path, area_ids=None)
        split_info['classified_holes'] = classified_holes
        counts = classified_holes['hole_class'].value_counts()
        print("  Sheet9钻孔分类: " + ", ".join(
            f"{name}={int(counts.get(name, 0))}"
            for name in ('工业', '矿化', '异常', '无矿化', '未分类')))
    except Exception as exc:
        split_info['classified_holes'] = None
        split_info['hole_classification_error'] = str(exc)
        print(f"  [WARN] Sheet9钻孔分类加载失败，分类叠图跳过: {exc}")

    industrial_holes = None
    if split_info.get('classified_holes') is not None:
        industrial_holes = split_info['classified_holes'].copy()
        industrial_holes = industrial_holes[
            industrial_holes['hole_class'].astype(str).eq('工业')].copy()
        split_info['industrial_holes'] = industrial_holes
        vprint(f"  Sheet9工业井: {len(industrial_holes)} 孔")
    else:
        split_info['industrial_holes'] = None
    if load_uranium_ref:
        try:
            u_ref = pd.read_excel(excel_path, sheet_name='Sheet7')
            if 'grid_code' in u_ref.columns and 'X' in u_ref.columns and 'Y' in u_ref.columns:
                u_ref = u_ref[['X', 'Y', 'grid_code']].dropna()
                from ACAWLR.sheet7_reference import reference_from_points
                split_info['uranium_ref'] = reference_from_points(u_ref, excel_path)
                ny, nx = split_info['uranium_ref']['grid'].shape
                print(f"  Sheet7 铀矿接受量: {len(u_ref)} 点 → 原生 {ny}×{nx} 网格 "
                      f"range=[{split_info['uranium_ref']['range'][0]:.4f}, "
                      f"{split_info['uranium_ref']['range'][1]:.4f}]")
        except Exception as e:
            print(f"  Sheet7 加载跳过: {e}")

    print(f"  [INFO] 岩性段加载: {len(df)} 段 × {len(feature_columns)} 特征; "
          f"矿区={area_list}; 正样本={df['target'].mean():.2%}")
    n_color = sum(1 for c in feature_columns if c.startswith('lith_color'))
    n_lith = sum(1 for c in feature_columns if c.startswith('lith_'))
    n_redox = sum(1 for c in feature_columns if c.startswith('redox'))
    vprint(f"    颜色: {n_color}, 岩性组: {n_lith}, redox: {n_redox}")
    if area_list:
        for a in area_list:
            n_a = (df[mining_area_col] == a).sum()
            vprint(f"      矿区{a}: {n_a} 段")

    # ── 坐标诊断 ──
    for sc in spatial_columns:
        if sc in df.columns:
            vprint(f"    {sc}: [{df[sc].min():.1f}, {df[sc].max():.1f}] "
                  f"中位数={df[sc].median():.1f}")
    if 'gone' in df.columns:
        n_gone1 = int((df['gone'] == 1).sum())
        n_gone0 = int((df['gone'] == 0).sum())
        vprint(f"  见底状态 (gone): {n_gone1} 已见底, {n_gone0} 未见底")

    return df, feature_columns, spatial_columns, target_column, area_list, split_info


# ==============================================================================
# Phase 0c: ASPNN特征增强 (v0.9.1) — 将体素各向异性特征注入Tabular数据
# ==============================================================================

def _fit_fold_local_proximity_prior(fit_df, query_df, spatial_columns, seed=42,
                                   sedimentary_config=None, sedimentary_source=None,
                                   spatial_config=None):
    """仅用 fit 复合孔拟合 3D ASPNN proximity prior 并预测 query。"""
    from ACAWLR.model_comparison import stable_hash
    from ACAWLR.spatial_proximity import (
        ExtendedWPCAASPNN3D,
        WPCAProximityTransformer,
        fit_proximity_classifier,
        predict_proximity_probability,
    )

    coord_cols = list(spatial_columns[:3])
    fit_points = fit_df[coord_cols].to_numpy(np.float64)
    query_points = query_df[coord_cols].to_numpy(np.float64)
    fit_groups = (fit_df['mining_area'].astype(str) + '|' +
                  fit_df['hole_id'].astype(str).str.strip().str.casefold())
    query_groups = (query_df['mining_area'].astype(str) + '|' +
                    query_df['hole_id'].astype(str).str.strip().str.casefold())
    overlap = set(fit_groups).intersection(set(query_groups))
    if overlap:
        raise ValueError(f'fold-local prior fit/query 复合孔重叠: {list(overlap)[:3]}')

    positive = fit_df['target'].to_numpy(dtype=float) > 0
    if positive.sum() < 2 or fit_df['target'].nunique() < 2:
        raise ValueError('fold-local prior 需要 fit 中同时有双类且至少两个正区间')
    physical = None
    if spatial_config is not None:
        settings = {**DEFAULT_SUPPORT_CONFIG, **spatial_config}
        physical = [settings['xy_bandwidth_m'], settings['xy_bandwidth_m'],
                    settings['z_bandwidth_m']]
    transformer = WPCAProximityTransformer(ndim=3, physical_bandwidths=physical).fit(
        fit_points[positive], groups=fit_groups.to_numpy()[positive])
    fit_encoding = transformer.transform(
        fit_points, groups=fit_groups.to_numpy(), exclude_same_group=True)
    query_encoding = transformer.transform(
        query_points, groups=query_groups.to_numpy(), exclude_same_group=False)
    interface = None
    fit_values, query_values = fit_encoding.values, query_encoding.values
    prior_model = ExtendedWPCAASPNN3D(seed=seed)
    if sedimentary_config is not None and sedimentary_config.get('enabled', False):
        from ACAWLR.sedimentary_interface import SedimentaryInterface
        from ACAWLR.spatial_proximity import GeologicalProximityASPNN
        reference = fit_df
        if sedimentary_source is not None:
            source_groups = (sedimentary_source['mining_area'].astype(str) + '|' +
                             sedimentary_source['hole_id'].astype(str).str.strip().str.casefold())
            reference = sedimentary_source[source_groups.isin(set(fit_groups))]
        try:
            interface = SedimentaryInterface.fit(reference, sedimentary_config)
        except (ValueError, ImportError, RuntimeError) as exc:
            print(f'  [WARN] fold-local sedimentary prior unavailable; zero-confidence geometry: {exc}')
        fit_geometry = (interface.prior_features(fit_points, include_availability=False) if interface is not None
                        else np.zeros((len(fit_df), 8), np.float32))
        query_geometry = (interface.prior_features(query_points, include_availability=False) if interface is not None
                          else np.zeros((len(query_df), 8), np.float32))
        fit_values = np.column_stack([fit_values, fit_geometry])
        query_values = np.column_stack([query_values, query_geometry])
        prior_model = GeologicalProximityASPNN(seed=seed)
    trained = fit_proximity_classifier(
        prior_model, fit_values,
        fit_df['target'].to_numpy(np.float32), n_epochs=30,
        patience=8, seed=seed)
    probability = (predict_proximity_probability(
        trained['model'], query_values) if len(query_df) else np.empty(0))
    return {
        'probability': probability,
        'available': query_encoding.available,
        'encoding': query_encoding.values,
        'nearest_distance': query_encoding.nearest_distance,
        'support_count': query_encoding.support_count,
        'model': trained['model'],
        'transformer': transformer,
        'sedimentary_interface': interface,
        'spatial_config': dict(spatial_config or {}),
        'geometry_availability_inputs': False,
        'fit_groups': sorted(set(fit_groups)),
        'model_fingerprint': stable_hash({
            'transformer': transformer.state_dict(),
            'fit_groups': sorted(map(str, set(fit_groups))),
            'seed': int(seed),
            'spatial_config': spatial_config,
            'geometry_availability_inputs': False,
            'sedimentary': interface.state['fingerprint'] if interface is not None else None,
            'architecture': prior_model.architecture_kind,
        }),
    }


def _build_full_train_wpca_grid_encoding(train_df, grid_points, spatial_columns):
    """Fit the same 3-D WPCA contract used by OOF tabular rows.

    The bridge's ``sample_aniso_at_points`` fields belong to the voxel ASPNN
    backbone and are not interchangeable with ``aspnn_wpca_*``.  Grid points
    therefore use a full-train WPCA transformer, with the same fixed-width
    absolute principal-frame proximity encoding as training.
    """
    from ACAWLR.spatial_proximity import WPCAProximityTransformer

    coord_cols = list(spatial_columns[:3])
    fit_points = train_df[coord_cols].to_numpy(np.float64)
    fit_groups = (train_df['mining_area'].astype(str) + '|' +
                  train_df['hole_id'].astype(str).str.strip().str.casefold())
    positive = train_df['target'].to_numpy(dtype=float) > 0
    positive_points = fit_points[positive]
    positive_groups = fit_groups.to_numpy()[positive]
    if len(positive_points) < 2:
        raise ValueError('full-train WPCA grid encoding needs at least two positive intervals')
    transformer = WPCAProximityTransformer(ndim=3).fit(
        positive_points, groups=positive_groups)
    query_groups = np.full(len(grid_points), None, dtype=object)
    return transformer.transform(
        np.asarray(grid_points, dtype=np.float64),
        groups=query_groups, exclude_same_group=False)


def _prior_support_reference(split_info):
    if split_info.get('_sheet7_soft_disabled', False):
        return None
    reference = split_info.get('_sheet7_soft_reference')
    if reference is None and split_info.get('uranium_ref') is not None:
        try:
            reference = Sheet7SoftReference(split_info['uranium_ref'])
        except (ValueError, KeyError, RuntimeError) as exc:
            split_info['_sheet7_soft_disabled'] = True
            print(f'  [WARN] Sheet7 soft reference disabled; spatial OOF retained: {exc}')
            return None
        split_info['_sheet7_soft_reference'] = reference
    return reference


def _attach_fold_support(frame, fit, spatial_columns, split_info, exclude_same_hole=False):
    support = fold_spatial_support(
        fit, frame, spatial_columns, config=split_info.get('oof_support_config'),
        sheet7=_prior_support_reference(split_info), exclude_same_hole=exclude_same_hole)
    result = frame.copy()
    for column in support:
        result[column] = support[column].to_numpy()
    return result


def _predict_deployment_prior(train_df, query_df, spatial_columns, split_info, area_key):
    from ACAWLR.spatial_proximity import predict_proximity_probability
    fitted = split_info.get('_oof_deployment_models', {}).get(area_key)
    local_info = dict(split_info)
    if fitted is not None and fitted.get('spatial_config'):
        local_info['oof_support_config'] = fitted['spatial_config']
    result = _attach_fold_support(query_df, train_df, spatial_columns, local_info)
    result['aspnn_prospect'] = .5
    result['aspnn_prior_available'] = False
    for axis in range(3):
        result[f'aspnn_wpca_{axis}'] = 0.
    result['aspnn_nearest_distance'] = 0.
    result['aspnn_support_count'] = 0.
    if fitted is not None and len(query_df):
        encoding = fitted['transformer'].transform(query_df[list(spatial_columns[:3])].to_numpy(float))
        values = encoding.values
        if getattr(fitted['model'], 'input_dim', 3) == 11:
            interface = fitted.get('sedimentary_interface')
            geometry = (interface.prior_features(query_df[list(spatial_columns[:3])].to_numpy(float),
                                               include_availability=fitted.get('geometry_availability_inputs', True))
                        if interface is not None else np.zeros((len(query_df), 8), np.float32))
            values = np.column_stack([values, geometry])
        result['aspnn_prospect'] = predict_proximity_probability(fitted['model'], values)
        result['aspnn_prior_available'] = encoding.available
        for axis in range(3):
            result[f'aspnn_wpca_{axis}'] = encoding.values[:, axis]
        result['aspnn_nearest_distance'] = encoding.nearest_distance
        result['aspnn_support_count'] = encoding.support_count
    return result


def _deployment_prior_state(split_info, area_key):
    fitted = split_info.get('_oof_deployment_models', {}).get(area_key)
    if fitted is None:
        return None
    reference = _prior_support_reference(split_info)
    return {'model_state_dict': {name: value.detach().cpu().clone()
                                for name, value in fitted['model'].state_dict().items()},
            'transformer_state': fitted['transformer'].state_dict(),
            'sedimentary_interface_state': (fitted['sedimentary_interface'].state
                                            if fitted.get('sedimentary_interface') is not None else None),
            'prior_input_dim': getattr(fitted['model'], 'input_dim', 3),
            'spatial_config': fitted.get('spatial_config', {}),
            'geometry_availability_inputs': fitted.get('geometry_availability_inputs', True),
            'fit_groups': fitted.get('fit_groups', []),
            'spatial_tuning': fitted.get('spatial_tuning', {}),
            'model_fingerprint': fitted['model_fingerprint'],
            'support_policy': {**DEFAULT_SUPPORT_CONFIG,
                               **split_info.get('oof_support_config', {}),
                               **fitted.get('spatial_config', {})},
            'sheet7_reference': reference.metadata if reference is not None else None,
            'target_source': 'real_training_fold_borehole_labels_only',
            'sheet7_creates_labels': False,
            'uses_voxel_probability': False,
            'source': 'fold_local_proximity_full_train_deployment',
            'uses_validation_test_labels': False}


def _select_fold_spatial_config(fit, spatial_columns, split_info, seed):
    from ACAWLR.spatial_tuning import select_spatial_parameters
    config = {**DEFAULT_SUPPORT_CONFIG, **split_info.get('oof_support_config', {})}
    tuning = split_info.get('spatial_tuning_config', {})
    if not tuning.get('enabled', False):
        return config, {'status': 'disabled', 'uses_outer_query_labels': False}
    if int(tuning.get('epochs', 20)) < 1:
        raise ValueError('spatial tuning requires at least one training epoch')

    def evaluate(inner_fit, inner_query, parameters, fold):
        from sklearn.metrics import average_precision_score, roc_auc_score
        from ACAWLR.datasets import make_hole_key_series
        local = {key: split_info[key] for key in
                 ('sedimentary_config', 'sedimentary_source_intervals',
                  'uranium_ref', '_sheet7_soft_disabled') if key in split_info}
        local.update({'schema_version': 2,
                      'train_holes': set(make_hole_key_series(inner_fit)),
                      'val_holes': set(make_hole_key_series(inner_query)), 'test_holes': set(),
                      'oof_support_config': parameters})
        data, prior_columns = _build_composite_hole_oof_prior(
            pd.concat([inner_fit, inner_query], ignore_index=True), local, spatial_columns,
            seed=seed + fold)
        from ACAWLR.datasets import split_frames_by_hole_key
        inner_train, inner_validation, _, _ = split_frames_by_hole_key(data, local)
        original = [column for column in tuning.get('feature_columns', [])
                    if column in data and not column.startswith('aspnn_')]
        if not original:
            raise ValueError('GNNWR spatial search requires configured raw feature columns')
        _, contract, _ = _tabular_feature_contract(inner_train, original, {
            'use_geological': True, 'original_feat_cols': original, 'aspnn_cols': prior_columns})
        train_ds = AugmentedTabularDataset(inner_train, contract['original_feat_cols'],
            contract['aspnn_cols'], 'target', spatial_columns, enable_noise=False)
        valid_ds = AugmentedTabularDataset(inner_validation, contract['original_feat_cols'],
            contract['aspnn_cols'], 'target', spatial_columns, scale_fn=None)
        valid_ds.X, valid_ds.spatial, valid_ds.aniso_features = train_ds.apply_scale_to_new(inner_validation)
        torch.manual_seed(seed + fold)
        model = GeologicalGNNWR(n_features=len(contract['original_feat_cols']),
            spatial_dim=len(spatial_columns), aniso_feat_dim=len(train_ds.encoding_indices),
            dense_layers=[64, 32, 16], drop_out=.2, n_priors=2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        labels = train_ds.y.flatten() > 0
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([(len(labels) - labels.sum()) / labels.sum()], dtype=torch.float32))
        loader = DataLoader(train_ds, batch_size=min(32, len(train_ds)), shuffle=True,
                            drop_last=len(train_ds) % 32 == 1,
                            generator=torch.Generator().manual_seed(seed + fold))
        model.train()
        for epoch in range(int(tuning.get('epochs', 20))):
            for features, spatial, encoding, priors, masks, target in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(features, spatial, encoding, prior_probability=priors,
                               prior_available=masks, return_logits=True)
                loss = loss_fn(logits, target)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite inner GNNWR training loss')
                loss.backward()
                optimizer.step()
        model.eval()
        predictions = []
        with torch.no_grad():
            for features, spatial, encoding, priors, masks, _ in DataLoader(valid_ds, batch_size=256):
                predictions.extend(model(features, spatial, encoding, prior_probability=priors,
                                         prior_available=masks).numpy().ravel())
        truth = valid_ds.y.ravel() > 0
        return {'ap': average_precision_score(truth, predictions),
                'auc': roc_auc_score(truth, predictions)}

    return select_spatial_parameters(fit, evaluate, config=config,
        candidates=tuning.get('candidates'), n_splits=int(tuning.get('n_splits', 3)))


def _build_composite_hole_oof_prior(df, split_info, spatial_columns, seed=42):
    """train 内生成复合孔 OOF prior；validation/test 仅由全部 train 孔拟合。"""
    from ACAWLR.datasets import split_frames_by_hole_key
    from ACAWLR.model_comparison import build_interval_contract, stable_hash
    from ACAWLR.spatial_training import SpatialCompositeHoleKFold

    train_df, val_df, test_df, _ = split_frames_by_hole_key(
        df, split_info, hole_col='hole_id', mining_area_col='mining_area')
    if train_df.empty:
        raise ValueError('无法为无训练行的数据构建 OOF prior')
    contract = build_interval_contract(train_df, target_col='target')
    n_groups = contract.group_keys.nunique()
    n_splits = min(5, n_groups)
    if n_splits < 2:
        raise ValueError('OOF prior 至少需要两个训练复合孔')

    outputs = []
    splitter = SpatialCompositeHoleKFold(n_splits=n_splits, seed=seed)
    for fit_idx, query_idx, context in splitter.split(contract):
        fit = contract.frame.iloc[fit_idx].copy()
        query = contract.frame.iloc[query_idx].copy()
        spatial_config, tuning_audit = _select_fold_spatial_config(
            fit, spatial_columns, split_info, seed + context['fold'])
        prediction = _fit_fold_local_proximity_prior(
            fit, query, spatial_columns, seed=seed + context['fold'],
            sedimentary_config=split_info.get('sedimentary_config'),
            sedimentary_source=split_info.get('sedimentary_source_intervals'),
            spatial_config=spatial_config)
        if split_info.get('sedimentary_config', {}).get('enabled', False):
            interface = prediction.get('sedimentary_interface')
            split_info.setdefault('sedimentary_oof_audit', []).append({
                'area': str(df['mining_area'].iloc[0]), 'fold': context['fold'],
                'geometry_available': interface is not None,
                'fit_groups': sorted(map(str, context['train_groups'])),
                'control_holes': interface.state.get('control_holes', []) if interface is not None else [],
                'geometry_fingerprint': interface.state.get('fingerprint') if interface is not None else None,
                'creates_positive_labels': False})
        fold = query[['row_id']].copy()
        fold['aspnn_prospect'] = prediction['probability']
        fold['aspnn_prior_available'] = prediction['available'].astype(bool)
        for axis in range(prediction['encoding'].shape[1]):
            fold[f'aspnn_wpca_{axis}'] = prediction['encoding'][:, axis]
        fold['aspnn_nearest_distance'] = prediction['nearest_distance']
        fold['aspnn_support_count'] = prediction['support_count']
        fold['aspnn_prior_fit_group_hash'] = stable_hash(
            sorted(map(str, context['train_groups'])))
        fold['aspnn_prior_model_fingerprint'] = prediction['model_fingerprint']
        support = fold_spatial_support(
            fit, query, spatial_columns, config=spatial_config,
            sheet7=_prior_support_reference(split_info))
        split_info.setdefault('spatial_oof_audit', []).append({
            'area': str(df['mining_area'].iloc[0]), 'fold': context['fold'],
            'support': support.attrs.get('provenance', {}), 'tuning': tuning_audit})
        for column in support:
            fold[column] = support[column].to_numpy()
        outputs.append(fold)
    train_prior = pd.concat(outputs, ignore_index=True)
    if train_prior['row_id'].duplicated().any() or set(train_prior['row_id']) != set(contract.frame['row_id']):
        raise RuntimeError('train OOF prior 行覆盖不完整或重复')

    result_parts = [contract.frame.merge(train_prior, on='row_id', how='left', validate='one_to_one')]
    full_train = contract.frame.copy()
    area_key = df['mining_area'].iloc[0]
    spatial_config, tuning_audit = _select_fold_spatial_config(
        full_train, spatial_columns, split_info, seed + 100)
    full_fitted = _fit_fold_local_proximity_prior(
        full_train, full_train.iloc[:0], spatial_columns, seed=seed + 100,
        sedimentary_config=split_info.get('sedimentary_config'),
        sedimentary_source=split_info.get('sedimentary_source_intervals'),
        spatial_config=spatial_config)
    full_fitted['spatial_tuning'] = tuning_audit
    if tuning_audit['status'] not in ('disabled', 'selected'):
        print(f"  [WARN] area{area_key}: spatial tuning={tuning_audit['status']}; configured scales retained")
    split_info.setdefault('_oof_deployment_models', {})[area_key] = full_fitted
    for split_name, query in (('validation', val_df), ('test', test_df)):
        if query.empty:
            continue
        query_contract = build_interval_contract(query, target_col='target')
        augmented = _predict_deployment_prior(
            full_train, query_contract.frame, spatial_columns, split_info, area_key)
        augmented['aspnn_prior_fit_group_hash'] = stable_hash(
            sorted(map(str, set(contract.group_keys))))
        augmented['aspnn_prior_model_fingerprint'] = full_fitted['model_fingerprint']
        result_parts.append(augmented)

    augmented = pd.concat(result_parts, ignore_index=True)
    if len(augmented) != len(df):
        raise RuntimeError(f'OOF增强行覆盖 {len(augmented)} != 原始 {len(df)}')
    prior_columns = PRIOR_COLUMNS + [
        'aspnn_wpca_0', 'aspnn_wpca_1', 'aspnn_wpca_2',
        'aspnn_nearest_distance', 'aspnn_support_count'] + SUPPORT_COLUMNS + PRIOR_MASK_COLUMNS
    return augmented, [column for column in prior_columns if not shortcut_feature(column)]


def augment_with_aspnn(df, feature_columns, spatial_columns, voxel_pipeline,
                        split_info=None):
    """
    使用训练折真实 target 生成空间 OOF，并附加孔间 Sheet7 二维软先验。
    不采样体素概率，不修改 target；bridge 仅为旧调用接口保留。

    Parameters
    ----------
    df : DataFrame — 原始 tabular 数据
    feature_columns : list — 原始特征列名
    spatial_columns : list — 空间坐标列
    voxel_pipeline : VoxelPredictionPipeline — 已训练的 ASPNN 管道
    split_info : dict or None — 钻孔级划分

    Returns
    -------
    df_aug : DataFrame — 含 ASPNN 特征列的数据
    aug_feature_cols : list — 新的完整特征列（原始 + ASPNN）
    bridge : VoxelToTabularBridge or None
    """
    if split_info is None:
        raise ValueError('ASPNN→GNNWR 增强要求复合孔 split_info，禁止 in-sample prior')
    from ACAWLR.datasets import split_frames_by_hole_key
    try:
        position_column = '__oof_input_position__'
        if position_column in df:
            raise ValueError(f'reserved OOF column: {position_column}')
        input_frame = df.copy()
        input_frame[position_column] = np.arange(len(df))
        oof_cols = PRIOR_COLUMNS + [
            'aspnn_wpca_0', 'aspnn_wpca_1', 'aspnn_wpca_2',
            'aspnn_nearest_distance', 'aspnn_support_count'] + SUPPORT_COLUMNS + PRIOR_MASK_COLUMNS
        oof_cols = [column for column in oof_cols if not shortcut_feature(column)]
        area_parts = []
        area_values = (sorted(input_frame['mining_area'].dropna().unique())
                       if 'mining_area' in input_frame.columns else [None])
        for area_value in area_values:
            area_frame = (input_frame[input_frame['mining_area'] == area_value].copy()
                          if area_value is not None else input_frame.copy())
            split_info.setdefault('_oof_deployment_models', {}).pop(area_value, None)
            try:
                area_oof, area_cols = _build_composite_hole_oof_prior(
                    area_frame, split_info, spatial_columns,
                    seed=int(split_info.get('seed', 42)) +
                    (int(area_value) if area_value is not None else 0))
                oof_cols = area_cols
                area_oof['aspnn_prior_fallback_reason'] = ''
            except Exception as area_exc:
                split_info.setdefault('_oof_deployment_models', {}).pop(area_value, None)
                area_oof = area_frame.copy()
                area_oof['aspnn_prospect'] = 0.5
                area_oof['aspnn_sheet7_prior'] = 0.5
                for axis in range(3):
                    area_oof[f'aspnn_wpca_{axis}'] = 0.0
                area_oof['aspnn_nearest_distance'] = 0.0
                area_oof['aspnn_support_count'] = 0.0
                area_oof['aspnn_prior_available'] = False
                area_oof['aspnn_sheet7_available'] = False
                area_oof['aspnn_prior_fallback_reason'] = str(area_exc)
                fit, validation, test, _ = split_frames_by_hole_key(
                    area_oof, split_info, hole_col='hole_id', mining_area_col='mining_area')
                area_oof = pd.concat([
                    _attach_fold_support(fit, fit, spatial_columns, split_info, True),
                    _attach_fold_support(validation, fit, spatial_columns, split_info),
                    _attach_fold_support(test, fit, spatial_columns, split_info)], ignore_index=True)
                print(f"  [WARN] [Augment] 矿区{area_value} OOF prior 不可用，使用显式中性先验: "
                      f"{area_exc}")
            area_parts.append(area_oof)
        df_oof = pd.concat(area_parts, ignore_index=True)
        if len(df_oof) != len(df):
            raise RuntimeError(f'分矿区 OOF 行覆盖 {len(df_oof)} != {len(df)}')
        if df_oof[position_column].duplicated().any():
            raise RuntimeError('OOF augmentation contains duplicate input rows')
        df_oof = df_oof.sort_values(position_column).drop(columns=position_column)
        df_oof.index = df.index
        bridge = None
        if voxel_pipeline is not None:
            try:
                bridge = voxel_pipeline.get_bridge()
            except Exception as bridge_exc:
                print(f'  [WARN] voxel bridge unavailable; dual priors retained: {bridge_exc}')
        print(f"  [INFO] 复合孔隔离 OOF prior: {len(df_oof)} 行 × {len(oof_cols)} 先验特征")
        vprint(f"    OOF prior 列={oof_cols}")
        return df_oof, list(feature_columns) + oof_cols, bridge
    except Exception as exc:
        print(f"  [WARN] [Augment] OOF prior 构建失败，禁止回退到 in-sample ASPNN: {exc}")
        return df, list(feature_columns), None


def _save_model_fields_npz(refined_maps, split_info, save_dir=None):
    """将精化模型场和铀参考网格持久化为 NPZ，供独立成图脚本使用。"""
    import os as _os
    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'docs', 'figure', 'uranium')
    _os.makedirs(save_dir, exist_ok=True)
    for area_key, rm in refined_maps.items():
        path = os.path.join(save_dir, f'refined_model_area{area_key}.npz')
        np.savez_compressed(
            path,
            prospect_2d=rm['prospect_2d'],
            grid_x=rm['grid_x'],
            grid_y=rm['grid_y'],
            metadata_json=json.dumps(_json_safe(rm.get('metadata', {})), ensure_ascii=False),
            voxel_fingerprint=str(rm.get('voxel_fingerprint', '')),
        )
        vprint(f"  [NPZ] 精化模型场已保存: {path}")
    ur = split_info.get('uranium_ref') if split_info else None
    if ur is not None:
        path = os.path.join(save_dir, 'uranium_ref_refined.npz')
        np.savez_compressed(
            path,
            grid=ur['grid'],
            grid_x=ur['grid_x'],
            grid_y=ur['grid_y'],
        )
        vprint(f"  [NPZ] uranium_ref 已保存: {path}")


def _save_aspnn_projection_npz(bridge, area_list, split_info, save_dir=None):
    """当 SpatialFieldRefiner 不可用时，保存 ASPNN 原生 2D 投影作为降级方案。"""
    import os as _os
    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'docs', 'figure', 'uranium')
    _os.makedirs(save_dir, exist_ok=True)
    for area_key in area_list:
        try:
            projection = bridge.project_prospect_2d(area_key)
        except Exception as exc:
            print(f"  [WARN] [NPZ] 矿区{area_key} ASPNN 投影失败，跳过: {exc}")
            continue
        if projection is None or len(projection) != 3:
            print(f"  [WARN] [NPZ] 矿区{area_key} ASPNN 投影返回格式无效，跳过")
            continue
        prospect_2d, grid_x, grid_y = projection
        if prospect_2d is None or grid_x is None or grid_y is None:
            print(f"  [WARN] [NPZ] 矿区{area_key} 无可用 raw ASPNN 投影，跳过")
            continue
        prospect_2d = np.asarray(prospect_2d)
        grid_x = np.asarray(grid_x)
        grid_y = np.asarray(grid_y)
        expected_shape = (len(grid_y), len(grid_x))
        if (prospect_2d.ndim != 2 or grid_x.ndim != 1 or grid_y.ndim != 1 or
                prospect_2d.shape != expected_shape or
                not np.isfinite(grid_x).all() or not np.isfinite(grid_y).all() or
                not np.isfinite(prospect_2d).any()):
            print(f"  [WARN] [NPZ] 矿区{area_key} ASPNN 投影形状/有限值无效，跳过")
            continue
        fingerprint = bridge.get_area_fingerprint(area_key)
        metadata = {
            'voxel_fingerprint': fingerprint,
            'bridge_fingerprint': bridge.bridge_fingerprint,
            'schema_version': 1,
            'projection': bridge.prospect_projection_info.get(area_key),
        }
        path = os.path.join(
            save_dir, f'refined_model_area{area_key}_aspnn_projection.npz')
        np.savez_compressed(
            path,
            prospect_2d=prospect_2d.astype(np.float32),
            grid_x=grid_x.astype(np.float32),
            grid_y=grid_y.astype(np.float32),
            metadata_json=json.dumps(metadata, ensure_ascii=False),
            voxel_fingerprint=str(fingerprint or ''),
        )
        vprint(f"  [NPZ] ASPNN 投影已保存: {path}")
    ur = split_info.get('uranium_ref') if split_info else None
    if ur is not None:
        path = os.path.join(save_dir, 'uranium_ref_aspnn_projection.npz')
        np.savez_compressed(
            path,
            grid=ur['grid'],
            grid_x=ur['grid_x'],
            grid_y=ur['grid_y'],
        )
        vprint(f"  [NPZ] uranium_ref 已保存: {path}")


# ==============================================================================
# Phase 1b: 空间场精化 (v0.9.2) — ASPNN 2D场 → SpatialFieldRefiner平滑
# ==============================================================================

def run_spatial_refinement(voxel_pipeline, df, split_info, area_list):
    """
    Stage 2 of two-stage architecture:
      ASPNN generates 2D fields → SpatialFieldRefiner learns spatial corrections.

    For each mining area:
      1. Extract ASPNN 2D fields (prospect + lithology + redox)
      2. Build ASPNNFieldDataset from drillhole locations
      3. Train SpatialFieldRefiner on residual correction
      4. Generate refined 2D prospect map

    Parameters
    ----------
    voxel_pipeline : VoxelPredictionPipeline or None
    df : DataFrame
    split_info : dict
    area_list : list

    Returns
    -------
    refined_maps : dict {area_key: {'prospect_2d': (H,W), 'grid_x': (W,), 'grid_y': (H,)}}
    refiner_models : dict {area_key: SpatialFieldRefiner}
    """
    if voxel_pipeline is None:
        vprint("  [Refiner] voxel_pipeline=None, 跳过空间精化")
        return {}, {}

    if os.environ.get('ACAWLR_OPTIONAL_DIAGNOSTICS', '0').strip().lower() not in {'1', 'true', 'yes'}:
        vprint("  [Step1b] optional diagnostics disabled; skip SpatialFieldRefiner")
        return {}, {}
    from ACAWLR.models import SpatialFieldRefiner
    from ACAWLR.datasets import ASPNNFieldDataset
    from ACAWLR.utils import ACAWLR_TabularTrainer

    bridge = voxel_pipeline.get_bridge()
    if bridge is None:
        print("  [Refiner] bridge创建失败, 跳过")
        return {}, {}

    refined_maps = {}
    refiner_models = {}

    for area_key in area_list:
        vprint(f"\n  --- 矿区{area_key} 空间场精化 ---")
        try:
            fields = bridge.project_all_fields_2d(area_key)
        except Exception as exc:
            print(f"    矿区{area_key}: ASPNN 场提取失败，跳过: {exc}")
            continue
        if fields is None:
            print(f"    矿区{area_key}: ASPNN 场提取失败, 跳过")
            continue

        # Step B: Build training dataset from drillholes
        hole_col = 'hole_id'
        from ACAWLR.datasets import split_frames_by_hole_key
        split_train, split_val, _, _ = split_frames_by_hole_key(
            df, split_info, hole_col=hole_col,
            mining_area_col='mining_area')
        train_df = split_train[split_train['mining_area'] == area_key].copy()
        val_df = split_val[split_val['mining_area'] == area_key].copy()

        if len(train_df) < 5 or len(val_df) == 0:
            print(f"    矿区{area_key}: 训练/验证数据不足 "
                  f"(train={len(train_df)}, val={len(val_df)}), 跳过")
            continue

        n_fields = sum(1 for k in fields if k.endswith('_2d'))
        train_probe = ASPNNFieldDataset(train_df, fields, scale_fn='minmax_scale')
        val_probe = ASPNNFieldDataset(val_df, fields, scale_fn='minmax_scale')
        if (train_probe.n_samples < 1 or val_probe.n_samples < 1 or
                len(np.unique(train_probe.y)) < 2):
            print(f"    矿区{area_key}: 有限样本不足或训练集单一类别，跳过")
            continue
        train_df = train_probe.dataframe
        val_df = val_probe.dataframe
        print(f"    ASPNN 场: {n_fields} 通道, "
              f"训练点={len(train_df)}, 验证点={len(val_df)} "
              f"(丢弃 train={train_probe.n_dropped_samples}, "
              f"val={val_probe.n_dropped_samples})")

        train_ds = train_probe
        val_ds = val_probe

        if train_ds.spatial_scale_info:
            val_ds.spatial, _ = train_ds.apply_scale_to_new(val_df)

        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

        # Step C: Train SpatialFieldRefiner
        model = SpatialFieldRefiner(
            n_aspnn_fields=train_ds.n_fields,
            spatial_dim=2,
            dense_layers=[16, 8],
            drop_out=0.2,
        )
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)

        trainer = ACAWLR_TabularTrainer(
            model, device=device,
            optimizer='Adam', lr=1e-3, weight_decay=1e-4,
            scheduler='Reduce',
            model_save_dir=f'./checkpoints/refiner_area{area_key}',
            log_dir=f'./logs/refiner_area{area_key}',
            use_class_weights=True,
            mode='binary',
        )

        # The trainer uses batch[0]=fields, batch[1]=spatial, batch[2]=y
        # SpatialFieldRefiner.forward() expects (aspnn_fields, spatial_coords)
        # We need to override the default train_epoch to call model correctly
        _train_refiner_epochs(
            trainer, model, train_loader, val_loader, device,
            n_epochs=50, early_stop_patience=15)
        checkpoint_path = os.path.join(trainer.model_save_dir, 'best_model.pt')
        if not os.path.exists(checkpoint_path):
            print(f"    矿区{area_key}: 没有本次运行的有效 checkpoint，跳过精化")
            continue
        trainer.load_best_model()

        refiner_models[area_key] = model

        # Step D: Generate refined 2D prospect map
        gy, gx = fields['grid_y'], fields['grid_x']
        H, W = len(gy), len(gx)
        gxx, gyy = np.meshgrid(gx, gy)
        grid_pts = np.column_stack([gxx.ravel(), gyy.ravel()])

        # Sample fields at all grid points
        grid_fields = bridge.sample_fields_at_points(grid_pts, area_key)
        if grid_fields is None:
            print(f"    矿区{area_key}: 网格采样失败")
            continue
        if not np.isfinite(grid_fields).all():
            print(f"    矿区{area_key}: 网格场含非有限值，跳过精化输出")
            continue

        # Normalize spatial coords
        if train_ds.spatial_scale_info:
            smin = train_ds.spatial_scale_info['min']
            smax = train_ds.spatial_scale_info['max']
            grid_spatial = (grid_pts - smin) / (smax - smin + 1e-8)
        else:
            grid_spatial = grid_pts

        # Predict refined
        model.eval()
        with torch.no_grad():
            gf_t = torch.as_tensor(grid_fields, dtype=torch.float32).to(device)
            gs_t = torch.as_tensor(grid_spatial, dtype=torch.float32).to(device)
            preds = model(gf_t, gs_t).cpu().numpy().flatten()

        refined_prospect = preds.reshape(H, W)
        if not np.isfinite(refined_prospect).all():
            print(f"    矿区{area_key}: 精化结果含非有限值，跳过精化输出")
            continue
        refined_maps[area_key] = {
            'prospect_2d': refined_prospect.astype(np.float32),
            'grid_x': gx, 'grid_y': gy,
        }

        # Quick eval
        from ACAWLR.utils import ProspectMetrics
        val_loss, val_metrics = trainer.validate_epoch(val_loader)
        r_val = float(np.corrcoef(
            refined_prospect.ravel()[:1000],
            fields['prospect_2d'].ravel()[:1000])[0, 1]) if refined_prospect.size > 10 else 0
        print(f"    矿区{area_key} Refiner: Val AUC={val_metrics.auc:.4f} "
              f"F1={val_metrics.f1:.4f}  r(ASPNN,refined)={r_val:.3f}")

    return refined_maps, refiner_models


def _train_refiner_epochs(trainer, model, train_loader, val_loader, device,
                           n_epochs=50, early_stop_patience=15, print_freq=10):
    """
    Custom training loop for SpatialFieldRefiner.
    Overrides the default train_epoch because the model signature differs
    from ACAWLR_Tabular (fields+spatial instead of features+spatial).
    """
    if val_loader is None:
        raise ValueError('SpatialFieldRefiner requires independent validation')
    optimizer = trainer.optimizer
    scheduler = trainer.scheduler
    criterion = trainer.criterion

    trainer.train_losses = []
    trainer.val_losses = []
    trainer.best_val_auc = 0.0
    trainer.best_val_ap = float('-inf')
    trainer.best_val_loss = float('inf')
    trainer.best_epoch = 0
    trainer.no_improve_epochs = 0

    history = {'train_losses': [], 'val_losses': [], 'best_epoch': 0,
               'checkpoint_saved': False, 'scheduler_effective_monitor': 'none'}

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            fields_b = batch[0].to(device)
            spatial_b = batch[1].to(device)
            y_b = batch[2].to(device)

            if not (torch.isfinite(fields_b).all() and
                    torch.isfinite(spatial_b).all() and
                    torch.isfinite(y_b).all()):
                continue
            optimizer.zero_grad()
            logits = model(fields_b, spatial_b, return_logits=True)
            loss = criterion(logits, y_b)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                continue
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all()
                   for p in model.parameters()):
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()
            total_loss += loss.item() * fields_b.size(0)

        train_loss = total_loss / len(train_loader.dataset)
        trainer.train_losses.append(train_loss)
        history['train_losses'].append(train_loss)

        # Validate
        model.eval()
        val_loss = 0.0
        all_preds, all_y = [], []
        with torch.no_grad():
            for batch in val_loader:
                fields_b = batch[0].to(device)
                spatial_b = batch[1].to(device)
                y_b = batch[2].to(device)
                if (not torch.isfinite(fields_b).all() or
                        not torch.isfinite(spatial_b).all() or
                        not torch.isfinite(y_b).all()):
                    continue
                logits = model(fields_b, spatial_b, return_logits=True)
                loss = criterion(logits, y_b)
                if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                    continue
                val_loss += loss.item() * fields_b.size(0)
                all_preds.append(torch.sigmoid(logits).cpu().numpy())
                all_y.append(y_b.cpu().numpy())

        if not all_preds:
            raise RuntimeError('SpatialFieldRefiner has no finite validation samples')
        val_loss = val_loss / len(val_loader.dataset)
        trainer.val_losses.append(val_loss)
        history['val_losses'].append(val_loss)

        from ACAWLR.utils import ProspectMetrics
        vp = np.concatenate(all_preds)
        vy = np.concatenate(all_y)
        if not (np.isfinite(vp).all() and np.isfinite(vy).all()):
            continue
        vm = ProspectMetrics(vy, vp, mode='binary')

        val_ap = float(getattr(vm, 'interval_pr_auc_ap', np.nan))
        val_auc = float(getattr(vm, 'auc', np.nan))
        val_mcc = float(getattr(vm, 'mcc', np.nan))
        scheduler_monitor = getattr(trainer, 'scheduler_monitor', 'val_loss')
        scheduler_monitor_used = scheduler_monitor
        scheduler_fallback_reason = None
        scheduler_value = val_loss
        if scheduler_monitor == 'val_ap' and np.isfinite(val_ap):
            scheduler_value = -val_ap
        elif scheduler_monitor == 'val_ap':
            scheduler_monitor_used = 'val_loss'
            scheduler_fallback_reason = 'val_ap_undefined'
        elif scheduler_monitor == 'val_auc' and np.isfinite(val_auc):
            scheduler_value = -val_auc
        elif scheduler_monitor == 'val_auc':
            scheduler_monitor_used = 'val_loss'
            scheduler_fallback_reason = 'val_auc_undefined'
        elif scheduler_monitor == 'val_mcc' and np.isfinite(val_mcc):
            scheduler_value = -val_mcc
        elif scheduler_monitor == 'val_mcc':
            scheduler_monitor_used = 'val_loss'
            scheduler_fallback_reason = 'val_mcc_undefined'
        elif scheduler_monitor == 'val_cls':
            scheduler_monitor_used = 'val_cls'

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(scheduler_value)
            else:
                scheduler.step()
        trainer.scheduler_effective_monitor = scheduler_monitor_used
        history['scheduler_effective_monitor'] = scheduler_monitor_used

        if epoch % print_freq == 0 or epoch == n_epochs - 1:
            print(f"    Epoch {epoch+1}/{n_epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"scheduler_monitor={scheduler_monitor_used} | "
                  f"scheduler_monitor_configured={scheduler_monitor} | "
                  f"scheduler_value={scheduler_value:.6g} | "
                  f"scheduler_fallback_reason={scheduler_fallback_reason or 'none'} | "
                  f"selection_metric=val_AP | Val AUC={vm.auc:.4f}")

        if np.isfinite(val_ap) and val_ap > trainer.best_val_ap:
            trainer.best_val_ap = val_ap
            trainer.best_val_auc = val_ap
            trainer.best_val_loss = val_loss
            trainer.best_epoch = epoch
            trainer.no_improve_epochs = 0
            # Save best model checkpoint (inline; ACAWLR_TabularTrainer has no save_checkpoint method)
            os.makedirs(trainer.model_save_dir, exist_ok=True)
            ckpt = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss, 'val_auc': vm.auc,
                'val_average_precision': val_ap,
                'best_val_ap': val_ap, 'best_val_auc': val_ap,
                'val_f1': vm.f1,
                'mode': 'binary',
                'scheduler_effective_monitor': scheduler_monitor_used,
            }
            torch.save(ckpt, os.path.join(trainer.model_save_dir, 'best_model.pt'))
            history['checkpoint_saved'] = True
        else:
            trainer.no_improve_epochs += 1
            if trainer.no_improve_epochs >= early_stop_patience:
                print(f"    Early stopping at epoch {epoch+1}")
                break

    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_epoch': trainer.best_epoch,
        'best_val_ap': trainer.best_val_ap,
        'best_val_loss': trainer.best_val_loss,
        'scheduler_state_dict': (scheduler.state_dict()
                                 if scheduler is not None else None),
        'scheduler_effective_monitor': history['scheduler_effective_monitor'],
        'mode': 'binary',
    }, os.path.join(trainer.model_save_dir, 'last_model.pt'))
    history['best_epoch'] = trainer.best_epoch
    history['last_checkpoint_saved'] = os.path.exists(
        os.path.join(trainer.model_save_dir, 'last_model.pt'))
    return history


# ==============================================================================
# Phase 1: 优化器对比
# ==============================================================================

OPTIMIZER_CACHE_FILE = os.path.join(DATA_DIR, '.optimizer_cache.json')
CACHE_FORMAT_VERSION = 4
CHECKPOINT_FORMAT_VERSION = 4


def _json_safe(value):
    """Convert numpy/container values to a deterministic JSON representation."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (set, frozenset)):
        return [_json_safe(v) for v in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        if np.isnan(value):
            return 'NaN'
        if np.isposinf(value):
            return 'Infinity'
        if np.isneginf(value):
            return '-Infinity'
        return float(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _dataset_preprocessing_state(dataset):
    """Extract train-fitted scaling state without serializing sample arrays."""
    state = {
        'version': 3,
        'fit_source': 'train',
        'constant_spatial_policy': 'zero_train_constant_axes',
        'scale_fn': getattr(dataset, 'scale_fn', None),
        'feature_columns': list(getattr(dataset, 'feature_columns', [])),
        'spatial_columns': list(getattr(dataset, 'spatial_columns', [])),
    }
    for name in ('x_scale_info', 'spatial_scale_info', 'aniso_scale_info'):
        value = getattr(dataset, name, None)
        if value is not None:
            state[name] = _json_safe(value)
    state['aniso_feature_columns'] = list(getattr(dataset, 'aniso_feature_columns', []))
    state['dual_prior'] = bool(getattr(dataset, 'dual_prior', False))
    return state


def build_training_fingerprint(df, feature_columns, spatial_columns,
                               target_column, split_info, model_config,
                               preprocessing=None, training_config=None):
    """Build a row-order-independent SHA-256 fingerprint for reusable artifacts."""
    fingerprint_columns = []
    for col in ['mining_area', 'hole_id', 'depth_from', 'depth_to',
                target_column, *feature_columns, *spatial_columns]:
        if col in df.columns and col not in fingerprint_columns:
            fingerprint_columns.append(col)
    canonical = df[fingerprint_columns].copy()
    for col in canonical.columns:
        if canonical[col].dtype == object:
            canonical[col] = canonical[col].map(
                lambda value: '<NA>' if pd.isna(value) else str(value))
    row_hashes = pd.util.hash_pandas_object(canonical, index=False).to_numpy(np.uint64)
    row_hashes.sort()

    split_payload = {
        name: split_info.get(name, set()) if split_info else set()
        for name in ('train_holes', 'val_holes', 'test_holes')
    }
    payload = {
        'cache_format_version': CACHE_FORMAT_VERSION,
        'columns': fingerprint_columns,
        'feature_columns': list(feature_columns),
        'spatial_columns': list(spatial_columns),
        'target_column': target_column,
        'row_hashes_sha256': hashlib.sha256(row_hashes.tobytes()).hexdigest(),
        'n_rows': int(len(canonical)),
        'split': split_payload,
        'seed': split_info.get('seed') if split_info else None,
        'preprocessing': preprocessing or {},
        'model_config': model_config,
        'training_config': training_config or {},
    }
    encoded = json.dumps(_json_safe(payload), ensure_ascii=False,
                         sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def save_pretrained_envelope(path, model, fingerprint, model_config,
                             feature_columns, spatial_columns, preprocessing):
    """Write versioned warm-start weights with their training contract."""
    torch.save({
        'checkpoint_format_version': CHECKPOINT_FORMAT_VERSION,
        'kind': 'pretrained_state_dict',
        'fingerprint': fingerprint,
        'model_config': _json_safe(model_config),
        'feature_columns': list(feature_columns),
        'spatial_columns': list(spatial_columns),
        'preprocessing': _json_safe(preprocessing),
        'anchor_parameterization_version': 'effective_softplus_v2',
        'state_dict': model.state_dict(),
    }, path)


def load_pretrained_envelope(path, expected_fingerprint=None):
    """Load new envelopes or legacy state dicts; reject unverifiable mismatches."""
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(artifact, dict) and 'state_dict' in artifact:
        version = int(artifact.get('checkpoint_format_version', 0))
        if version != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f'不支持的 checkpoint format version: {version}')
        if (expected_fingerprint is not None and
                artifact.get('fingerprint') != expected_fingerprint):
            raise ValueError('checkpoint fingerprint 与当前数据/配置不一致')
        return artifact
    if isinstance(artifact, dict) and 'model_state_dict' in artifact:
        return {'checkpoint_format_version': 1, 'kind': 'legacy_trainer',
                'state_dict': artifact['model_state_dict']}
    if isinstance(artifact, dict) and artifact and all(
            isinstance(v, torch.Tensor) for v in artifact.values()):
        return {'checkpoint_format_version': 1, 'kind': 'legacy_state_dict',
                'state_dict': artifact}
    raise ValueError('无法识别的 checkpoint 格式')


def _geological_aniso_feat_dim(aspnn_cols):
    """GeologicalGNNWR uses ASPNN prospect as anchor; only aspnn_cols[1:] are anisotropy encoding."""
    if 'aspnn_sheet7_prior' in aspnn_cols:
        return len([column for column in aspnn_cols
                    if column not in PRIOR_COLUMNS + PRIOR_MASK_COLUMNS
                    and not shortcut_feature(column)])
    return max(len(aspnn_cols) - 1, 1) if aspnn_cols else 1


def run_optimizer_comparison(df, feature_columns, spatial_columns, target_column,
                              split_info=None, bridge=None, area_name=None):
    """运行优化器+调度器对比, 返回最佳组合. 结果缓存到 JSON 文件中以加速重跑.

    v0.9.3: 支持分矿区训练. 当 area_name 不为 None 时, 仅使用该矿区数据,
    保存 per-area 预训练权重供 Step3 分区 warm-start.
    """
    from ACAWLR.utils import compare_optimizers_schedulers, OPTIMIZER_SCHEDULER_COMBOS
    import json, hashlib

    # The expensive 14-arm search is a diagnostic, not a required production
    # stage.  A fixed optimizer keeps the default pipeline reproducible; set
    # ACAWLR_OPTIONAL_DIAGNOSTICS=1 to run the registered benchmark.
    if os.environ.get('ACAWLR_OPTIONAL_DIAGNOSTICS', '0').strip().lower() not in {'1', 'true', 'yes'}:
        aspnn_cols = [c for c in feature_columns if c.startswith('aspnn_')]
        use_geological = bridge is not None and len(aspnn_cols) >= 3
        original_feat_cols = [c for c in feature_columns if not c.startswith('aspnn_')]
        aug_config = {
            'use_geological': use_geological,
            'original_feat_cols': original_feat_cols if use_geological else list(feature_columns),
            'aspnn_cols': aspnn_cols if use_geological else [],
            'geological_aniso_feat_dim': _geological_aniso_feat_dim(aspnn_cols)
            if use_geological else 0,
        }
        return ({'optimizer': 'Adam', 'scheduler': 'Reduce', 'metrics': None}, [],
                (None, None, None, len(feature_columns), len(spatial_columns)),
                'binary', aug_config, None)
    area_label = f'矿区{area_name}' if area_name is not None else '全地区'
    area_suffix = f'_area{area_name}' if area_name is not None else ''

    # v0.5.1: 固定二元分类模式 (厚度作为体素特征通道, 不作为训练目标)
    mode = 'binary'

    # ── 分矿区过滤 ──
    if area_name is not None and 'mining_area' in df.columns:
        df = df[df['mining_area'] == area_name].copy()
        if len(df) < 10:
            print(f"  [{area_label}] 数据不足 ({len(df)}段), 跳过优化器对比")
            return None

    # ── 使用统一划分 (v0.5.1) 或 YAML 配置 ──
    if split_info is not None:
        from ACAWLR.datasets import split_frames_by_hole_key
        original_split_info = split_info
        train_df, val_df, test_df, normalized_split = split_frames_by_hole_key(
            df, original_split_info, hole_col='hole_id', mining_area_col='mining_area')
        split_info = dict(original_split_info)
        split_info.update(normalized_split)
        print(f"  [{area_label}] 使用统一划分: train={len(train_df)} val={len(val_df)} test={len(test_df)}")
        if len(train_df) == 0:
            print(f"  [{area_label}] 训练集为空 (该矿区全部归入测试集), 跳过优化器对比")
            return None
    else:
        from ACAWLR.spatial_training import spatial_train_validation_test
        train_df, val_df, test_df = spatial_train_validation_test(
            df, test_ratio=0.2, valid_ratio=0.1,
            hole_col='hole_id', area_col='mining_area')
    n_features = len(feature_columns)
    spatial_dim = len(spatial_columns)

    # v0.9.1: 检测 ASPNN 增强列
    aspnn_cols = [c for c in feature_columns if c.startswith('aspnn_')]
    use_geological = (bridge is not None and len(aspnn_cols) >= 3)

    if use_geological:
        # 使用 ASPNN 增强数据集
        original_feat_cols = [c for c in feature_columns if not c.startswith('aspnn_')]
        n_orig = len(original_feat_cols)
        train_ds = AugmentedTabularDataset(
            train_df, original_feat_cols, aspnn_cols, target_column,
            spatial_columns, scale_fn='minmax_scale', enable_noise=True)
        val_ds = AugmentedTabularDataset(
            val_df, original_feat_cols, aspnn_cols, target_column,
            spatial_columns, scale_fn=None)
        test_ds = AugmentedTabularDataset(
            test_df, original_feat_cols, aspnn_cols, target_column,
            spatial_columns, scale_fn=None)
        if train_ds.x_scale_info:
            val_X, val_sp, val_aniso = train_ds.apply_scale_to_new(val_df)
            val_ds.X, val_ds.spatial, val_ds.aniso_features = val_X, val_sp, val_aniso
            test_X, test_sp, test_aniso = train_ds.apply_scale_to_new(test_df)
            test_ds.X, test_ds.spatial, test_ds.aniso_features = test_X, test_sp, test_aniso

        geo_aniso_dim = _geological_aniso_feat_dim(aspnn_cols)
        model_class = GeologicalGNNWR
        model_kwargs = {'n_features': n_orig, 'spatial_dim': spatial_dim,
                        'aniso_feat_dim': geo_aniso_dim,
                        'n_priors': 2 if 'aspnn_sheet7_prior' in aspnn_cols else 1,
                        'dense_layers': [64, 32, 16], 'drop_out': 0.2,
                        'mode': 'thickness' if mode == 'regression' else 'binary'}
        print(f"  [Step2 {area_label}] 使用 GeologicalGNNWR: n_features={n_orig} "
              f"aspnn_cols={len(aspnn_cols)} aniso_dim={geo_aniso_dim} "
              f"(aspnn_prospect作为anchor, 不计入aniso_dim)")
    else:
        # 回退: 标准 tabular 数据集
        original_feat_cols = feature_columns
        train_ds = TabularProspectDataset(train_df, feature_columns, target_column,
                                           spatial_columns, scale_fn='minmax_scale',
                                           enable_noise=True)
        val_ds = TabularProspectDataset(val_df, feature_columns, target_column,
                                         spatial_columns, scale_fn=None)
        test_ds = TabularProspectDataset(test_df, feature_columns, target_column,
                                          spatial_columns, scale_fn=None)
        if train_ds.x_scale_info:
            val_ds.X, val_ds.spatial = train_ds.apply_scale_to_new(val_df)
            test_ds.X, test_ds.spatial = train_ds.apply_scale_to_new(test_df)

        model_class = ACAWLR_Tabular
        model_kwargs = {'n_features': n_features, 'spatial_dim': spatial_dim,
                        'dense_layers': [64, 32, 16], 'drop_out': 0.2,
                        'mode': 'thickness' if mode == 'regression' else 'binary'}
        print(f"  [Step2 {area_label}] 回退到 ACAWLR_Tabular (无 ASPNN 增强)")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    # ── 分矿区缓存 + 权重路径 ──
    per_area_cache_file = os.path.join(DATA_DIR, f'.optimizer_cache{area_suffix}.json')
    per_area_pretrained_path = os.path.join(DATA_DIR, f'pretrained_best{area_suffix}.pt')

    # 数据内容、复合孔划分、训练预处理和关键训练配置共同决定缓存身份。
    preprocessing_state = _dataset_preprocessing_state(train_ds)
    training_config = {
        'mode': mode,
        'area_name': area_name,
        'use_geological': use_geological,
        'geological_aniso_dim': _geological_aniso_feat_dim(aspnn_cols) if use_geological else 0,
        'optimizer_scheduler_combos': OPTIMIZER_SCHEDULER_COMBOS,
        'n_epochs': 40,
        'early_stop': 15,
        'selection_metric': 'validation_AP',
        'threshold_source': 'validation',
        'interval_contract': 'atomic_v1',
        'prior_contract': 'composite_hole_oof_v1',
        'bridge_fingerprint': (getattr(bridge, 'bridge_fingerprint', None)
                               if bridge is not None else None),
    }
    data_hash = build_training_fingerprint(
        df, feature_columns, spatial_columns, target_column, split_info,
        {'class': model_class.__name__, 'kwargs': model_kwargs},
        preprocessing=preprocessing_state, training_config=training_config)
    cache_entry = None
    cache_file = per_area_cache_file if area_name is not None else OPTIMIZER_CACHE_FILE
    pretrained_path = per_area_pretrained_path if area_name is not None else PRETRAINED_BEST_PATH

    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r') as f:
                cache = json.load(f)
            if (cache.get('cache_format_version') == CACHE_FORMAT_VERSION and
                    cache.get('fingerprint') == data_hash):
                cache_entry = cache
                print(f"  [OK] 从缓存加载优化器对比结果 ({area_label}, sha256={data_hash[:12]}…)")
            elif cache:
                print(f"  [INFO] 旧版或不匹配缓存已失效，将重新训练: {cache_file}")
        except Exception:
            pass

    if cache_entry:
        best_opt, best_sch = cache_entry['best_opt'], cache_entry['best_sch']
        best_result = {'optimizer': best_opt, 'scheduler': best_sch,
                       'metrics': cache_entry.get('best_score', 0)}
        all_results = cache_entry.get('all_results', [])
    else:
        best_result, all_results = compare_optimizers_schedulers(
            train_loader, val_loader, test_loader,
            model_class=model_class, model_kwargs=model_kwargs,
            combos=OPTIMIZER_SCHEDULER_COMBOS, n_epochs=40, early_stop=15,
            log_dir=f'./training_logs{area_suffix}', mode=mode,
            aniso_enabled=use_geological)

        # ── 保存缓存 + 最佳模型权重 (仅当结果有效时) ──
        if best_result is not None:
            try:
                best_opt = best_result['optimizer']
                best_sch = best_result['scheduler']
                cache = {
                    'cache_format_version': CACHE_FORMAT_VERSION,
                    'fingerprint': data_hash,
                    'best_opt': best_opt,
                    'best_sch': best_sch,
                    'best_score': (best_result['metrics'].rmse if mode == 'regression'
                                   else best_result['metrics'].interval_pr_auc_ap),
                    'selection_metric': ('validation_RMSE' if mode == 'regression'
                                         else 'validation_AP'),
                    'mode': mode,
                    'model_config': _json_safe(
                        {'class': model_class.__name__, 'kwargs': model_kwargs}),
                    'preprocessing': _json_safe(preprocessing_state),
                    'training_config': _json_safe(training_config),
                }
                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump(cache, f, ensure_ascii=False, sort_keys=True)
                vprint(f"  [OK] 优化器对比结果已缓存: {cache_file}")
                save_pretrained_envelope(
                    pretrained_path, best_result['model'], data_hash,
                    {'class': model_class.__name__, 'kwargs': model_kwargs},
                    feature_columns, spatial_columns, preprocessing_state)
                vprint(f"  [OK] 最佳模型权重 envelope 已保存: {pretrained_path}")
            except Exception:
                pass
        else:
            raise RuntimeError(f"所有优化器+调度器组合均训练失败 ({area_label})")

    # v0.9.1: 返回增强配置供 Step3 使用
    aug_config = {
        'use_geological': use_geological,
        'original_feat_cols': original_feat_cols,
        'aspnn_cols': aspnn_cols,
        'geological_aniso_feat_dim': _geological_aniso_feat_dim(aspnn_cols) if use_geological else 0,
    }
    result = (best_result, all_results,
              (train_df, val_df, test_df, n_features, spatial_dim), mode, aug_config,
              pretrained_path)  # v0.9.3: 新增 pretrained_path 返回值
    return result


# ==============================================================================
# Phase 2: 用最佳模型训练并生成所有可视化
# ==============================================================================

def run_final_training_and_viz(df, feature_columns, spatial_columns, target_column,
                                area_list, best_opt, best_sch, mode='binary',
                                skip_viz=False, split_info=None,
                                aug_config=None, bridge=None,
                                pretrained_paths=None,
                                area_best_opts=None, area_best_schs=None,
                                area_aug_configs=None):
    """
    用最佳优化器+调度器组合训练最终模型。
    分矿区和全矿区分别处理, 全矿区训练时自动加权(1区>2区>3区=0)。

    v0.9.1: 当 aug_config.use_geological=True 时使用 GeologicalGNNWR +
            AugmentedTabularDataset 替代 ACAWLR_Tabular。
    v0.9.3: pretrained_paths/area_best_opts/area_best_schs 支持分矿区独立配置.

    skip_viz=True: 仅训练+评估, 跳过所有可视化 (Shapley/3D/前景/厚度),
                   图表统一在 generate_deferred_viz() 中批量生成。
    """
    vprint(f"  用最佳组合训练最终模型 (mode=binary, 分矿区)")

    spatial_dim = len(spatial_columns)
    n_features = len(feature_columns)
    has_areas = len(area_list) > 0

    # 处理列表: 仅分矿区 (v0.9.1: 全矿区不再独立训练)
    process_list = area_list if has_areas else [None]

    all_results = {}

    for area_name in process_list:
        area_suffix = f'_area{area_name}' if area_name is not None else ''
        area_aug_config = _get_area_entry(area_aug_configs, area_name, aug_config)
        area_feature_columns = list(feature_columns)
        area_label = f'矿区{area_name}' if area_name is not None else '全部'
        vprint(f"  {area_label}")

        # ── 数据 ──
        area_df = df[df['mining_area'] == area_name].copy() if area_name is not None else df.copy()
        area_weights_map = None
        n_holes_area = area_df['hole_id'].nunique() if 'hole_id' in area_df.columns else len(area_df)
        if n_holes_area < 2:
            print(f"  [WARN] {area_label}: 钻孔不足 ({n_holes_area}<2), 跳过")
            continue
        if len(area_df) < 10:
            print(f"  [WARN] {area_label}: 样本不足 ({len(area_df)}), 跳过")
            continue

        # ── 空间参数 ──
        # v0.5.1: 使用预定义成图范围 (分矿区+全矿区均有配置)
        plot_x_range = None
        plot_y_range = None
        bounds = AREA_PLOT_BOUNDS.get(area_name, {})
        plot_x_range = bounds.get('x_range')
        plot_y_range = bounds.get('y_range')
        if plot_x_range:
            vprint(f"  成图范围: X{plot_x_range} Y{plot_y_range}")

        sp = compute_spatial_params(area_df, x_range=plot_x_range, y_range=plot_y_range)
        area_df_clean = sp.pop('df_clean')
        classified_for_area = (split_info.get('classified_holes')
                               if split_info is not None else None)
        if classified_for_area is not None and len(classified_for_area):
            classified_for_area = classified_for_area[
                classified_for_area['mining_area'].eq(area_name)].copy()
            sp['classified_holes'] = classified_for_area
        fig_dir = f'./figure/tabular{area_suffix}'
        os.makedirs(fig_dir, exist_ok=True)

        # ── 拆分 (v0.5.1: 优先使用统一划分) ──
        if split_info is not None and 'hole_id' in area_df_clean.columns:
            from ACAWLR.datasets import split_frames_by_hole_key
            train_df, val_df, test_df, _ = split_frames_by_hole_key(
                area_df_clean, split_info, hole_col='hole_id',
                mining_area_col='mining_area')
            if len(train_df) == 0:
                print(f"  {area_label}: 训练集为空 (该矿区全部归入测试集), 跳过训练, "
                      f"仅用测试集评估")
                # 仍可对测试集做可视化, 但无法训练模型 → 记录跳过
                all_results[area_name] = {
                    'skipped': True, 'test_df': test_df,
                    'area_df_clean': area_df_clean, 'sp': sp,
                    'fig_dir': fig_dir, 'area_suffix': area_suffix,
                    'area_label': area_label,
                }
                continue
        else:
            from ACAWLR.spatial_training import spatial_train_validation_test
            train_df, val_df, test_df = spatial_train_validation_test(
                area_df_clean, test_ratio=0.2, valid_ratio=0.1,
                hole_col='hole_id', area_col='mining_area')

        # 空验证集只能从训练孔整体留出；测试集绝不参与早停或阈值校准。
        test_available = len(test_df) > 0
        eval_split_name = 'test' if test_available else None
        eval_df = test_df.copy() if test_available else test_df.iloc[0:0].copy()
        validation_origin = 'configured'
        if len(train_df) == 0:
            print(f"  {area_label}: 训练集为空, 跳过")
            all_results[area_name] = {
                'skipped': True, 'skip_reason': 'empty_train_split',
                'test_df': test_df, 'test_available': test_available,
                'area_df_clean': area_df_clean, 'sp': sp,
                'fig_dir': fig_dir, 'area_suffix': area_suffix,
                'area_label': area_label,
            }
            continue
        if len(val_df) == 0:
            from ACAWLR.spatial_training import spatial_validation_holdout
            train_df, val_df, heldout_keys = spatial_validation_holdout(
                train_df, ratio=0.2, hole_col='hole_id', area_col='mining_area')
            if len(val_df) == 0 or len(train_df) == 0:
                print(f"  {area_label}: 无法从训练孔建立独立验证集, 跳过")
                all_results[area_name] = {
                    'skipped': True,
                    'skip_reason': 'insufficient_validation_holes',
                    'test_df': test_df, 'test_available': test_available,
                    'area_df_clean': area_df_clean, 'sp': sp,
                    'fig_dir': fig_dir, 'area_suffix': area_suffix,
                    'area_label': area_label,
                }
                continue
            validation_origin = 'train_hole_holdout'
            print(f"  [WARN] {area_label}: 验证集为空, 从训练集中按复合钻孔键留出 "
                  f"{len(heldout_keys)} 孔/{len(val_df)} 段")
        if not test_available:
            print(f"  [WARN] {area_label}: 无独立测试集，仅保留验证诊断和部署预测")
        area_feature_columns, area_aug_config, input_audit = _tabular_feature_contract(
            train_df, feature_columns, area_aug_config)
        n_features = len(area_feature_columns)
        if input_audit['dropped_constant_features']:
            print(f"  [WARN] {area_label}: 剔除训练期常量特征 "
                  f"{input_audit['dropped_constant_features']}")
        if input_audit['prior_requested'] and input_audit['prior_mode'] == 'disabled':
            print(f"  [WARN] {area_label}: 无可用 OOF prior，使用无 prior 基线模型")
        if input_audit['spatial_constant_axes']:
            print(f"  [WARN] {area_label}: 单孔/退化空间轴 "
                  f"{input_audit['spatial_constant_axes']} 按训练常量轴置零；外推仅供诊断")
        with open(os.path.join(fig_dir, 'tabular_input_audit.json'), 'w', encoding='utf-8') as handle:
            reference = _prior_support_reference(split_info)
            input_audit['support_policy'] = {**DEFAULT_SUPPORT_CONFIG,
                                             **split_info.get('oof_support_config', {})}
            input_audit['sheet7_reference'] = reference.metadata if reference is not None else None
            input_audit['spatial_oof_audit'] = [record for record in
                split_info.get('spatial_oof_audit', []) if record['area'] == str(area_name)]
            fitted_prior = _get_area_entry(split_info.get('_oof_deployment_models', {}), area_name)
            input_audit['deployment_spatial_config'] = (fitted_prior or {}).get('spatial_config', {})
            input_audit['deployment_spatial_tuning'] = (fitted_prior or {}).get('spatial_tuning', {})
            input_audit['evaluation_role'] = (
                'diagnostic_sheet7_assisted' if area_aug_config.get('use_geological')
                and reference is not None and not reference.metadata['source_independent']
                else 'independent_test')
            json.dump(input_audit, handle, ensure_ascii=False, indent=2)
        if input_audit['evaluation_role'] == 'diagnostic_sheet7_assisted':
            print(f'  [WARN] {area_label}: Sheet7来源独立性未确认；双先验评估仅供诊断')
        # v0.9.1: 根据 aug_config 决定使用增强数据还是标准数据
        use_geo = (area_aug_config is not None and
                   area_aug_config.get('use_geological', False))
        if use_geo:
            original_cols = area_aug_config['original_feat_cols']
            aspnn_cols = area_aug_config['aspnn_cols']
            n_orig = len(original_cols)
            train_ds = AugmentedTabularDataset(
                train_df, original_cols, aspnn_cols, target_column,
                spatial_columns, scale_fn='minmax_scale', enable_noise=True)
            val_ds = AugmentedTabularDataset(
                val_df, original_cols, aspnn_cols, target_column,
                spatial_columns, scale_fn=None)
            test_ds = AugmentedTabularDataset(
                eval_df, original_cols, aspnn_cols, target_column,
                spatial_columns, scale_fn=None)
            if train_ds.x_scale_info:
                vX, vS, vA = train_ds.apply_scale_to_new(val_df)
                val_ds.X, val_ds.spatial, val_ds.aniso_features = vX, vS, vA
                tX, tS, tA = train_ds.apply_scale_to_new(eval_df)
                test_ds.X, test_ds.spatial, test_ds.aniso_features = tX, tS, tA
        else:
            original_cols = area_feature_columns
            n_orig = n_features
            train_ds = TabularProspectDataset(train_df, area_feature_columns, target_column,
                                               spatial_columns, scale_fn='minmax_scale',
                                               enable_noise=True)
            val_ds = TabularProspectDataset(val_df, area_feature_columns, target_column,
                                             spatial_columns, scale_fn=None)
            test_ds = TabularProspectDataset(eval_df, area_feature_columns, target_column,
                                              spatial_columns, scale_fn=None)
            if train_ds.x_scale_info:
                val_ds.X, val_ds.spatial = train_ds.apply_scale_to_new(val_df)
                test_ds.X, test_ds.spatial = train_ds.apply_scale_to_new(eval_df)

        # ── 训练 (warm-start + 微调, 不再跳过) ──
        # v0.9.3: 分矿区 warm-start — 优先使用本矿区预训练权重
        _pp = (pretrained_paths or {}).get(area_name) if pretrained_paths else None
        _pretrained_src = _pp if (_pp and os.path.exists(_pp)) else (
            PRETRAINED_BEST_PATH if os.path.exists(PRETRAINED_BEST_PATH) else None)
        warm_start = False
        if _pretrained_src and os.path.exists(_pretrained_src):
            try:
                pretrained_artifact = load_pretrained_envelope(_pretrained_src)
                saved_features = pretrained_artifact.get('feature_columns')
                if saved_features is not None and list(saved_features) != area_feature_columns:
                    raise ValueError('warm-start feature names/order differ from retained train features')
                saved_preprocessing = pretrained_artifact.get('preprocessing') or {}
                if (saved_preprocessing and saved_preprocessing.get('constant_spatial_policy')
                        != 'zero_train_constant_axes'):
                    raise ValueError('warm-start uses an incompatible constant-spatial scaling contract')
                pretrained_state = pretrained_artifact['state_dict']
                if pretrained_artifact.get('kind', '').startswith('legacy'):
                    print(f"  [WARN] 使用 legacy checkpoint，只执行结构兼容校验: {_pretrained_src}")
                if use_geo:
                    temp_model = GeologicalGNNWR(n_features=n_orig, spatial_dim=spatial_dim,
                                                 aniso_feat_dim=_geological_aniso_feat_dim(aspnn_cols),
                                                 n_priors=2 if 'aspnn_sheet7_prior' in aspnn_cols else 1,
                                                 dense_layers=[64, 32, 16], drop_out=0.2,
                                                 mode=mode)
                else:
                    temp_model = ACAWLR_Tabular(n_features=n_features, spatial_dim=spatial_dim,
                                               dense_layers=[64, 32, 16], drop_out=0.2,
                                               mode=mode)
                missing, unexpected = temp_model.load_state_dict(pretrained_state, strict=False)
                if len(missing) == 0 and len(unexpected) == 0:
                    warm_start = True
                    vprint(f"  [OK] Warm-start: 从 {_pretrained_src} 加载 (所有权重匹配)")
                else:
                    if missing:
                        print(f"  [WARN] 缺少{len(missing)}层: {list(missing)[:5]}...")
                    if unexpected:
                        print(f"  [WARN] 多余{len(unexpected)}层: {list(unexpected)[:5]}...")
                    print(f"  [WARN] 特征列变更, 跳过warm-start, 从头训练")
            except Exception as e:
                print(f"  [WARN] 加载预训练权重失败: {e}, 从头训练")

        if use_geo:
            _aniso_dim = _geological_aniso_feat_dim(aspnn_cols)
            model = GeologicalGNNWR(n_features=n_orig, spatial_dim=spatial_dim,
                                    aniso_feat_dim=_aniso_dim,
                                    n_priors=2 if 'aspnn_sheet7_prior' in aspnn_cols else 1,
                                    dense_layers=[64, 32, 16], drop_out=0.2,
                                    mode=mode)
        else:
            model = ACAWLR_Tabular(n_features=n_features, spatial_dim=spatial_dim,
                                   dense_layers=[64, 32, 16], drop_out=0.2,
                                   mode=mode)
        if warm_start:
            model.load_state_dict(pretrained_state, strict=False)
        ft_lr = 1e-4 if warm_start else 1e-3
        # v0.9.3: 分矿区 opt/sch — 优先使用本矿区最佳组合
        _opt = (area_best_opts or {}).get(area_name, best_opt)
        _sch = (area_best_schs or {}).get(area_name, best_sch)
        print(f"  [INFO] {area_label}: model={type(model).__name__}, "
              f"train/validation/test={len(train_df)}/{len(val_df)}/{len(test_df)}, "
              f"features={n_orig}, optimizer={_opt}+{_sch}, warm_start={warm_start}")
        trainer = ACAWLR_TabularTrainer(
            model, optimizer=_opt, lr=ft_lr, weight_decay=1e-4,
            scheduler=_sch if _sch != 'None' else None,
            model_save_dir=f'./checkpoints/acawlr{area_suffix}',
            log_dir=f'./logs/acawlr{area_suffix}',
            use_class_weights=(mode == 'binary'),
            aniso_enabled=use_geo,
            mode=mode,
            artifact_metadata={
                'feature_columns': list(area_feature_columns),
                'original_feature_columns': list(original_cols),
                'spatial_columns': list(spatial_columns),
                'preprocessing': _dataset_preprocessing_state(train_ds),
                'input_audit': input_audit,
                'validation_origin': validation_origin,
                'prior_mode': input_audit['prior_mode'],
                'model_type': type(model).__name__,
                'prior_columns': PRIOR_COLUMNS if use_geo and 'aspnn_sheet7_prior' in aspnn_cols else [],
                'prior_available_columns': PRIOR_MASK_COLUMNS if use_geo and 'aspnn_sheet7_prior' in aspnn_cols else [],
                'prior_policy': input_audit,
                'oof_deployment': _deployment_prior_state(split_info, area_name),
            })
        if mode == 'binary':
            trainer.set_class_weights(train_ds)
        # 只保留 pos_weight，不再叠加矿区 sample_weights (避免三层偏置叠加)
        history = trainer.train(DataLoader(train_ds, batch_size=32, shuffle=True),
                      DataLoader(val_ds, batch_size=64, shuffle=False),
                      n_epochs=80, early_stop_patience=20, print_freq=10)
        trainer.load_best_model()

        # ── 阈值校准 + 独立测试评估 ──
        calib_thresh = 0.5
        if mode == 'binary':
            calib_thresh = trainer.calibrate_threshold(
                DataLoader(val_ds, batch_size=64),
                metrics='recall_at_precision', min_precision=0.30)
        validation_preds = trainer.predict(DataLoader(val_ds, batch_size=64))
        validation_y = val_ds.y.flatten()
        validation_df_viz = val_df.copy()
        validation_df_viz['prediction'] = np.asarray(validation_preds).flatten()
        if mode == 'regression':
            validation_metrics = ProspectMetrics(
                np.expm1(validation_y),
                np.expm1(np.asarray(validation_preds).flatten()), mode=mode)
        else:
            validation_metrics = ProspectMetrics(
                validation_y, validation_preds,
                threshold=calib_thresh, mode=mode)

        metrics = None
        test_df_viz = test_df.iloc[0:0].copy()
        if test_available:
            test_preds = trainer.predict(DataLoader(test_ds, batch_size=64))
            test_y = test_ds.y.flatten()
            test_df_viz = eval_df.copy()
            if mode == 'regression':
                test_y_eval = np.expm1(test_y)
                test_preds_eval = np.expm1(test_preds.flatten())
                metrics = ProspectMetrics(test_y_eval, test_preds_eval, mode=mode)
            else:
                metrics = ProspectMetrics(
                    test_y, test_preds, threshold=calib_thresh, mode=mode)
                predicted_positive = np.asarray(test_preds).reshape(-1) >= calib_thresh
                if predicted_positive.all() or not predicted_positive.any():
                    print(f"  [WARN] {area_label}: 冻结阈值在独立测试集产生单类预测 "
                          f"(阳性比例={predicted_positive.mean():.1%})；保留真实混淆矩阵")
            if mode == 'regression':
                vprint(f"  独立测试 RMSE={metrics.rmse:.4f}m R2={metrics.r2:.4f} "
                      f"MAE={metrics.mae:.4f}m")
        else:
            test_preds = np.array([], dtype=np.float32)
            test_y = np.array([], dtype=np.float32)
            vprint(f"  {area_label}: 无独立测试指标; validation仅用于模型选择/诊断")

        # ── 矿产前景图 (仅计算网格预测, 不绘图) ──
        grid_x, grid_y = sp['grid_x'], sp['grid_y']
        grid_nx, grid_ny = sp['grid_nx'], sp['grid_ny']
        grid_coords = {
            'x': sp['grid_xx'].flatten(),
            'y': sp['grid_yy'].flatten(),
            spatial_columns[2]: sp['grid_z_flat'],
        }
        pred_grid_df = pd.DataFrame(grid_coords)
        for sc in spatial_columns:
            if sc not in pred_grid_df.columns and sc in area_df_clean.columns:
                pred_grid_df[sc] = area_df_clean[sc].median()
        for col in original_cols:
            if col not in area_df_clean.columns:
                pred_grid_df[col] = 0.0
                continue
            # v0.9.2 D6: one-hot/离散列用众数 (均值会产生物理上无意义的小数, 如 0.05 颜色),
            # 连续列用均值。CATEGORICAL_PREFIXES 与 datasets.py 保持一致。
            if any(col == p or col.startswith(p)
                   for p in ('lith_color_', 'lith_group_', 'lith_grain_',
                             'lith_carbonaceous', 'rock_', 'redox_')):
                _mode_vals = area_df_clean[col].mode(dropna=True)
                pred_grid_df[col] = _mode_vals.iloc[0] if len(_mode_vals) else 0.0
            else:
                pred_grid_df[col] = area_df_clean[col].mean()
        # v0.9.3: 为网格预测采样 ASPNN 特征 (替代填零)
        # 使用 bridge 在网格点位置采样 ASPNN 各向异性场,
        # 确保预测时的特征分布与训练时一致
        if use_geo and 'aspnn_sheet7_prior' in aspnn_cols:
            pred_grid_df['mining_area'] = area_name
            pred_grid_df['hole_id'] = '__plane_grid__'
            pred_grid_df = _predict_deployment_prior(
                train_df, pred_grid_df, spatial_columns, split_info, area_name)
        elif use_geo and bridge is not None:
            try:
                grid_pts = pred_grid_df[list(spatial_columns)].values.astype(np.float64)
                # Do not alias voxel ASPNN anisotropy channels as WPCA.  The
                # tabular model was trained on ExtendedWPCAASPNN3D encodings.
                grid_wpca = _build_full_train_wpca_grid_encoding(
                    train_df, grid_pts, spatial_columns)
                for axis in range(grid_wpca.values.shape[1]):
                    pred_grid_df[f'aspnn_wpca_{axis}'] = \
                        grid_wpca.values[:, axis].astype(np.float32)
                pred_grid_df['aspnn_nearest_distance'] = \
                    grid_wpca.nearest_distance.astype(np.float32)
                pred_grid_df['aspnn_support_count'] = \
                    grid_wpca.support_count.astype(np.float32)
                grid_prosp = bridge.sample_prospect_at_points(grid_pts, area_name)
                pred_grid_df['aspnn_prospect'] = grid_prosp.astype(np.float32)
                pred_grid_df['aspnn_prior_available'] = (
                    np.isfinite(grid_prosp) & grid_wpca.available)
                pred_grid_df['aspnn_prior_fallback_reason'] = ''
            except Exception as exc:
                # 显式中性先验；不能把采样失败静默解释为 P=0。
                for ac in (area_aug_config.get('aspnn_cols') or []):
                    pred_grid_df[ac] = (0.5 if ac == 'aspnn_prospect' else 0.0)
                pred_grid_df['aspnn_prior_available'] = False
                pred_grid_df['aspnn_prior_fallback_reason'] = str(exc)
                print(f"  [WARN] [Grid prior] 矿区{area_name} bridge采样失败，使用中性先验: {exc}")
        pred_grid_df[target_column] = 0.0
        if use_geo:
            pred_ds = AugmentedTabularDataset(
                pred_grid_df, original_cols, area_aug_config.get('aspnn_cols') or [],
                target_column, spatial_columns, scale_fn=None)
            if train_ds.x_scale_info:
                pX, pS, pA = train_ds.apply_scale_to_new(pred_grid_df)
                pred_ds.X, pred_ds.spatial, pred_ds.aniso_features = pX, pS, pA
        else:
            pred_ds = TabularProspectDataset(pred_grid_df, area_feature_columns, target_column,
                                              spatial_columns, scale_fn=None)
            if train_ds.x_scale_info:
                pred_ds.X, pred_ds.spatial = train_ds.apply_scale_to_new(pred_grid_df)
        grid_preds = trainer.predict(DataLoader(pred_ds, batch_size=64))
        if mode == 'regression':
            grid_preds = np.expm1(grid_preds)
        prospect_map = grid_preds.reshape(grid_ny, grid_nx)

        # ── 全量段级预测 + 已知含矿孔覆盖统计 (不参与测试指标) ──
        # test_df_viz 只包含真实独立测试集；无 test 时保持为空。
        if test_available:
            test_df_viz['prediction'] = (
                test_preds_eval if mode == 'regression'
                else test_preds.flatten())
        all_df_viz = area_df_clean.copy()
        if use_geo:
            all_ds = AugmentedTabularDataset(
                all_df_viz, original_cols, area_aug_config.get('aspnn_cols') or [],
                target_column, spatial_columns, scale_fn=None)
            if train_ds.x_scale_info:
                aX, aS, aA = train_ds.apply_scale_to_new(all_df_viz)
                all_ds.X, all_ds.spatial, all_ds.aniso_features = aX, aS, aA
        else:
            all_ds = TabularProspectDataset(all_df_viz, area_feature_columns, target_column,
                                            spatial_columns, scale_fn=None)
            if train_ds.x_scale_info:
                all_ds.X, all_ds.spatial = train_ds.apply_scale_to_new(all_df_viz)
        all_preds = trainer.predict(DataLoader(all_ds, batch_size=64))
        all_pred_vals = np.expm1(all_preds.flatten()) if mode == 'regression' else all_preds.flatten()
        all_df_viz['prediction'] = all_pred_vals
        all_df_viz['data_split'] = 'unknown'
        if 'hole_id' in all_df_viz.columns:
            all_df_viz.loc[all_df_viz['hole_id'].isin(set(train_df['hole_id'].unique())), 'data_split'] = 'train'
            all_df_viz.loc[all_df_viz['hole_id'].isin(set(val_df['hole_id'].unique())), 'data_split'] = 'val'
            all_df_viz.loc[all_df_viz['hole_id'].isin(set(test_df['hole_id'].unique())), 'data_split'] = 'test'
            known_ore_holes = set(all_df_viz.loc[all_df_viz[target_column] > 0, 'hole_id'].unique())
            all_df_viz['is_known_ore_hole'] = all_df_viz['hole_id'].isin(known_ore_holes)
        else:
            known_ore_holes = set()
            all_df_viz['is_known_ore_hole'] = False
        all_df_viz['is_ore_interval'] = all_df_viz[target_column] > 0
        if mode == 'binary':
            all_df_viz['prediction_binary'] = (all_df_viz['prediction'] >= calib_thresh).astype(int)
        known_ore_df_viz = all_df_viz[all_df_viz['is_known_ore_hole']].copy()
        coverage_summary = pd.DataFrame()
        known_ore_hole_recall = np.nan
        missed_known_ore_holes = []
        if 'hole_id' in all_df_viz.columns:
            agg_spec = {
                'prediction': ['max', 'mean', lambda s: s.quantile(0.95)],
                target_column: ['max', 'sum'],
                'is_known_ore_hole': 'max',
                'data_split': 'first',
            }
            if 'prediction_binary' in all_df_viz.columns:
                agg_spec['prediction_binary'] = 'max'
            coverage_summary = all_df_viz.groupby('hole_id').agg(agg_spec)
            coverage_summary.columns = [
                '_'.join(str(x) for x in c).strip('_') if isinstance(c, tuple) else c
                for c in coverage_summary.columns]
            coverage_summary = coverage_summary.reset_index().rename(columns={
                'prediction_max': 'max_prediction',
                'prediction_mean': 'mean_prediction',
                'prediction_<lambda_0>': 'p95_prediction',
                f'{target_column}_max': 'target_max',
                f'{target_column}_sum': 'known_ore_interval_count',
                'is_known_ore_hole_max': 'is_known_ore_hole',
                'data_split_first': 'data_split',
                'prediction_binary_max': 'max_prediction_binary',
            })
            if 'p95_prediction' not in coverage_summary.columns:
                p95_cols = [c for c in coverage_summary.columns if 'lambda' in str(c)]
                if p95_cols:
                    coverage_summary = coverage_summary.rename(columns={p95_cols[0]: 'p95_prediction'})
            coverage_summary['covered_by_prediction_export'] = True
            if mode == 'binary':
                coverage_summary['hit_at_threshold'] = (
                    coverage_summary['max_prediction'] >= float(calib_thresh))
            else:
                coverage_summary['hit_at_threshold'] = coverage_summary['target_max'] > 0
            known_cov = coverage_summary[coverage_summary['is_known_ore_hole'].astype(bool)].copy()
            if len(known_cov) > 0:
                known_ore_hole_recall = float(known_cov['hit_at_threshold'].mean())
                missed_known_ore_holes = known_cov.loc[
                    ~known_cov['hit_at_threshold'].astype(bool), 'hole_id'].astype(str).tolist()
            coverage_summary['known_ore_hole_count'] = len(known_cov)
            coverage_summary['known_ore_hole_recall'] = known_ore_hole_recall
            coverage_summary['missed_known_ore_holes'] = ','.join(missed_known_ore_holes)
            print(f"  已知含矿孔预测导出覆盖: {len(known_cov)}/{len(known_ore_holes)} 孔; "
                  f"阈值命中={0 if np.isnan(known_ore_hole_recall) else known_ore_hole_recall:.1%}")
            if missed_known_ore_holes:
                print(f"  [WARN] 漏判已知含矿孔: {', '.join(missed_known_ore_holes)}")

        # ── 已知含矿孔位置仅作为成图锚定层, 不参与测试指标 ──
        prospect_map_anchored = prospect_map.copy()
        if mode == 'binary' and len(known_ore_df_viz) > 0:
            anchor_prob = max(float(calib_thresh) + 0.05, 0.85)
            for _, row in known_ore_df_viz.drop_duplicates('hole_id').iterrows():
                ix = int(np.argmin(np.abs(grid_x - float(row['x']))))
                iy = int(np.argmin(np.abs(grid_y - float(row['y']))))
                x0, x1 = max(0, ix - 1), min(prospect_map_anchored.shape[1], ix + 2)
                y0, y1 = max(0, iy - 1), min(prospect_map_anchored.shape[0], iy + 2)
                prospect_map_anchored[y0:y1, x0:x1] = np.maximum(
                    prospect_map_anchored[y0:y1, x0:x1], anchor_prob)

        all_results[area_name] = {
            'prospect_map': prospect_map, 'prospect_map_raw': prospect_map,
            'prospect_map_anchored': prospect_map_anchored,
            'metrics': metrics,
            'evaluation_metrics': metrics,
            'evaluation_split': ('test' if test_available else None),
            'test_available': test_available,
            'validation_metrics': validation_metrics,
            'evaluation_role': input_audit['evaluation_role'],
            'test_metric_role': ('formal' if input_audit['evaluation_role'] == 'independent_test'
                                 else 'diagnostic_sheet7_assisted'),
            'plane_prior_audit': {
                'source': 'full_train_proximity_classifier_and_planar_sheet7',
                'sheet7_available_fraction': float(pred_grid_df.get(
                    'aspnn_sheet7_available', pd.Series(False, index=pred_grid_df.index)).mean()),
                'uses_voxel_probability': False,
            },
            'plane_prediction_df': pred_grid_df.assign(prediction=grid_preds.flatten()),
            'validation_df_viz': validation_df_viz,
            'validation_origin': validation_origin,
            'threshold_selection_split': 'validation',
            'threshold_source': 'validation',
            'calibration_fit_split': 'validation',
            'map_source': 'raw_unanchored',
            'anchor_is_presentation_only': True,
            'test_df_viz': test_df_viz, 'all_df_viz': all_df_viz,
            'known_ore_df_viz': known_ore_df_viz,
            'coverage_summary': coverage_summary,
            'trainer': trainer,
            'train_ds': train_ds,
            'use_geological': use_geo,
            'original_feature_columns': list(original_cols),
            'aspnn_feature_columns': list(area_aug_config.get('aspnn_cols') or []) if use_geo else [],
            'train_df': train_df, 'val_df': val_df, 'test_df': test_df,
            'area_df_clean': area_df_clean, 'sp': sp, 'fig_dir': fig_dir,
            'classified_holes': classified_for_area,
            'area_suffix': area_suffix, 'area_label': area_label,
            'threshold_audit': getattr(trainer, '_threshold_audit', None),
            'preprocessing_audit': input_audit,
            'feature_columns': area_feature_columns, 'spatial_columns': spatial_columns,
            'target_column': target_column, 'mode': mode,
            'optimizer': _opt, 'scheduler': _sch,
            'calibrated_threshold': calib_thresh,
            'area_key': area_name,
        }

        # ── 可视化 (仅当 skip_viz=False 时执行) ──
        if not skip_viz:
            _generate_area_viz(all_results[area_name])

    return all_results


def _path1_scale_key(lithology, oxidation):
    return f'thickness.path1|lithology={lithology}|oxidation={oxidation or "all"}'


def _path1_shared_maxima(frames, specs):
    """Compute observed per-hole maxima before rendering any area map."""
    from ACAWLR.visual.lithology_mapper import (
        classify_grain_size, classify_oxidation, _parse_rock_type)
    maxima = {_path1_scale_key(lith, ox): 0.0 for lith, ox, *_ in specs}
    for frame in frames:
        work = frame.copy()
        if 'color' not in work or 'grain_size' not in work:
            parsed = work['rock_type'].apply(_parse_rock_type)
            work['color'] = parsed.apply(lambda x: x[0])
            work['grain_size'] = parsed.apply(lambda x: x[1] if x[1] else x[0])
        thickness = (work['depth_to'] - work['depth_from']).abs()
        grain = work['grain_size'].apply(classify_grain_size)
        redox = work['color'].apply(classify_oxidation)
        for lith, ox, *_ in specs:
            mask = grain.eq(lith)
            if ox == 'oxidized':
                mask &= redox.eq('oxidized')
            elif ox == 'reduced':
                mask &= redox.isin(['reduced', 'carbon'])
            subset = work.loc[mask].copy()
            if subset.empty:
                continue
            subset['_thickness'] = thickness.loc[mask]
            keys = ['mining_area', 'hole_id'] if 'mining_area' in subset else ['hole_id']
            value = float(subset.groupby(keys)['_thickness'].sum().max())
            key = _path1_scale_key(lith, ox)
            maxima[key] = max(maxima[key], value)
    return maxima


def _render_global_baseline_thickness(df, output_dir='./figure/thickness/global_path1',
                                      shared_vmax=None, classified_holes=None):
    """Render five whole-study measured thickness baseline maps only.

    No all-area model is implied: the current main pipeline skips the all-area
    voxel model, so these maps are strictly data-derived Path 1 products.
    """
    from ACAWLR.visual.lithology_mapper import (
        draw_lithology_thickness_direct, _render_lithology_map)
    os.makedirs(output_dir, exist_ok=True)
    x0, x1 = AREA_PLOT_BOUNDS['__ALL__']['x_range']
    y0, y1 = AREA_PLOT_BOUNDS['__ALL__']['y_range']
    gx = np.linspace(x0, x1, 200)
    gy = np.linspace(y0, y1, 200)
    xx, yy = np.meshgrid(gx, gy)
    sp = {'grid_x': gx, 'grid_y': gy, 'grid_xx': xx, 'grid_yy': yy,
          'x_min': x0, 'x_max': x1, 'y_min': y0, 'y_max': y1,
          'x_span': x1 - x0, 'y_span': y1 - y0,
          'fig_width': 14, 'fig_height': 10, 'marker_size': 20}
    sp['classified_holes'] = classified_holes
    specs = [
        ('sandstone', None, '全区砂岩厚度'),
        ('sandstone', 'oxidized', '全区氧化砂岩厚度'),
        ('sandstone', 'reduced', '全区还原砂岩厚度'),
        ('mudstone', None, '全区泥岩厚度'),
        ('siltstone', None, '全区粉砂岩厚度'),
    ]
    paths = []
    for lith, oxidation, label in specs:
        path = os.path.join(output_dir, f'global_path1_{lith}_{oxidation or "all"}_measured.png')
        fixed_vmax = (shared_vmax or {}).get(_path1_scale_key(lith, oxidation))
        if lith == 'sandstone' and 'mining_area' in df.columns:
            components = []
            component_frames = []
            for area_key, area_df in df.groupby('mining_area', sort=True):
                normalized = int(area_key) if str(area_key).strip().isdigit() else area_key
                bounds = AREA_PLOT_BOUNDS.get(normalized)
                legacy_radius = ((bounds['x_range'][1] - bounds['x_range'][0]) / 4
                                 if bounds is not None and normalized != 2 else None)
                component = draw_lithology_thickness_direct(
                    area_df, sp, lithology_type=lith, oxidation=oxidation,
                    interp_method='idw', closed_contour=False,
                    area_key=normalized, influence_radius_m=legacy_radius,
                    fixed_vmax=fixed_vmax, render=False)
                if component is not None:
                    components.append(np.nan_to_num(component, nan=0.0))
                    component_frames.append(area_df)
            grid = (np.maximum.reduce(components) if components
                    else np.zeros((len(gy), len(gx)), dtype=float))
            marker_df = (pd.concat(component_frames, ignore_index=True)
                         if component_frames else df.iloc[0:0])
            tkind = ('measured_oxidized' if oxidation == 'oxidized' else
                     'measured_reduced' if oxidation == 'reduced' else 'measured')
            _render_lithology_map(
                grid, sp, marker_df, lith, oxidation, path,
                f'{label} [数据基底｜钻孔实测段厚度，单位：m]',
                0, float(fixed_vmax or 5), thickness_kind=tkind,
                support_mask=(grid > 0))
        else:
            grid = draw_lithology_thickness_direct(
                df, sp, lithology_type=lith, oxidation=oxidation, save_path=path,
                title=f'{label} [数据基底｜钻孔实测段厚度，单位：m]',
                interp_method='idw', closed_contour=(lith in ('mudstone', 'siltstone')),
                fixed_vmax=fixed_vmax)
        if grid is not None and np.asarray(grid).max() > 0:
            paths.append(path)
    return paths


def _generate_area_viz(r):
    """为单个区域生成所有可视化 (Shapley/3D/前景/岩性面板)."""
    area_label = r['area_label']
    fig_dir = r['fig_dir']
    area_suffix = r['area_suffix']
    sp = r['sp']
    area_df_clean = r['area_df_clean']
    trainer = r['trainer']
    model = trainer.model
    area_key = r.get('area_key', area_label)
    train_ds_viz = TabularProspectDataset(r['train_df'], r['feature_columns'],
                                           r['target_column'], r['spatial_columns'],
                                           scale_fn=None)
    explain_df = r['test_df'] if r.get('test_available') and len(r.get('test_df', [])) else r.get('val_df')
    explain_split = 'test' if r.get('test_available') and len(r.get('test_df', [])) else 'validation'
    explain_role = ('formal_test' if explain_split == 'test' and
                    r.get('test_metric_role', 'formal') == 'formal' else
                    'test_sheet7_assisted_diagnostic' if explain_split == 'test' else
                    'validation_diagnostic')
    if explain_df is None or len(explain_df) == 0:
        print(f"  {area_label}: 无test/validation解释样本，跳过Shapley")
        return
    explain_ds = (AugmentedTabularDataset(
        explain_df, r.get('original_feature_columns', r['feature_columns']),
        r.get('aspnn_feature_columns', []), r['target_column'], r['spatial_columns'],
        scale_fn=None)
        if r.get('use_geological') else TabularProspectDataset(
            explain_df, r['feature_columns'], r['target_column'],
            r['spatial_columns'], scale_fn=None))
    if r.get('train_ds') is not None and getattr(r['train_ds'], 'x_scale_info', None):
        if r.get('use_geological'):
            x_model, s_model, a_model = r['train_ds'].apply_scale_to_new(explain_df)
        else:
            x_model, s_model = r['train_ds'].apply_scale_to_new(explain_df)
            a_model = None
        explain_ds.X, explain_ds.spatial = x_model, s_model
        if a_model is not None:
            explain_ds.aniso_features = a_model
    print(f"  {area_label}: Shapley解释 split={explain_split} role={explain_role}")
    train_ds_viz = explain_ds
    test_df = r['test_df_viz']
    prospect_map = r['prospect_map']
    mode = r['mode']
    feature_columns = r['feature_columns']

    # 岩性面板
    vprint(f"\n[{area_label} 岩性面板]")
    try:
        draw_lithology_dashboard(area_df_clean, sp, save_dir=fig_dir,
                                  include_measured=False, area_key=area_key)
    except Exception as e:
        print(f"  岩性面板失败 (可忽略): {e}")

    # 前景图
    grid_x, grid_y = sp['grid_x'], sp['grid_y']
    hole_pts = sp['hole_positions']
    train_pts_viz = hole_pts[['hole_id', 'x', 'y', 'target_max']].rename(
        columns={'target_max': 'target'})
    test_df_viz = r['test_df_viz']
    if r.get('test_available') and len(test_df_viz) > 0:
        try:
            area_labels_sp = (test_df_viz['mining_area'].values
                              if 'mining_area' in test_df_viz.columns else None)
            test_preds_viz = test_df_viz['prediction'].values
            test_y_viz = (test_df_viz[r['target_column']].values
                          if r['target_column'] in test_df_viz.columns
                          else test_df_viz['prediction'].values * 0)
            plot_all_quantitative(
                test_y_viz, test_preds_viz, save_dir=fig_dir,
                prefix=f'tabular{area_suffix}_', area_labels=area_labels_sp,
                sample_coords=test_df_viz[['x', 'y']].values,
                threshold=r['calibrated_threshold'],
                threshold_source=r['threshold_source'],
                calibration_fit_split=r['calibration_fit_split'])
            from ACAWLR.visual.lithology_mapper import draw_constant_thickness_map
            _dc = 'depth_to' if 'depth_to' in area_df_clean.columns else 'seg_to'
            _df = 'depth_from' if 'depth_from' in area_df_clean.columns else 'seg_from'
            _ref_thick = float(area_df_clean[area_df_clean['target']==1][_dc].subtract(
                area_df_clean[area_df_clean['target']==1][_df]).abs().median()) if (
                area_df_clean['target'].sum() > 0 and _dc in area_df_clean.columns) else 10.0
            draw_constant_thickness_map(
                prospect_map, grid_x, grid_y, _ref_thick, sp,
                lithology_type='ore',
                save_path=f'{fig_dir}/prospect_map_2d{area_suffix}.png',
                title=f'{area_label} D. 模型潜势厚度 [恒定参考={_ref_thick:.0f}m]\n[ACAWLR: 概率 × 中位矿化厚度]')
            plot_spatial_comparison(test_df_viz, save_dir=fig_dir)
            if 'hole_id' in test_df_viz.columns:
                plot_3d_drillhole_comparison(
                    test_df_viz,
                    save_path=f'{fig_dir}/3d_drillhole{area_suffix}.png')
        except Exception as e:
            print(f"  可视化失败 (可忽略): {e}")
            import traceback; traceback.print_exc()
    else:
        print(f"  {area_label}: 无独立测试集，跳过正式定量测试图")

    # Shapley: use the explanation split's authoritative, preprocessed dataset.
    try:
        feature_columns = list(explain_ds.feature_columns)
        X_explain = np.asarray(explain_ds.X, dtype=np.float32)
        if (X_explain.ndim != 2 or X_explain.shape[0] != len(explain_df)
                or X_explain.shape[1] != len(feature_columns)
                or not np.isfinite(X_explain).all()):
            raise ValueError(
                f'Shapley解释模型输入无效: X={X_explain.shape}, '
                f'features={len(feature_columns)}, rows={len(explain_df)}')
        if hasattr(model, 'n_features') and X_explain.shape[1] != model.n_features:
            raise ValueError('Shapley解释特征列数与模型 n_features 不一致')

        explainer = ShapleyExplainer(model_type='acawlr_fast')
        aniso_explain = None
        prior_explain = None
        available_explain = None
        if r.get('use_geological'):
            aniso_cols = list(r.get('aspnn_feature_columns', []))
            if explain_ds.dual_prior:
                aniso_values = np.asarray(explain_ds.aniso_features, dtype=np.float32)
                prior_explain = aniso_values[:, explain_ds.prior_indices]
                available_explain = aniso_values[:, explain_ds.mask_indices].astype(bool)
                aniso_explain = aniso_values[:, explain_ds.encoding_indices]
            prior_idx = (aniso_cols.index('aspnn_prospect')
                         if 'aspnn_prospect' in aniso_cols else None)
            if prior_idx is not None and not explain_ds.dual_prior:
                aniso_values = np.asarray(explain_ds.aniso_features, dtype=np.float32)
                prior_explain = aniso_values[:, prior_idx:prior_idx + 1]
                available_col = 'aspnn_prior_available'
                available_explain = (explain_df[available_col].to_numpy()[:, None].astype(bool)
                                     if available_col in explain_df.columns
                                     else np.isfinite(prior_explain))
                aniso_idx = [i for i in range(len(aniso_cols)) if i != prior_idx]
                aniso_explain = aniso_values[:, aniso_idx]

        explain_spatial_model = np.asarray(explain_ds.spatial, dtype=np.float32)
        if explain_spatial_model.ndim != 2 or explain_spatial_model.shape[0] != len(explain_df):
            raise ValueError('Shapley解释空间条件与 explain_df 行数不一致')
        display_frame = explain_df.reindex(columns=feature_columns)
        explainer.fit(model, X_explain, explain_spatial_model,
                       feature_names=feature_columns,
                       aniso_encoding=aniso_explain,
                       prior_probability=prior_explain,
                       prior_available=available_explain,
                       seed=42)
        explain_spatial_real = explain_df[['x', 'y']].to_numpy()
        explain_target = explain_df[r['target_column']].to_numpy()
        plot_all_shapley(explainer, spatial_coords=explain_spatial_real,
                         save_dir=fig_dir, prefix=f'tabular{area_suffix}_{explain_split}_',
                         y_true=explain_target,
                         split_name=explain_split,
                         split_role=explain_role,
                         display_values=display_frame,
                         feature_units=None,
                         spatial_data=explain_df)
    except Exception as e:
        print(f"  Shapley失败 (可忽略): {e}")

    # P-V 曲线 (v0.6.2)
    # 仅独立测试集可进入正式 P-V 评价；无 prediction 列时正常跳过。
    test_y = (test_df_viz[r['target_column']].to_numpy()
              if r['target_column'] in test_df_viz.columns else None)
    test_preds = (test_df_viz['prediction'].to_numpy()
                  if 'prediction' in test_df_viz.columns else None)
    if (r.get('test_available') and test_y is not None and
            test_preds is not None and len(test_y) > 10):
        try:
            pv_data = compute_pv_curve(test_y, test_preds)
            plot_pv_curve(
                pv_data, title=f'{area_label} P-V 曲线 (Tabular模式)',
                save_path=os.path.join(fig_dir, f'pv_curve_tabular{area_suffix}.png'))
            print(f"  [{area_label}] P-V曲线: AUC_PV={pv_data['auc_pv']:.4f} "
                  f"10%捕获={pv_data['capture_at_10pct']*100:.1f}%")
        except (ValueError, FloatingPointError) as e:
            print(f"  [{area_label}] P-V曲线无可评估数据, 跳过: {e}")


def _area3_complement_products(df, all_results, voxel_pipeline=None,
                               output_dir='./figure/thickness/area3_complement',
                               classified_holes=None):
    """Render Area3 as the buffered complement of Area1 and Area2.

    The complement mask only defines the deployment domain.  Area3 observed
    intervals remain the sole source for formal Area3 validation metrics.
    """
    import csv
    from scipy.interpolate import RegularGridInterpolator
    from scipy.spatial import cKDTree
    from ACAWLR.visual.lithology_mapper import (
        _render_lithology_map, draw_lithology_thickness_direct)
    from ACAWLR.voxel_prediction_config import AREA_VOXEL_CONFIG

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    bounds_all = AREA_PLOT_BOUNDS['__ALL__']
    x0, x1 = bounds_all['x_range']
    y0, y1 = bounds_all['y_range']
    gx = np.linspace(x0, x1, 200)
    gy = np.linspace(y0, y1, 200)
    xx, yy = np.meshgrid(gx, gy)
    sp = {'grid_x': gx, 'grid_y': gy, 'grid_xx': xx, 'grid_yy': yy,
          'x_min': x0, 'x_max': x1, 'y_min': y0, 'y_max': y1,
          'x_span': x1 - x0, 'y_span': y1 - y0,
          'fig_width': 14, 'fig_height': 10, 'marker_size': 20}

    sp['classified_holes'] = classified_holes
    exclusions = []
    for area_key in (1, 2):
        area_bounds = AREA_PLOT_BOUNDS.get(area_key)
        if not area_bounds:
            continue
        area_df = df[df['mining_area'].astype(str) == str(area_key)].copy()
        points = area_df[['x', 'y']].to_numpy(float) if len(area_df) else np.empty((0, 2))
        nearest = np.nan
        if len(points) >= 2:
            distances = cKDTree(points).query(points, k=2)[0][:, 1]
            nearest = float(np.nanmedian(distances))
        config = _get_area_entry(AREA_VOXEL_CONFIG, area_key, {})
        bandwidth_xy = float((config.get('bandwidth_m') or (0.0,))[0])
        buffer_m = max(0.5 * bandwidth_xy, nearest if np.isfinite(nearest) else 0.0)
        buffer_m = min(buffer_m, 0.25 * min(x1 - x0, y1 - y0))
        bx0, bx1 = area_bounds['x_range']
        by0, by1 = area_bounds['y_range']
        exclusions.append({
            'area': area_key,
            'base_x_range': list(area_bounds['x_range']),
            'base_y_range': list(area_bounds['y_range']),
            'buffer_m': float(buffer_m),
            'buffer_source': 'max(0.5*configured_xy_bandwidth, hole_nn_median)',
            'hole_count': int(len(points)),
            'hole_nn_median_m': nearest,
            'bandwidth_xy_m': bandwidth_xy,
            'buffered_x_range': [max(x0, bx0 - buffer_m), min(x1, bx1 + buffer_m)],
            'buffered_y_range': [max(y0, by0 - buffer_m), min(y1, by1 + buffer_m)],
        })

    complement_mask = np.ones((len(gy), len(gx)), dtype=bool)
    for exclusion in exclusions:
        ex, ey = exclusion['buffered_x_range'], exclusion['buffered_y_range']
        complement_mask &= ~((xx >= ex[0]) & (xx <= ex[1]) &
                             (yy >= ey[0]) & (yy <= ey[1]))

    area3_result = _get_area_entry(all_results, 3, {}) or {}
    area3_df = area3_result.get('area_df_clean')
    if area3_df is None or len(area3_df) == 0:
        if 'mining_area' in df.columns:
            area3_df = df[df['mining_area'].astype(str) == '3'].copy()
        else:
            area3_df = df.copy()
    if area3_df is None or len(area3_df) < 3:
        return {'status': 'skipped', 'reason': 'insufficient_area3_intervals',
                'output_dir': output_dir}

    def _nn_bandwidth_ratio(frame):
        points = frame[['x', 'y']].dropna().to_numpy(float)
        if len(points) < 3:
            return 30.0, np.nan
        dist = cKDTree(points).query(points, k=min(5, len(points)))[0][:, -1]
        nn5 = float(np.nanmedian(dist))
        data_span = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), 1.0)
        ratio = data_span / max(2.0 * nn5, 1.0)
        return float(np.clip(ratio, 20.0, 200.0)), nn5

    bandwidth_ratio, area3_nn5 = _nn_bandwidth_ratio(area3_df)
    open_radius = max(2.0 * area3_nn5 if np.isfinite(area3_nn5) else 0.0,
                       0.15 * min(sp['x_span'], sp['y_span']))
    open_radius = min(open_radius, 0.5 * max(sp['x_span'], sp['y_span']))
    bandwidth_payload = {
        'method': 'data_adaptive_knn_initializer',
        'area3_nn5_median_m': area3_nn5,
        'closed_kernel_bandwidth_floor_ratio': bandwidth_ratio,
        'open_idw_radius_m': float(open_radius),
        'configured_area3_bandwidth_m': _get_area_entry(
            AREA_VOXEL_CONFIG, 3, {}).get('bandwidth_m'),
        'selection_status': 'data_adaptive_initializer_only',
        'formal_validation_selection': 'not_used_for_formal_metrics',
    }

    grids = {}
    figure_paths = []
    specs = [
        ('mudstone', '泥岩', True),
        ('siltstone', '粉砂岩', True),
        ('sandstone', '砂岩', False),
        ('ore', '矿化属性厚度', False),
    ]
    for lithology, label, closed in specs:
        grid = draw_lithology_thickness_direct(
            area3_df, sp, lithology_type=lithology, area_key=3,
            interp_method='idw', closed_contour=closed, render=False,
            influence_radius_m=(open_radius if lithology == 'sandstone' else None),
            bandwidth_floor_ratio=(bandwidth_ratio if closed else None))
        grid = np.nan_to_num(np.asarray(grid, dtype=float), nan=0.0)
        grid[~complement_mask] = 0.0
        grids[lithology] = grid
        vmax = max(float(np.nanmax(grid)) if grid.size else 0.0, 1.0)
        _render_lithology_map(
            grid, sp, area3_df, lithology, None,
            os.path.join(
                output_dir,
                'area3_mineralized_thickness.png' if lithology == 'ore'
                else f'area3_{lithology}_thickness.png'),
            f'Area3空间补集 {label}厚度 [m]\n'
            f'[数据段直接插值；Area1/2缓冲区外排除；带宽自适应]',
            0, vmax, thickness_kind='model_potential' if lithology == 'ore' else 'measured',
            support_mask=complement_mask)
        figure_paths.append(os.path.join(
                output_dir,
                'area3_mineralized_thickness.png' if lithology == 'ore'
                else f'area3_{lithology}_thickness.png'))

    total_grid = grids['mudstone'] + grids['siltstone'] + grids['sandstone']
    _render_lithology_map(
        total_grid, sp, area3_df, 'total', None,
        os.path.join(output_dir, 'area3_total_thickness.png'),
        'Area3空间补集 总岩性厚度 [m]\n[泥岩+粉砂岩+砂岩；矿化属性不重复相加]',
        0, max(float(np.nanmax(total_grid)), 1.0),
        thickness_kind='conserved_total', support_mask=complement_mask)
    figure_paths.append(os.path.join(output_dir, 'area3_total_thickness.png'))

    query = np.column_stack((yy.ravel(), xx.ravel()))
    prediction_grid = None
    predicted_thickness_grid = None
    voxel_area_results = getattr(voxel_pipeline, 'area_results', {}) if voxel_pipeline is not None else {}
    voxel_result = _get_area_entry(voxel_area_results, 3)
    if voxel_result is not None and not voxel_result.get('skipped'):
        meta = voxel_result.get('voxel_meta') or {}
        src_x = np.asarray(meta.get('x_coords', []), dtype=float)
        src_y = np.asarray(meta.get('y_coords', []), dtype=float)
        raw = voxel_result.get('probability_inference_raw')
        if raw is None:
            raw = voxel_result.get('prospect_volume_raw')
        if raw is not None and len(src_x) >= 2 and len(src_y) >= 2:
            raw = np.asarray(raw, dtype=float)
            if raw.ndim == 3:
                projection = voxel_pipeline.project_to_2d(
                    raw, method='connected_area_weighted', voxel_meta=meta)
            else:
                projection = raw
            projection = np.asarray(projection, dtype=float)
            if projection.shape == (len(src_y), len(src_x)):
                query = np.column_stack((yy.ravel(), xx.ravel()))
                interp = RegularGridInterpolator((src_y, src_x), projection,
                                                  bounds_error=False, fill_value=np.nan)
                prediction_grid = interp(query).reshape(len(gy), len(gx))
                prediction_grid = np.nan_to_num(prediction_grid, nan=0.0)
                prediction_grid[~complement_mask] = 0.0
                _render_lithology_map(
                    prediction_grid, sp, area3_df, 'ore', None,
                    os.path.join(output_dir, 'area3_probability_projection.png'),
                    'Area3空间补集 ASPNN矿化概率投影\n'
                    '[probability_inference_raw → connected_area_weighted]',
                    0, max(float(np.nanmax(prediction_grid)), 1.0),
                    thickness_kind='proportion', support_mask=complement_mask)
                figure_paths.append(os.path.join(output_dir, 'area3_probability_projection.png'))

        details = voxel_result.get('thickness_predictions_by_split') or {}
        split_name = next((name for name in ('test', 'validation', 'train')
                           if details.get(name) is not None), None)
        prediction = details.get(split_name) if split_name else None
        if prediction is not None and len(src_x) >= 2 and len(src_y) >= 2:
            if isinstance(prediction, dict):
                values = prediction.get('predicted_mineralized_thickness_m')
                if values is None and prediction.get('predicted_mineralized_occupancy_fraction') is not None:
                    values = (np.asarray(prediction['predicted_mineralized_occupancy_fraction']) *
                              float((meta.get('spacing') or (1.0, 1.0, 1.0))[2]))
            else:
                values = prediction
            if values is not None:
                values = np.asarray(values, dtype=float)
                while values.ndim > 3 and values.shape[0] == 1:
                    values = values[0]
                if values.ndim == 3 and values.shape[1:] == (len(src_y), len(src_x)):
                    valid = np.asarray(meta.get('valid_mask', np.ones_like(values)), dtype=bool)
                    predicted_2d = np.where(valid, np.maximum(values, 0.0), 0.0).sum(axis=0)
                    interp = RegularGridInterpolator((src_y, src_x), predicted_2d,
                                                      bounds_error=False, fill_value=np.nan)
                    predicted_thickness_grid = np.nan_to_num(
                        interp(query).reshape(len(gy), len(gx)), nan=0.0)
                    predicted_thickness_grid[~complement_mask] = 0.0
                    _render_lithology_map(
                        predicted_thickness_grid, sp, area3_df, 'ore', None,
                        os.path.join(output_dir, 'area3_mineralized_thickness.png'),
                        f'Area3空间补集 预测矿化厚度 [m]\n'
                        f'[ASPNN thickness head；评价split={split_name}]',
                        0, max(float(np.nanmax(predicted_thickness_grid)), 1.0),
                        thickness_kind='model_potential', support_mask=complement_mask)
                    figure_paths.append(os.path.join(output_dir, 'area3_mineralized_thickness.png'))

    if prediction_grid is None:
        prediction_grid = np.zeros_like(complement_mask, dtype=float)
    if predicted_thickness_grid is None:
        predicted_thickness_grid = grids['ore'].copy()

    definition = {
        'status': 'generated',
        'area3_definition': 'global_complement_minus_area1_area2_with_adaptive_buffer',
        'global_bounds': bounds_all,
        'excluded_areas': exclusions,
        'grid_shape_yx': [len(gy), len(gx)],
        'complement_cells': int(complement_mask.sum()),
        'complement_fraction': float(complement_mask.mean()),
        'formal_metrics_source': 'real_area3_intervals_and_area3_holdout_splits',
        'edge_prior_role': 'optional_low_weight_prior_or_separate_consistency_only',
    }
    with open(os.path.join(output_dir, 'area3_definition.json'), 'w', encoding='utf-8') as handle:
        json.dump(_json_safe(definition), handle, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, 'area3_bandwidth_selection.json'), 'w', encoding='utf-8') as handle:
        json.dump(_json_safe(bandwidth_payload), handle, ensure_ascii=False, indent=2)

    metrics_payload = {
        'area3_definition': definition,
        'bandwidth_selection': bandwidth_payload,
        'classification_by_split': {},
        'thickness_by_split': {},
        'map_statistics': {},
    }
    if voxel_result is not None:
        for split_name, metric in (voxel_result.get('metrics_by_split') or {}).items():
            if metric is None:
                continue
            metrics_payload['classification_by_split'][split_name] = {
                name: _json_safe(getattr(metric, name, None))
                for name in ('auc', 'average_precision', 'f1', 'precision',
                             'recall', 'accuracy', 'mcc', 'brier', 'ece', 'mce', 'threshold')}
        for split_name, evaluation in (voxel_result.get('thickness_hole_evaluation') or {}).items():
            if isinstance(evaluation, dict):
                metrics_payload['thickness_by_split'][split_name] = _json_safe(
                    evaluation.get('metrics', evaluation))
    for lithology, grid in grids.items():
        metrics_payload['map_statistics'][lithology] = {
            'sum_m2_m': float(np.sum(grid)),
            'mean_m': float(np.mean(grid[complement_mask])) if complement_mask.any() else 0.0,
            'max_m': float(np.max(grid)) if grid.size else 0.0,
            'nonzero_fraction': float(np.mean(grid[complement_mask] > 0)) if complement_mask.any() else 0.0,
        }
    with open(os.path.join(output_dir, 'area3_metrics.json'), 'w', encoding='utf-8') as handle:
        json.dump(_json_safe(metrics_payload), handle, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, 'area3_metrics.csv'), 'w', encoding='utf-8-sig', newline='') as handle:
        rows = []
        for split_name, values in metrics_payload['classification_by_split'].items():
            rows.extend({'group': 'classification', 'split': split_name, 'metric': key,
                         'value': value} for key, value in values.items())
        for split_name, values in metrics_payload['thickness_by_split'].items():
            rows.extend({'group': 'thickness', 'split': split_name, 'metric': key,
                         'value': value} for key, value in values.items())
        for lithology, values in metrics_payload['map_statistics'].items():
            rows.extend({'group': 'map', 'split': 'area3_complement', 'metric': f'{lithology}.{key}',
                         'value': value} for key, value in values.items())
        writer = csv.DictWriter(handle, fieldnames=['group', 'split', 'metric', 'value'])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        os.path.join(output_dir, 'area3_thickness_data.npz'),
        grid_x=gx, grid_y=gy, complement_mask=complement_mask,
        mudstone_thickness=grids['mudstone'], siltstone_thickness=grids['siltstone'],
        sandstone_thickness=grids['sandstone'], mineralized_thickness=grids['ore'],
        total_thickness=total_grid, probability_projection=prediction_grid,
        predicted_mineralized_thickness=predicted_thickness_grid)
    print(f'  Area3补集厚度图 {len(figure_paths)} 张 → {output_dir}')
    return {'status': 'generated', 'output_dir': output_dir, 'figure_paths': figure_paths,
            'definition': definition, 'metrics': metrics_payload}


def generate_deferred_viz(all_results, df, spatial_columns, target_column, area_list,
                         voxel_pipeline=None, figure_registry=None,
                         scale_cache=None, render_area_viz=True,
                         render_path1=True):
    """训练完成后生成: 厚度图(实测IDW/守恒) + 矿体GNNWR精化分析."""
    classified_holes = getattr(voxel_pipeline, 'classified_holes', None)
    if classified_holes is None:
        class_tables = [result['classified_holes'] for result in all_results.values()
                        if result.get('classified_holes') is not None]
        if class_tables:
            classified_holes = pd.concat(class_tables, ignore_index=True).drop_duplicates()
    try:
        area3_complement_result = _area3_complement_products(
            df, all_results, voxel_pipeline=voxel_pipeline, classified_holes=classified_holes)
        if (figure_registry is not None and
                area3_complement_result.get('status') == 'generated'):
            area3_dir = area3_complement_result['output_dir']
            for path in area3_complement_result.get('figure_paths') or []:
                name = os.path.basename(path)
                if name.lower().endswith('.png'):
                    figure_registry.register_existing(
                        path, f'area3.complement|file={name}',
                        category='area3_complement_thickness',
                        scope='area3_complement',
                        source='existing_lithology_mapper_and_voxel_pipeline')
    except Exception as exc:
        print(f"  Area3空间补集厚度产品失败 (可忽略): {exc}")
    vprint(f"\n  厚度图 (路径1基线 + 路径2/3守恒) + GNNWR精化潜势 (路径4)...")
    if render_area_viz:
        for result in all_results.values():
            if not result.get('skipped'):
                _generate_area_viz(result)
                if figure_registry is not None:
                    fig_dir = result.get('fig_dir')
                    if fig_dir and os.path.isdir(fig_dir):
                        for name in sorted(os.listdir(fig_dir)):
                            if not name.lower().endswith('.png'):
                                continue
                            path = os.path.join(fig_dir, name)
                            scope = f"area:{result.get('area_label', 'unknown')}"
                            key = f"tabular.figure|scope={scope}|file={name}"
                            figure_registry.register_existing(
                                path, key, category='tabular_visualization', scope=scope,
                                source='_generate_area_viz')

    # ── 收集 tabular_models ──
    tabular_models = {}
    for area_key, r in all_results.items():
        if 'trainer' in r and hasattr(r['trainer'], 'model'):
            tabular_models[area_key] = r['trainer'].model

    path1_specs_shared = [
        ('sandstone', None, '砂岩', False),
        ('sandstone', 'oxidized', '氧化砂岩', False),
        ('sandstone', 'reduced', '还原砂岩', False),
        ('mudstone', None, '泥岩', True),
        ('siltstone', None, '粉砂岩', True),
        ('mudstone', 'oxidized', '红色泥岩(泥+粉)', True),
        ('mudstone', 'reduced', '暗色泥岩(泥+粉)', True),
    ]
    area_frames = [r.get('area_df_clean') for r in all_results.values()
                   if r.get('area_df_clean') is not None]
    shared_raw = _path1_shared_maxima(area_frames + [df], path1_specs_shared)
    shared_vmax = {}
    if scale_cache is not None:
        for key, raw_max in shared_raw.items():
            entry = scale_cache.fit_max(
                key, raw_max, kind='measured', unit='m', round_to=5,
                members=list(all_results.keys()) + ['all'], minimum=5)
            shared_vmax[key] = entry['vmax']
    else:
        shared_vmax = {key: max(5.0, float(np.ceil(value / 5.0) * 5.0))
                       for key, value in shared_raw.items()}

    if render_path1:
        try:
            global_paths = _render_global_baseline_thickness(
                df, shared_vmax=shared_vmax, classified_holes=classified_holes)
            print(f"  全区Path1厚度图 {len(global_paths)} 张 → ./figure/thickness/global_path1/")
            if figure_registry is not None:
                for path in global_paths:
                    stem = os.path.basename(path)
                    key = f'lithology.path1.measured|scope=all|file={stem}'
                    figure_registry.register_existing(
                        path, key, category='lithology_thickness', scope='all',
                        source='drillhole_intervals', quantity='measured_thickness', unit='m')
        except Exception as exc:
            print(f"  全区Path1厚度图失败 (可忽略): {exc}")

    # ── 厚度图 — 四条路径完整渲染 ──
    try:
        from ACAWLR.visual.lithology_mapper import (
            render_conserved_thickness_maps, render_ore_from_conservation,
            draw_ore_potential, _render_lithology_map)
        thick_dir = './figure/thickness'
        os.makedirs(thick_dir, exist_ok=True)

        # 预提取守恒输出
        cons_outputs = {}
        if voxel_pipeline is not None:
            for area_key, vr in voxel_pipeline.area_results.items():
                trainer = vr.get('trainer')
                if trainer and hasattr(trainer, '_cons_T_grid') and trainer._cons_T_grid is not None:
                    if figure_registry is not None:
                        for path in vr.get('conservation_figure_paths') or []:
                            name = os.path.basename(path)
                            semantic_key = (f'conservation.total_thickness|scope=area:{area_key}'
                                            if name == 'A_T_total_thickness.png' else
                                            f'conservation.figure|scope=area:{area_key}|file={name}')
                            if figure_registry.claim(semantic_key, path=path):
                                figure_registry.register_existing(
                                    path, semantic_key, category='conservation',
                                    scope=f'area:{area_key}', source='conservation_layer',
                                    unit='m')
                    cons_outputs[area_key] = {
                        'T': trainer._cons_T_grid,
                        't': trainer._cons_t_grids,
                        'p': trainer._cons_p_grids,
                        'gx': trainer.conservation_grid_x,
                        'gy': trainer.conservation_grid_y,
                        'total_path': vr.get('conservation_total_path'),
                    }

        for area_key, r in all_results.items():
            area_sp = r.get('sp')
            area_df = r.get('area_df_clean', df)
            area_label = r.get('area_label', str(area_key))
            if area_sp is None:
                continue
            area_suffix = r.get('area_suffix', f'_{area_key}')
            cons_key = area_key if area_key in cons_outputs else None

            # ── v0.9.3: 预计算各岩性实测厚度最大值 (用于色带统一, 不受插值平滑压低) ──
            from_c = 'depth_from' if 'depth_from' in area_df.columns else 'seg_from'
            to_c = 'depth_to' if 'depth_to' in area_df.columns else 'seg_to'
            grain_col = 'grain_size' if 'grain_size' in area_df.columns else 'rock_type'
            lith_specs = [
                ('mudstone', '泥岩'), ('siltstone', '粉砂岩'), ('sandstone', '砂岩'),
            ]
            lith_max_actual = {}
            for lith, label in lith_specs:
                from ACAWLR.thickness_conservation import classify_lithology_grain
                classified_lith = area_df[grain_col].apply(classify_lithology_grain)
                mask = classified_lith == lith
                subset = area_df[mask]
                if len(subset) > 0:
                    per_hole = subset.groupby('hole_id').apply(
                        lambda g: (g[to_c] - g[from_c]).abs().sum(), include_groups=False)
                    lith_max_actual[lith] = per_hole.max() if len(per_hole) > 0 else 0
                else:
                    lith_max_actual[lith] = 0
            vprint(f"  岩性实测最大厚度: " + ", ".join(
                f"{lk}={lith_max_actual[lk]:.0f}m" for lk in [l for l,_ in lith_specs]))

            # ═══════════════════════════════════════════════════════════
            # 路径1: 数据基底 — 钻孔真实厚度
            #   · 砂岩: IDW 连续场 (开放扩散)
            #   · 泥岩/粉砂岩: 厚度加权椭球核 (封闭曲线, 符合透镜状分布)
            #   · 每种岩性 × 3种氧化还原态 = 9张图
            # ═══════════════════════════════════════════════════════════
            path1_dir = os.path.join(thick_dir, f'path1_data{area_suffix}')
            os.makedirs(path1_dir, exist_ok=True)

            # Path 1 成图清单:
            #   砂岩: 全部/氧化/还原 = 3张 (IDW开放)
            #   泥岩+粉砂岩: 全部 = 2张 (椭球核封闭)
            #   红色泥岩(氧化泥岩+氧化粉砂岩) = 1张
            #   暗色泥岩(还原泥岩+还原粉砂岩) = 1张
            #   矿体 = 1张 → 路径3
            #   共计 7张/矿区
            path1_specs = [
                ('sandstone', None,      '砂岩', '全部', False),
                ('sandstone', 'oxidized', '氧化砂岩', '氧化', False),
                ('sandstone', 'reduced',  '还原砂岩', '还原', False),
                ('mudstone',  None,      '泥岩', '全部', True),
                ('siltstone', None,      '粉砂岩', '全部', True),
                ('mudstone', 'oxidized', '红色泥岩(泥+粉)', '氧化', True),
                ('mudstone', 'reduced',  '暗色泥岩(泥+粉)', '还原', True),
            ]
            path1_count = 0
            for lith, ox, label, ox_label, is_closed in path1_specs:
                ox_suffix = f'_{ox}' if ox else ''
                method_label = '椭球核' if is_closed else 'IDW'
                path1_path = os.path.join(path1_dir, f'path1_{lith}{ox_suffix}.png')
                semantic_key = (f'lithology.path1.measured|scope=area:{area_key}'
                                f'|lithology={lith}|oxidation={ox or "all"}')
                if figure_registry is not None and not figure_registry.claim(
                        semantic_key, path=path1_path):
                    continue
                try:
                    draw_lithology_thickness_direct(
                        area_df, area_sp, lith, ox,
                        save_path=path1_path,
                        title=f'[路径1] {area_label} {label} 实测厚度 [m]\n'
                              f'[{method_label}, 钻孔段统计]',
                        interp_method='idw', closed_contour=is_closed,
                        fixed_vmax=shared_vmax.get(_path1_scale_key(lith, ox)),
                        area_key=area_key)
                    path1_count += 1
                    if figure_registry is not None:
                        figure_registry.register_existing(
                            path1_path, semantic_key, category='lithology_thickness',
                            scope=f'area:{area_key}', source='measured_intervals',
                            quantity='measured_thickness', unit='m')
                except Exception as e:
                    if figure_registry is not None:
                        figure_registry.register_failed(
                            semantic_key, path=path1_path, error=e,
                            category='lithology_thickness', scope=f'area:{area_key}')
                    print(f"    路径1 {lith}/{ox or 'all'} 失败: {e}")
            print(f"  路径1 厚度图 {path1_count} 张 → {path1_dir}")

            # ═══════════════════════════════════════════════════════════
            # 路径2: 模型分配 — ASPNN 守恒厚度 t_l = T × p_l
            # ═══════════════════════════════════════════════════════════
            if cons_key is not None and cons_key in cons_outputs:
                co = cons_outputs[cons_key]
                path2_dir = os.path.join(thick_dir, f'path2_model{area_suffix}')
                os.makedirs(path2_dir, exist_ok=True)

                # 守恒网格用自身坐标 (与 tabular area_sp 分辨率不同)
                cons_gx = co.get('gx', area_sp['grid_x'])
                cons_gy = co.get('gy', area_sp['grid_y'])
                cons_sp = {
                    'classified_holes': r.get('classified_holes'),
                    'grid_x': cons_gx, 'grid_y': cons_gy,
                    'x_min': cons_gx[0], 'x_max': cons_gx[-1],
                    'y_min': cons_gy[0], 'y_max': cons_gy[-1],
                    'fig_width': max(10, min(28, len(cons_gx)/7)),
                    'fig_height': max(8, min(22, len(cons_gy)/7)),
                    'marker_size': max(10, min(100, 8000/max(len(cons_gx),len(cons_gy)))),
                }
                # 总厚度 T(x,y)
                T_arr = np.asarray(co['T']).squeeze()
                total_path = co.get('total_path')
                if not total_path or not os.path.isfile(total_path):
                    total_path = os.path.join(path2_dir, 'path2_T_total.png')
                    _render_lithology_map(T_arr, cons_sp, None, 'total', None,
                        total_path,
                        f'[路径2 模型] {area_label} 总厚度预算 T(x,y) [m]\n'
                        '[Layer1: 钻孔IDW+锚点修正, 数据驱动]',
                        0, int(np.ceil(T_arr.max()/10)*10)+10,
                        thickness_kind='conserved_total')
                if figure_registry is not None:
                    total_key = f'conservation.total_thickness|scope=area:{area_key}'
                    if figure_registry.claim(total_key, path=total_path):
                        figure_registry.register_existing(
                            total_path, total_key, category='conservation',
                            scope=f'area:{area_key}', source='conservation_layer',
                            quantity='total_thickness', unit='m')


                # 路径2: 真值厚度 × ASPNN空间分布
                # t_direct = IDW(实测) → 值正确 (泥/粉=椭球核封闭, 砂=IDW开放)
                # p_aspnn  = ASPNN proportion_head → 空间分布
                # t_hybrid = t_direct × normalize(p_aspnn) → 值=实测量级, 分布=ASPNN
                from scipy.ndimage import zoom
                for lith, label in lith_specs:
                    t_direct = draw_lithology_thickness_direct(
                        area_df, area_sp, lith, None, interp_method='idw',
                        closed_contour=(lith in ('mudstone', 'siltstone')),
                        area_key=area_key, render=False)
                    if t_direct is None or t_direct.max() <= 0:
                        continue
                    if lith in co.get('p', {}):
                        p_aspnn = np.asarray(co['p'][lith]).squeeze()
                        if p_aspnn.shape != t_direct.shape:
                            p_aspnn = zoom(p_aspnn,
                                (t_direct.shape[0]/p_aspnn.shape[0],
                                 t_direct.shape[1]/p_aspnn.shape[1]), order=1)
                        p_aspnn = p_aspnn / max(p_aspnn.mean(), 0.001)
                        t_hybrid = t_direct * p_aspnn
                    else:
                        t_hybrid = t_direct
                    actual_max = lith_max_actual.get(lith, t_hybrid.max())
                    vmax = int(np.ceil(max(t_hybrid.max(), actual_max)/5)*5)+5 if max(t_hybrid.max(), actual_max)>0 else 5
                    _render_lithology_map(t_hybrid, area_sp, None, lith, None,
                        os.path.join(path2_dir, f'path2_t_{lith}.png'),
                        f'[路径2 混合] {area_label} {label} 真值×ASPNN分布 [m]',
                        0, vmax, thickness_kind='conserved_lith')

                # v0.9.2: 诊断 — 模型厚度 vs 统计真值
                _verify_thickness_conservation(co['T'], co['t'], co['p'], area_key)
                _diagnose_thickness_vs_truth(area_df, co['t'], co['T'], area_label)

            # ═══════════════════════════════════════════════════════════
            # 路径3: ASPNN 矿体潜势厚度 = 概率 × 参考厚度
            # ═══════════════════════════════════════════════════════════
            path3_dir = os.path.join(thick_dir, f'path3_ore{area_suffix}')
            os.makedirs(path3_dir, exist_ok=True)
            prosp_2d = r.get('prospect_map')
            if prosp_2d is not None:
                # 参考厚度: 矿化段中位厚度
                _dc = 'depth_to' if 'depth_to' in area_df.columns else 'seg_to'
                _df = 'depth_from' if 'depth_from' in area_df.columns else 'seg_from'
                if area_df['target'].sum() > 0 and _dc in area_df.columns:
                    _ref = float(area_df[area_df['target']==1][_dc].subtract(
                        area_df[area_df['target']==1][_df]).abs().median())
                else:
                    _ref = 10.0

                from ACAWLR.visual.lithology_mapper import draw_constant_thickness_map
                draw_constant_thickness_map(prosp_2d, area_sp['grid_x'], area_sp['grid_y'],
                    _ref, area_sp, lithology_type='ore',
                    save_path=os.path.join(path3_dir, 'path3_ore_potential.png'),
                    title=f'[路径3 矿体] {area_label} 模型潜势厚度\n[ASPNN概率 × 矿化段中位厚度={_ref:.0f}m]')

                # v0.9.3: 矿体实测厚度 — 椭球核封闭 (与泥岩/粉砂岩一致)
                # 远离钻孔处矿体概率衰减 → 默认归为砂岩背景。
                try:
                    ore_idw_radius = {1: 100.0, 2: 50.0}.get(int(area_key))
                    ore_idw_radius_label = (ore_idw_radius if ore_idw_radius is not None
                                            else area_sp['x_span'] / 4)
                    draw_lithology_thickness_direct(
                        area_df, area_sp, 'ore', None,
                        save_path=os.path.join(path3_dir, 'path3_ore_measured.png'),
                        title=f'[路径3 矿体] {area_label} 实测矿体厚度 [m]\n'
                              f'[IDW搜索半径={ore_idw_radius_label:.0f}m]',
                        interp_method='idw', closed_contour=False,
                        idw_radius_m=ore_idw_radius, contour_style='none',
                        area_key=area_key)
                except Exception as _e:
                    print(f"  [路径3 矿体] 实测厚度 IDW 图失败: {_e}")

                # 若守恒可用: t_sandstone × prospectivity
                if cons_key is not None and cons_key in cons_outputs:
                    co = cons_outputs[cons_key]
                    if 'sandstone' in co['t']:
                        from scipy.ndimage import zoom
                        t_shape = co['t']['sandstone'].squeeze().shape
                        p2d = prosp_2d
                        if p2d.shape != t_shape:
                            p2d = zoom(p2d, (t_shape[0]/p2d.shape[0], t_shape[1]/p2d.shape[1]), order=1)
                        render_ore_from_conservation(
                            co['t'], p2d, co['gx'], co['gy'],
                            save_path=os.path.join(path3_dir, 'path3_ore_sand_coupling.png'),
                            title=f'[路径3 矿体] {area_label} 矿体-砂岩耦合潜势\n[t_sand × ASPNN概率]',
                            borehole_table=r.get('classified_holes'))

            # ═══════════════════════════════════════════════════════════
            # 路径4: GNNWR 精化潜势 (高值体素重预测)
            # ═══════════════════════════════════════════════════════════
            # 路径4统一由下方 generate_ore_body_figures() 生成，避免在主流程
            # 重复实现高值筛选、特征对齐、GNNWR推理和二维聚合。

        vprint(f"  厚度图 (四条路径) → {thick_dir}/")
    except Exception as e:
        print(f"  厚度图失败: {e}")
        import traceback; traceback.print_exc()

    # ── v0.5.0: 标高+断层+矿区已移除 (demo_elevation_fault_mining) ──
    # 断层数据改为 Excel 导入, 待数据就绪后重新启用

    # ── 矿体高值体素 GNNWR 精化预测 + Shapley (体素 ASPNN → 高值筛选 → GNNWR) ──
    if (voxel_pipeline is not None and tabular_models and
            os.environ.get('ACAWLR_OPTIONAL_DIAGNOSTICS', '0').strip().lower()
            in {'1', 'true', 'yes'}):
        vprint(f"\n  矿体高值体素 GNNWR + Shapley 分析...")
        path4_base_dir = './figure/thickness'
        os.makedirs(path4_base_dir, exist_ok=True)

        # 对每个体素区域运行矿体分析；每个矿区必须使用本区对应 GNNWR 模型。
        all_voxel_results = {}
        if voxel_pipeline.area_results:
            all_voxel_results.update(voxel_pipeline.area_results)
        if voxel_pipeline.total_result:
            all_voxel_results['all'] = voxel_pipeline.total_result

        # 获取特征列名
        feat_cols = (voxel_pipeline.feature_columns if hasattr(voxel_pipeline, 'feature_columns')
                    else list(tabular_models.values())[0].n_features
                    if tabular_models else None)
        if feat_cols and isinstance(feat_cols, int):
            feat_cols = [f'x{i}' for i in range(feat_cols)]

        for label, voxel_r in all_voxel_results.items():
            if voxel_r.get('failed') or voxel_r.get('skipped'):
                reason = voxel_r.get('error') or voxel_r.get('skip_reason') or 'unknown'
                print(f"  [{label}] 体素训练失败/跳过, 跳过矿体分析 ({reason})")
                continue
            model_key = label
            if isinstance(label, str) and label.startswith('area'):
                try:
                    model_key = int(label.replace('area', '', 1))
                except ValueError:
                    model_key = label.replace('area', '', 1) or label
            tabular_model = tabular_models.get(model_key)
            if tabular_model is None:
                print(f"  [{label}] 无对应矿区 GNNWR 模型, 跳过矿体分析")
                continue
            output_label = (
                f'area{model_key}' if model_key != 'all' else 'all')
            try:
                ore_dir = os.path.join(
                    path4_base_dir, f'path4_gnnwr_{output_label}')
                voxel_pipeline.generate_ore_body_figures(
                    voxel_r, tabular_model, feat_cols,
                    save_dir=ore_dir, high_threshold=0.50,
                    area_key=model_key)
                from ACAWLR.visual.shapley_viz import plot_thickness_contribution
                plot_thickness_contribution(df, save_dir=ore_dir, prefix='ore_')
            except Exception as e:
                print(f"  [{label}] 矿体分析失败: {e}")

    return True


# ==============================================================================
# Phase 3: 体素模式 (v0.5.0: 标高+断层+矿区已移除)
# ==============================================================================

def demo_voxel_mode(df, feature_columns, area_list=None, split_info=None,
                    use_interval_voxel=True):
    """体素模式 — 仅矿区1体素建模 (矿区2/3无验证数据, 跳过).

    v0.9.0: use_interval_voxel=True 直接使用岩性段构建体素, 无需采样.
    """
    if df is None or len(df) < 10:
        print("\n体素模式: 数据不足, 跳过")
        return None

    # 体素建模对钻孔数有硬性下限（train_per_area 需 ≥3）；孔不足的矿区
    # 直接整段跳过，只在入口打印一行，避免进入体素流程后层层输出。
    mining_col = 'mining_area'
    from ACAWLR.voxel_prediction_config import area_uses_loho_diagnostic
    if area_list is None and mining_col in df.columns:
        area_list = sorted(df[mining_col].dropna().unique())
    if area_list:
        retained = []
        for _area in area_list:
            try:
                _area_df = df[df[mining_col] == _area]
                _n_holes = (_area_df['hole_id'].nunique()
                            if 'hole_id' in _area_df.columns else len(_area_df))
            except Exception:
                _n_holes = 0
            if _n_holes >= 3 or area_uses_loho_diagnostic(_area, _n_holes):
                retained.append(_area)
            else:
                print(f"  矿区 {_area}: 钻孔不足 ({_n_holes}<3)，跳过体素建模")
        area_list = retained
        if not area_list:
            print("  体素模式: 无可用矿区（钻孔均不足），跳过")
            return None

    print(f"  体素建模矿区: {area_list}; 构建模式: "
          f"{'段直接填充' if use_interval_voxel else '采样点插值'}")

    pipeline = run_voxel_prediction(
        df, feature_columns, area_list=area_list,
        base_channels=8, n_coefficients=4,
        lr=1e-4, weight_decay=3e-5,
        n_epochs=60, early_stop=12,
        training_config={
            'aspnn_main': {
                'patch_sizes': [(12, 16, 8)],
                'batch_size': 8,
                'train_patches_per_epoch': 2400,
                'val_patches_per_epoch': 2000,
                'pos_center_prob': 0.15,
                'neg_ring_prob': 0.35,
                'val_pos_center_prob': 0.0,
                'val_neg_ring_prob': 0.0,
                'validation_mode': 'full_grid',
                'classification_loss': 'pos_weight_bce_rank',
                'ranking_weight': 0.10,
                'ranking_max_samples': 128,
                'scheduler_params': {
                    'reduce_monitor': 'val_ap',
                    'reduce_patience': 4,
                    'reduce_factor': 0.5,
                    'reduce_min_lr': 1e-6,
                },
                'focal_alpha': 0.65,
                'focal_gamma': 1.5,
                'focal_alpha_min': 0.65,
                'focal_alpha_max': 0.75,
                'thickness_loss_weight': 0.1,
                'classification_loss_weight': 0.65,
            },
        },
        output_base='./checkpoints/acawlr_voxel',
        figures_dir='./figure/voxel',
        skip_total=True,
        area_bounds=AREA_PLOT_BOUNDS,
        split_info=split_info,
        use_interval_voxel=use_interval_voxel,
    )

    # ── v0.8.0: 提取守恒输出并渲染 ──
    _render_conservation_from_pipeline(pipeline)

    return pipeline


def _verify_thickness_conservation(T, t_grids, p_grids, area_key):
    """验证厚度守恒: Σt_l = T, Σp_l = 1。"""
    import numpy as np
    T_arr = np.asarray(T).squeeze()
    t_sum = np.zeros_like(T_arr, dtype=np.float64)
    p_sum = np.zeros_like(T_arr, dtype=np.float64)
    lith_names = []
    for k, v in t_grids.items():
        t_arr = np.asarray(v).squeeze()
        t_sum += t_arr
        lith_names.append(k)
    for k, v in p_grids.items():
        p_sum += np.asarray(v).squeeze()

    # 在有效区域 (T>0.1m) 计算
    valid = T_arr > 0.1
    if valid.any():
        t_err = np.abs(t_sum[valid] - T_arr[valid])
        t_mae = float(t_err.mean())
        t_max_err = float(t_err.max())
        p_err = np.abs(p_sum[valid] - 1.0).mean()
        t_vals = {k: float(np.asarray(v).squeeze()[valid].mean())
                   for k, v in t_grids.items()}
        p_vals = {k: float(np.asarray(v).squeeze().mean())
                   for k, v in p_grids.items()}
        print(f"  [守恒验证 矿区{area_key}] Σt_l - T: MAE={t_mae:.4f}m max={t_max_err:.4f}m  "
              f"Σp_l偏差={p_err:.6f}")
        print(f"    各岩性平均厚度: " +
              ", ".join(f"{k}={t_vals[k]:.1f}m" for k in lith_names if k in t_vals))
        print(f"    各岩性平均比例: " +
              ", ".join(f"{k}={p_vals[k]:.3f}" for k in lith_names if k in p_vals))
        if t_mae > 1.0:
            print(f"    [WARN] 厚度守恒偏差 >1m! 请检查 Layer3 计算")


def _diagnose_thickness_vs_truth(area_df, t_grids, T_grid, area_label):
    """Compare model means to a clearly labelled composition-based reference."""
    import numpy as np

    # 统计真值: 从钻孔段直接计算
    from_c = 'depth_from' if 'depth_from' in area_df.columns else 'seg_from'
    to_c = 'depth_to' if 'depth_to' in area_df.columns else 'seg_to'
    grain_col = 'grain_size' if 'grain_size' in area_df.columns else 'rock_type'
    if from_c not in area_df.columns:
        return

    area_df = area_df.copy()
    area_df['_thick'] = (area_df[to_c] - area_df[from_c]).abs()
    true_total = float(area_df['_thick'].sum())
    from ACAWLR.thickness_conservation import classify_lithology_grain
    classified_lith = area_df[grain_col].apply(classify_lithology_grain)
    true_thick = {}
    for lk in ['mudstone', 'siltstone', 'sandstone']:
        true_thick[lk] = float(area_df.loc[classified_lith == lk, '_thick'].sum())
    three_sum = sum(true_thick.values())

    # 模型输出: 从 t_grids 取有效区域均值
    T_arr = np.asarray(T_grid).squeeze()
    valid = T_arr > 0.1
    model_thick = {}
    for lk in ['mudstone', 'siltstone', 'sandstone']:
        if lk in t_grids:
            t_arr = np.asarray(t_grids[lk]).squeeze()
            model_thick[lk] = float(t_arr[valid].mean()) if valid.any() else 0.0

    # 打印对比
    print(f"\n  [厚度诊断 {area_label}] 钻孔累计量与格网均值 (不同采样口径):")
    print("    参考均值 = 钻孔累计岩性厚度/全部段累计厚度 × T有效格网均值；"
          "差值仅为组成诊断，不是观测误差")
    header = (f"  {'岩性':>10s}  {'钻孔累计(m)':>10s}  {'累计占比%':>9s} "
              f"{'参考均值(m)':>11s}  {'模型均值(m)':>11s}  {'组成差值(m)':>11s}")
    print(header)
    print(f"  {'-'*55}")
    for lk in ['mudstone', 'siltstone', 'sandstone']:
        tv = true_thick.get(lk, 0)
        tp = tv / max(three_sum, 0.01) * 100
        mv = model_thick.get(lk, 0)
        reference_mean = (tv / max(true_total, 0.01) * float(T_arr[valid].mean())
                          if valid.any() else 0.0)
        bias = mv - reference_mean
        print(f"  {lk:>10s}  {tv:>10.1f}  {tp:>8.1f}%  {reference_mean:>11.1f} "
              f"{mv:>11.1f}  {bias:>+11.1f}")

    # 检查比例偏差
    model_sum = sum(model_thick.values())
    if model_sum > 0 and three_sum > 0:
        for lk in ['mudstone', 'siltstone', 'sandstone']:
            true_pct = true_thick.get(lk, 0) / max(three_sum, 0.01) * 100
            model_pct = model_thick.get(lk, 0) / max(model_sum, 0.01) * 100
            diff = abs(model_pct - true_pct)
            if diff > 5:
                print(f"    [WARN] {lk} 比例偏差 {diff:.1f}% (模型{model_pct:.1f}% vs 真值{true_pct:.1f}%)")


def _conservation_redox_grid(result, total_shape):
    redox_result = result.get('redox_result') or {}
    prediction = (redox_result.get('predictions_by_split') or {}).get('train') or {}
    if not redox_result.get('trained') or not prediction.get('supported'):
        return None
    score = np.asarray(prediction.get('signed_score'), dtype=np.float32)
    if score.ndim == 3:
        valid = np.asarray((result.get('voxel_meta') or {}).get(
            'valid_mask', np.isfinite(score)), dtype=bool)
        if valid.shape != score.shape:
            return None
        valid = valid & np.isfinite(score)
        count = valid.sum(axis=0)
        score = np.divide(np.where(valid, score, 0.).sum(axis=0), count,
                          out=np.full(score.shape[1:], np.nan, dtype=np.float32),
                          where=count > 0)
    return score if score.shape == tuple(total_shape) else None


def _render_conservation_from_pipeline(pipeline):
    """从体素训练管道提取守恒 Layer 3 输出并渲染厚度图。"""
    from ACAWLR.visual.lithology_mapper import render_conserved_thickness_maps

    for area_key, r in pipeline.area_results.items():
        trainer = r.get('trainer')
        if trainer is None:
            continue
        if not hasattr(trainer, '_cons_T_grid') or trainer._cons_T_grid is None:
            vprint(f"  [{area_key}] 无守恒输出, 跳过")
            continue

        T = trainer._cons_T_grid
        t_grids = trainer._cons_t_grids
        p_grids = trainer._cons_p_grids
        redox = _conservation_redox_grid(r, np.asarray(T).shape)
        if redox is None:
            print(f"  [WARN] [{area_key}] 无匹配的已训练 redox 分类头；"
                  "跳过氧化还原掩膜，不使用 legacy 未训练输出")
        else:
            vprint(f"  [{area_key}] 使用 train redox 分类头生成守恒分层图")

        if not t_grids:
            print(f"  [WARN] [{area_key}] 守恒 t_grids 为空, 跳过")
            continue

        # 获取网格坐标
        gx = trainer.conservation_grid_x
        gy = trainer.conservation_grid_y
        if gx is None or gy is None:
            print(f"  [WARN] [{area_key}] 无网格坐标, 跳过")
            continue

        save_dir = f'./figure/conservation_area{area_key}'
        try:
            classified_holes = getattr(pipeline, 'classified_holes', None)
            if classified_holes is not None:
                classified_holes = classified_holes[
                    pd.to_numeric(classified_holes['mining_area'], errors='coerce').eq(float(area_key))]
            paths = render_conserved_thickness_maps(
                T, t_grids, p_grids, gx, gy, save_dir=save_dir,
                redox_grid=redox, report_details=False, borehole_table=classified_holes)
            r['conservation_figure_paths'] = paths
            r['conservation_total_path'] = os.path.join(save_dir, 'A_T_total_thickness.png')
        except Exception as e:
            print(f"  [{area_key}] 守恒渲染失败: {e}")


# ==============================================================================
# 铀矿接受量对比分析 (Sheet7)
# ==============================================================================

def compare_with_uranium_reference(all_area_results, split_info, save_dir='./figure/uranium',
                                    bridge=None, voxel_pipeline=None, refined_maps=None,
                                    use_refined_for_uranium=False, figure_registry=None,
                                    projection_root=None):
    """Compare canonical Excel geological projections to Sheet7 soft evidence.

    Display smoothing never changes raw metrics, labels, thresholds or volumes.
    Bridge full-domain projections are deliberately not a geological fallback.
    """
    from pathlib import Path
    from ACAWLR.geo_modeling.projection_source import load_geology_projection
    from ACAWLR.visual.uranium_viz import write_uranium_comparison

    reference = split_info.get('uranium_ref') if split_info else None
    if reference is None:
        print('[INFO] Sheet7 comparison skipped: reference unavailable')
        return {}
    output = {}
    for area_key, result in all_area_results.items():
        voxel_result = _get_area_entry(getattr(voxel_pipeline, 'area_results', {}), area_key)
        if result.get('skipped') and (voxel_result is None or voxel_result.get('skipped')):
            continue
        artifact = result.get('geology_projection_values_artifact')
        if artifact is None:
            artifact = (voxel_result or {}).get('geology_projection_values_artifact')
        audit_path = (voxel_result or {}).get('geology_visualization_audit')
        directory = (Path(artifact).parent if artifact else Path(audit_path).parent if audit_path
                     else Path(projection_root) / f'area{area_key}' if projection_root is not None else None)
        if directory is not None and not directory.exists() and voxel_result is None and not artifact:
            directory = None
        if directory is None and voxel_result is not None:
            source_excel = voxel_result.get('visualization_source_excel')
            if source_excel:
                directory = Path(source_excel).parent
        if directory is not None:
            try:
                values, grid_x, grid_y, info = load_geology_projection(directory)
            except (OSError, ValueError, KeyError) as exc:
                print(f'[WARN] area{area_key}: canonical uranium projection unavailable; no raw fallback: {exc}')
                continue
        elif voxel_result is not None and not voxel_result.get('skipped'):
            print(f'[WARN] area{area_key}: geological projection not exported; uranium comparison skipped')
            continue
        else:
            values = result.get('prospect_map')
            spatial = result.get('sp')
            if values is None or spatial is None:
                print(f'[WARN] area{area_key}: no coordinate-audited projection for uranium comparison')
                continue
            grid_x, grid_y = spatial['grid_x'], spatial['grid_y']
            info = {'source': 'tabular_plane_predictions', 'method': 'tabular_plane', 'domain': 'tabular',
                    'source_excel': result.get('plane_source_excel'), 'source_sheet': result.get('plane_source_sheet'),
                    'uses_npz_probability': False, 'comparison_role': 'diagnostic_no_voxel_geology'}
        classified_for_area = (split_info.get('classified_holes')
                               if split_info is not None else None)
        if classified_for_area is not None and len(classified_for_area):
            classified_for_area = classified_for_area[
                classified_for_area['mining_area'].eq(area_key)].copy()
        constraint_boreholes = result.get('area_df_clean')
        if constraint_boreholes is None or len(constraint_boreholes) == 0:
            constraint_boreholes = (voxel_result or {}).get('drillhole_frame')
        info['comparison_constraints'] = {
            'distance_scale_m': float(os.environ.get('ACAWLR_URANIUM_DISTANCE_SCALE_M', '500')),
            'max_distance_m': float(os.environ.get('ACAWLR_URANIUM_MAX_DISTANCE_M', '2000')),
            'policy': 'nearest_drillhole_gaussian_attenuation_and_sheet7_max_cap',
        }
        audit = write_uranium_comparison(
            area_key, values, grid_x, grid_y, reference, save_dir, info,
            figure_registry=figure_registry, borehole_table=classified_for_area,
            constraint_borehole_table=constraint_boreholes)
        result['sheet7_comparison_audit'] = audit
        output[area_key] = audit
        metrics = audit['full_common_domain']
        print(f'[INFO] uranium area{area_key}: source={info["method"]}, n={metrics["n"]}, '
              f'Pearson={metrics["pearson"]}, MAE={metrics["mae"]}; constrained raw metrics, XY display smoothing')
    print(f'[INFO] uranium figures {2 * len(output)} -> {save_dir}')
    return output


# ==============================================================================
# 空间参数计算
# ==============================================================================

def compute_spatial_params(df, target_cell_meters=50, target_z_meters=10,
                           x_range=None, y_range=None):
    """根据数据坐标范围计算网格和可视化参数。

    参数:
      x_range: (x_min, x_max) 可选, 覆盖数据驱动的X范围 (用于限定成图区域)
      y_range: (y_min, y_max) 可选, 覆盖数据驱动的Y范围 (用于限定成图区域)
    """
    df = df.copy()
    # ── 成图范围: 优先使用预定义范围, 否则使用数据驱动范围 ──
    x_min, x_max = x_range if x_range is not None else (df['x'].min(), df['x'].max())
    y_min, y_max = y_range if y_range is not None else (df['y'].min(), df['y'].max())
    z_col_actual = 'z_absolute' if 'z_absolute' in df.columns else 'z'
    z_min, z_max = df[z_col_actual].min(), df[z_col_actual].max()
    x_span, y_span, z_span = x_max - x_min, y_max - y_min, z_max - z_min
    grid_nx = max(50, min(100, int(np.ceil(x_span / target_cell_meters))))
    grid_ny = max(50, min(100, int(np.ceil(y_span / target_cell_meters))))
    cell_x, cell_y = x_span / grid_nx, y_span / grid_ny
    grid_x = np.linspace(x_min, x_max, grid_nx)
    grid_y = np.linspace(y_min, y_max, grid_ny)
    grid_xx, grid_yy = np.meshgrid(grid_x, grid_y)
    grid_z_flat = np.full(grid_nx * grid_ny, (z_min + z_max) / 2)

    if 'hole_id' in df.columns:
        hp = df.groupby('hole_id').agg(
            x=('x', 'first'), y=('y', 'first'), z_mean=(z_col_actual, 'mean'),
            target_max=('target', 'max'), n_samples=('target', 'count')).reset_index()
    else:
        df_tmp = df.copy()
        df_tmp['hole_id'] = df_tmp.groupby(['x', 'y']).ngroup()
        hp = df_tmp.groupby('hole_id').agg(
            x=('x', 'first'), y=('y', 'first'), z_mean=(z_col_actual, 'mean'),
            target_max=('target', 'max'), n_samples=('target', 'count')).reset_index()

    return {
        'x_min': x_min, 'x_max': x_max, 'y_min': y_min, 'y_max': y_max,
        'z_min': z_min, 'z_max': z_max, 'x_span': x_span, 'y_span': y_span, 'z_span': z_span,
        'grid_nx': grid_nx, 'grid_ny': grid_ny, 'cell_x': cell_x, 'cell_y': cell_y,
        'marker_size': max(25, min(150, 12000 / max(grid_nx, grid_ny))),
        'fig_width': max(10, min(28, grid_nx / 7)),
        'fig_height': max(8, min(22, grid_ny / 7)),
        'grid_x': grid_x, 'grid_y': grid_y, 'grid_xx': grid_xx, 'grid_yy': grid_yy,
        'grid_z_flat': grid_z_flat, 'hole_positions': hp, 'df_clean': df,
    }


# ==============================================================================
# 主入口
# ==============================================================================

if __name__ == '__main__':
    from ACAWLR.cli_utils import configure_windows_utf8
    configure_windows_utf8()
    if os.environ.get('ACAWLR_SEDIMENTARY_EXPERIMENT', '0') == '1':
        experiment_root = os.path.abspath(os.environ.get(
            'ACAWLR_SEDIMENTARY_OUTPUT_DIR', os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'experiments', 'sedimentary_interface')))
        os.makedirs(experiment_root, exist_ok=True)
        os.chdir(experiment_root)
        DATA_DIR = os.path.join(experiment_root, 'data')
        os.makedirs(DATA_DIR, exist_ok=True)
        PRETRAINED_BEST_PATH = os.path.join(DATA_DIR, 'pretrained_best.pt')
        OPTIMIZER_CACHE_FILE = os.path.join(DATA_DIR, '.optimizer_cache.json')
        print(f'  [INFO] sedimentary experimental outputs isolated: {experiment_root}')
    optional_diagnostics = os.environ.get(
        'ACAWLR_OPTIONAL_DIAGNOSTICS', '0').strip().lower() in {'1', 'true', 'yes'}
    sheet7_comparison = os.environ.get(
        'ACAWLR_SHEET7_COMPARISON', '1').strip().lower() in {'1', 'true', 'yes'}
    sheet7_soft_prior = os.environ.get('ACAWLR_SHEET7_SOFT_PRIOR', '1') == '1'
    print("  ACAWLR 矿产前景预测 (v0.9.1 各向异性GNNWR桥接)")
    print("  流程: 岩性段导入 → ASPNN各向异性体素 → Voxel→Tabular → GeologicalGNNWR")
    print(f"  可选诊断: {'已启用' if optional_diagnostics else '已关闭'} "
          "(ACAWLR_OPTIONAL_DIAGNOSTICS=1 可启用)")

    from ACAWLR.capability import (
        build_capability_report, run_compile_smoke, write_capability_report)
    try:
        compile_smoke = run_compile_smoke()
        if compile_smoke['passed']:
            vprint("  正式预测头语义编译: 通过")
        else:
            print("  [WARN] 正式预测头语义编译失败，详细结果见能力报告")
    except Exception as e:
        compile_smoke = {'passed': False, 'reason': str(e)}
        print(f"  正式预测头语义编译失败: {e}")

    # ═══════════════════════════════════════════════════════════════════════════
    # Step 0: 数据加载 (直接从Excel加载岩性段, 无采样)
    # ═══════════════════════════════════════════════════════════════════════════
    df, feature_columns, spatial_columns, target_column, area_list, split_info = \
        load_interval_data(load_uranium_ref=sheet7_comparison or sheet7_soft_prior)
    if df is None:
        print("\nExcel加载失败, 退出.")
        sys.exit(0)
    split_info['oof_support_config'] = {
        **DEFAULT_SUPPORT_CONFIG,
        'control_radius_m': float(os.environ.get('ACAWLR_HOLE_CONTROL_RADIUS_M', '50')),
        'local_radius_m': float(os.environ.get('ACAWLR_LOCAL_SUPPORT_RADIUS_M', '1000')),
        'xy_bandwidth_m': float(os.environ.get('ACAWLR_XY_BANDWIDTH_M', '200')),
        'z_bandwidth_m': float(os.environ.get('ACAWLR_Z_BANDWIDTH_M', '20')),
        'nearest_distance_scale_m': float(os.environ.get('ACAWLR_NEAREST_DISTANCE_SCALE_M', '200')),
        'min_local_holes': int(os.environ.get('ACAWLR_MIN_LOCAL_HOLES', '2')),
    }
    split_info['spatial_tuning_config'] = {
        'enabled': os.environ.get('ACAWLR_SPATIAL_TUNING', '1') == '1',
        'epochs': int(os.environ.get('ACAWLR_SPATIAL_TUNING_EPOCHS', '20')),
        'feature_columns': list(feature_columns), 'n_splits': 3,
    }
    if split_info['spatial_tuning_config']['enabled']:
        print('  [INFO] GNNWR nested spatial tuning: whole-hole inner AP; independent XY/Z, '
              'nearest-distance and local-hole support; extra training cost '
              '(ACAWLR_SPATIAL_TUNING=0 disables search)')
    if not sheet7_soft_prior:
        split_info['_sheet7_soft_disabled'] = True

    from ACAWLR.visual.figure_registry import FigureRegistry
    from ACAWLR.visual.scale_cache import VisualScaleCache
    figure_registry = FigureRegistry('./figure')
    figure_registry.set_feature_schema(split_info.get('feature_schema'))
    scale_cache = VisualScaleCache()

    # ═══════════════════════════════════════════════════════════════════════════
    # Step 1: ASPNN 体素模型 (段直接填充, 无采样)
    # ═══════════════════════════════════════════════════════════════════════════
    print("  Step 1: ASPNN 体素模型（段直接填充；矿区1/2北→南，矿区3东→西）")
    try:
        voxel_pipeline = demo_voxel_mode(df, feature_columns, area_list,
                                         split_info=split_info,
                                         use_interval_voxel=True)
    except Exception as e:
        print(f"ASPNN 体素模式失败: {e}")
        import traceback; traceback.print_exc()
        voxel_pipeline = None

    # ═══════════════════════════════════════════════════════════════════════════
    # Step 1b: 可选 SpatialFieldRefiner 诊断
    # ═══════════════════════════════════════════════════════════════════════════
    refined_maps = {}
    refiner_models = {}
    if optional_diagnostics:
        print("  Step 1b: optional SpatialFieldRefiner diagnostic")
        try:
            refined_maps, refiner_models = run_spatial_refinement(
                voxel_pipeline, df, split_info, area_list)
            if len(refined_maps):
                vprint(f"  精化矿区: {list(refined_maps.keys())}")
                _save_model_fields_npz(refined_maps, split_info,
                    save_dir=('./figure/uranium' if split_info.get('sedimentary_config', {}).get('enabled') else None))
        except Exception as e:
            print(f"空间精化失败: {e}")
            import traceback; traceback.print_exc()

    # ═══════════════════════════════════════════════════════════════════════════
    # Step 0c: ASPNN特征增强 (v0.9.1) — 将体素各向异性特征注入Tabular数据
    # ═══════════════════════════════════════════════════════════════════════════
    df_aug, aug_feature_cols, bridge = augment_with_aspnn(
        df, feature_columns, spatial_columns, voxel_pipeline,
        split_info=split_info)

    # 若 SpatialFieldRefiner 未产出精化场，回退到 ASPNN 原生投影并保存
    if bridge is not None:
        _save_aspnn_projection_npz(bridge, area_list, split_info,
            save_dir=('./figure/uranium' if split_info.get('sedimentary_config', {}).get('enabled') else None))

    # ═══════════════════════════════════════════════════════════════════════════
    # Step 2: 固定 optimizer/scheduler；可选 benchmark 仅在显式开关下运行
    # ═══════════════════════════════════════════════════════════════════════════
    area_best_opts = {area: 'Adam' for area in area_list}
    area_best_schs = {area: 'Reduce' for area in area_list}
    area_pretrained_paths = {area: None for area in area_list}
    area_aug_configs = {}
    default_aspnn_cols = [c for c in aug_feature_cols if c.startswith('aspnn_')]
    default_use_geological = len(default_aspnn_cols) >= 3 and bool(
        'aspnn_sheet7_prior' in default_aspnn_cols or
        df_aug.get('aspnn_prior_available', pd.Series(False, index=df_aug.index)).fillna(False).any()
        or df_aug.get('aspnn_sheet7_available', pd.Series(False, index=df_aug.index)).fillna(False).any())
    aug_config = {
        'use_geological': default_use_geological,
        'original_feat_cols': ([c for c in aug_feature_cols
                                if not c.startswith('aspnn_')]
                               if default_use_geological else list(aug_feature_cols)),
        'aspnn_cols': default_aspnn_cols if default_use_geological else [],
        'geological_aniso_feat_dim': (
            _geological_aniso_feat_dim(default_aspnn_cols)
            if default_use_geological else 0),
    }
    train_mode = 'binary'

    if optional_diagnostics:
        print("\n  Step 2: optional optimizer/scheduler benchmark")
        for area_name in area_list:
            try:
                result_tuple = run_optimizer_comparison(
                    df_aug, aug_feature_cols, spatial_columns, target_column,
                    split_info=split_info, bridge=bridge, area_name=area_name)
                if result_tuple is not None:
                    best_result, _, _, _, area_aug_config, pretrained_path = result_tuple
                    area_best_opts[area_name] = best_result['optimizer']
                    area_best_schs[area_name] = best_result['scheduler']
                    area_pretrained_paths[area_name] = pretrained_path
                    if area_aug_config is not None:
                        area_aug_configs[area_name] = area_aug_config
            except Exception as e:
                print(f"  矿区{area_name} 优化器对比失败，使用固定配置: {e}")
    best_opt = area_best_opts.get(area_list[0], 'Adam') if area_list else 'Adam'
    best_sch = area_best_schs.get(area_list[0], 'Reduce') if area_list else 'Reduce'

    # ═══════════════════════════════════════════════════════════════════════════
    # Step 3: GeologicalGNNWR 训练 (每矿区使用本区最佳组合 + 本区预训练权重)
    # ═══════════════════════════════════════════════════════════════════════════
    print("  Step 3: GeologicalGNNWR 训练")
    try:
        all_area_results = run_final_training_and_viz(
            df_aug, aug_feature_cols, spatial_columns, target_column,
            area_list, best_opt, best_sch, mode=train_mode,
            skip_viz=True, split_info=split_info,
            aug_config=aug_config, bridge=bridge,
            pretrained_paths=area_pretrained_paths,
            area_best_opts=area_best_opts, area_best_schs=area_best_schs,
            area_aug_configs=area_aug_configs)
    except Exception as e:
        print(f"训练失败: {e}")
        import traceback; traceback.print_exc()
        all_area_results = {}

    # ═══════════════════════════════════════════════════════════════════════════
    # Step 3b: 可选钻孔级 GNNWR 诊断
    # ═══════════════════════════════════════════════════════════════════════════
    dh_gnnwr_results = None
    if optional_diagnostics:
        print("  Step 3b: optional drillhole-level GNNWR diagnostic")
        try:
            from ACAWLR.drillhole_gnnwr import run_drillhole_gnnwr
            dh_gnnwr_results, dh_pipeline = run_drillhole_gnnwr(
                df_aug, aug_feature_cols, spatial_columns, target_column,
                split_info=split_info, bridge=bridge, area_list=area_list)
            if dh_gnnwr_results and all_area_results:
                dh_pipeline.compare_with_segment_gnnwr(all_area_results)
        except Exception as e:
            print(f"钻孔级 GNNWR 失败: {e}")
            import traceback; traceback.print_exc()

    # ═══════════════════════════════════════════════════════════════════════════
    # Step 4: 矿体 GNNWR 精化分析 + 厚度图 (依赖体素+Tabular模型, 训练完成后统一执行)
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"  Step 4: 矿体 GNNWR 精化分析 + 厚度图")
    try:
        generate_deferred_viz(all_area_results, df_aug, spatial_columns,
                              target_column, area_list,
                              voxel_pipeline=voxel_pipeline,
                              figure_registry=figure_registry,
                              scale_cache=scale_cache,
                              render_area_viz=True, render_path1=True)
    except Exception as e:
        print(f"矿体分析/厚度图失败: {e}")
        import traceback; traceback.print_exc()

    # ═══════════════════════════════════════════════════════════════════════════
    # Step 4b: 可选 Sheet7 参考对比
    # ═══════════════════════════════════════════════════════════════════════════
    if sheet7_comparison:
        print(f"  Step 4b: Sheet7 reference comparison")
        try:
            compare_with_uranium_reference(
                all_area_results, split_info,
                bridge=bridge, voxel_pipeline=voxel_pipeline,
                refined_maps=refined_maps,
                figure_registry=figure_registry)
        except Exception as e:
            print(f"铀矿对比失败: {e}")
            import traceback; traceback.print_exc()

    # ═══════════════════════════════════════════════════════════════════════════
    # Step 5b: 导出全部运算数据为 Excel (网格 + 统计 + 指标)
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"  Step 5b: 导出全部运算数据为 Excel")
    try:
        from ACAWLR.export_to_excel import export_from_main
        export_from_main(all_area_results, voxel_pipeline, split_info, df)
    except Exception as e:
        print(f"数据导出失败: {e}")
        import traceback; traceback.print_exc()

    try:
        capability_report = build_capability_report(
            voxel_pipeline=voxel_pipeline,
            all_area_results=all_area_results,
            refined_maps=refined_maps,
            drillhole_results=dh_gnnwr_results,
            compile_smoke=compile_smoke)
        write_capability_report(capability_report, save_dir='./figure')
    except Exception as e:
        print(f"能力报告导出失败: {e}")
        import traceback; traceback.print_exc()

    try:
        for scale_key, scale_meta in scale_cache.export().items():
            figure_registry.add_scale(scale_key, scale_meta)
        manifest_json, manifest_csv = figure_registry.write_manifest()
        vprint(f"  图件manifest: {manifest_json} / {manifest_csv}")
    except Exception as e:
        print(f"图件manifest导出失败: {e}")

    # ═══════════════════════════════════════════════════════════════════════════
    # 最终报告
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n  Tabular 每矿区训练配置:")
    for a in area_list:
        _o = area_best_opts.get(a, best_opt)
        _s = area_best_schs.get(a, best_sch)
        print(f"    矿区{a}: {_o}+{_s}")
    print(f"\n  ASPNN 体素模式 (base_channels=6):")
    if voxel_pipeline is not None:
        has_any = False
        if voxel_pipeline.total_result:
            has_any = _print_voxel_result_summary('全地区', voxel_pipeline.total_result)
        for a, r in voxel_pipeline.area_results.items():
            reported = _print_voxel_result_summary(f'矿区{a}', r)
            has_any = has_any or reported
            if not reported:
                continue
            redox = r.get('redox_result') or {}
            if redox.get('trained'):
                rm = redox.get('formal_metrics') or {}
                print(f"    redox颜色代理: split={redox.get('metrics_split')} "
                      f"formal={redox.get('formal', False)} "
                      f"macro-F1={rm.get('macro_f1', float('nan')):.4f} "
                      f"balanced-acc={rm.get('balanced_accuracy', float('nan')):.4f}")
            has_any = True
        if not has_any:
            print(f"  (训练失败, 显存不足; 可尝试减小体素或降低 base_channels)")
    else:
        print(f"  (未运行)")
    print(f"\n  Tabular 前景图 (dense_layers=[64,32,16]; 按矿区选择 prior/无prior):")
    for area_key in all_area_results:
        r = all_area_results[area_key]
        if r.get('skipped'):
            print(f"  矿区{area_key}: 跳过 (训练集为空, 该矿区仅作为测试集)")
            continue
        m = r.get('metrics')
        label = f'矿区{area_key}'
        if m is None:
            validation_m = r.get('validation_metrics')
            if validation_m is not None:
                if train_mode == 'regression':
                    print(f"  {label}: 无独立测试指标; "
                          f"validation RMSE={validation_m.rmse:.4f}m "
                          f"R2={validation_m.r2:.4f} MAE={validation_m.mae:.4f}m")
                else:
                    print(f"  {label}: 无独立测试指标; "
                          f"validation AUC={validation_m.auc:.4f} "
                          f"F1={validation_m.f1:.4f}")
            else:
                print(f"  {label}: 无可用评估指标")
            continue
        if train_mode == 'regression':
            print(f"  {label}: RMSE={m.rmse:.4f}m R2={m.r2:.4f} MAE={m.mae:.4f}m")
        else:
            role = ('独立测试' if r.get('test_metric_role', 'formal') == 'formal'
                    else 'Sheet7辅助诊断，非独立成绩')
            print(f"  {label} [{role}]: AUC={m.auc:.4f} AP={m.interval_pr_auc_ap:.4f} "
                  f"MCC={m.mcc:.4f} F1={m.f1:.4f} ECE={m.ece:.4f}")
    print(f"\n  厚度图: ./figure/thickness/ (四路径, 单位: 米)")
    print(f"  矿体分析: ./figure/ore_body/ (GNNWR高值体素精化)")
    print(f"  体素图: ./figure/voxel/")
    print(f"  Tabular图: ./figure/tabular_area*/")
    print(f"  全数据: ./figure/acawlr_all_data.xlsx")
