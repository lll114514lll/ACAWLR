#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 全部运算数据导出为 Excel
================================
将厚度网格、钻孔统计、评价指标、守恒验证等所有计算中间结果
导出为结构化 Excel 表格, 可用外部软件 (ArcGIS/Surfer/Origin) 自行绘图。

导出内容:
  1. 钻孔级岩性厚度统计
  2. 路径1: 实测厚度 IDW 网格 (每岩性 × 每氧化还原态)
  3. 路径2: 守恒厚度网格 (总厚度 T + 各岩性 t_l)
  4. 路径3: 矿体潜势网格
  5. 路径4: GNNWR 精化网格
  6. 体素 2D 投影网格
  7. 评价指标汇总
  8. 守恒诊断数据
  9. Shapley 值 (若有)

用法:
  from ACAWLR.export_to_excel import export_all_to_excel
  export_all_to_excel(all_area_results, voxel_pipeline, split_info, output_path)
"""

import os, sys
import re
import numpy as np
import pandas as pd
from collections import defaultdict

LITH_KEYS = ['mudstone', 'siltstone', 'sandstone']
OX_STATES = [('all', None), ('oxidized', 'oxidized'), ('reduced', 'reduced')]


def _compute_per_hole_stats(df):
    """计算钻孔级岩性厚度统计。"""
    grain_col = 'grain_size' if 'grain_size' in df.columns else 'rock_type'
    from_c = 'depth_from' if 'depth_from' in df.columns else 'seg_from'
    to_c = 'depth_to' if 'depth_to' in df.columns else 'seg_to'

    # 段级去重
    seen = set()
    hole_xy = {}
    hole_totals = defaultdict(float)
    hole_lith = {lk: defaultdict(float) for lk in LITH_KEYS}
    hole_gone = {}
    hole_area = {}

    from ACAWLR.thickness_conservation import classify_lithology_grain

    for _, row in df.iterrows():
        hid = row['hole_id']
        area = row['mining_area'] if 'mining_area' in df.columns else None
        hole_key = (area, hid)
        seg_key = (area, hid, float(row[from_c]), float(row[to_c]))
        if seg_key in seen:
            continue
        seen.add(seg_key)
        thick = abs(row[to_c] - row[from_c])
        hole_totals[hole_key] += thick
        if hole_key not in hole_xy:
            hole_xy[hole_key] = (float(row['x']), float(row['y']))
        if 'gone' in df.columns and hole_key not in hole_gone:
            hole_gone[hole_key] = row['gone']
        if 'mining_area' in df.columns and hole_key not in hole_area:
            hole_area[hole_key] = area

        grain = row.get('grain_size', row.get('lithology', ''))
        lith_class = classify_lithology_grain(grain)
        if lith_class in hole_lith:
            hole_lith[lith_class][hole_key] += thick

    rows = []
    for hole_key in sorted(hole_totals.keys(), key=str):
        area, hid = hole_key
        T = hole_totals[hole_key]
        row = {
            'hole_id': hid,
            'x': hole_xy[hole_key][0],
            'y': hole_xy[hole_key][1],
            'total_thickness_m': round(T, 2),
            'gone': hole_gone.get(hole_key, -1),
            'mining_area': hole_area.get(hole_key, area if area is not None else ''),
        }
        for lk in LITH_KEYS:
            t = hole_lith[lk].get(hole_key, 0.0)
            row[f'{lk}_thickness_m'] = round(t, 2)
            row[f'{lk}_proportion'] = round(t / max(T, 0.01), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def _grid_to_dataframe(grid, grid_x, grid_y, value_name='value'):
    """将 (H,W) 网格展平为 DataFrame, 含 x,y 坐标列。"""
    gx, gy = np.meshgrid(grid_x, grid_y)
    g_arr = np.asarray(grid).squeeze()
    return pd.DataFrame({
        'x': gx.flatten(),
        'y': gy.flatten(),
        value_name: g_arr.flatten(),
    })

def _safe_grid(grid, grid_x, grid_y, name):
    """安全展平网格, 容错空/None。"""
    if grid is None:
        return None
    try:
        return _grid_to_dataframe(grid, grid_x, grid_y, name)
    except Exception:
        return None


def _safe_sheet_name(writer, sheet_name):
    name = re.sub(r'[\\/*?:\[\]]', '_', str(sheet_name)).strip() or 'Sheet'
    base = name[:31]
    candidate = base
    suffix_index = 2
    while candidate in writer.sheets:
        suffix = f'_{suffix_index}'
        candidate = f'{base[:31 - len(suffix)]}{suffix}'
        suffix_index += 1
    return candidate


def _write_df_sheet(writer, df, sheet_name, max_rows=1048575):
    """Write a DataFrame to an Excel sheet with a safe 31-character name."""
    if df is None or len(df) == 0:
        return False
    for chunk_index, start in enumerate(range(0, len(df), max_rows), start=1):
        chunk_name = sheet_name if chunk_index == 1 else f'{sheet_name}_{chunk_index}'
        safe_name = _safe_sheet_name(writer, chunk_name)
        df.iloc[start:start + max_rows].to_excel(
            writer, sheet_name=safe_name, index=False)
    return True


def _write_prediction_exports(writer, area_key, result):
    """Export test/all/known-ore predictions and hole-level coverage for one area."""
    prefix = f"area{area_key}" if area_key is not None else "all"
    n_written = 0
    if _write_df_sheet(writer, result.get('plane_prediction_df'), f'{prefix}_plane_predictions'):
        n_written += 1
    if _write_df_sheet(writer, result.get('test_df_viz'), f'{prefix}_test_predictions'):
        n_written += 1
    if _write_df_sheet(writer, result.get('all_df_viz'), f'{prefix}_all_predictions'):
        n_written += 1
    if _write_df_sheet(writer, result.get('known_ore_df_viz'), f'{prefix}_known_ore'):
        n_written += 1
    coverage = result.get('coverage_summary')
    if _write_df_sheet(writer, coverage, f'{prefix}_ore_coverage'):
        n_written += 1
        try:
            known = coverage[coverage.get('is_known_ore_hole', False).astype(bool)]
            n_known = int(len(known))
            n_exported = int(known.get('covered_by_prediction_export', True).sum()) if n_known else 0
            n_hit = int(known.get('hit_at_threshold', False).astype(bool).sum()) if n_known else 0
            cov = 100.0 * n_exported / max(n_known, 1)
            hit_cov = 100.0 * n_hit / max(n_known, 1)
            print(f"    [{prefix}] 已知含矿孔预测导出: {n_exported}/{n_known} ({cov:.1f}%), "
                  f"阈值命中: {n_hit}/{n_known} ({hit_cov:.1f}%)")
        except Exception:
            pass
    thickness_eval = result.get('thickness_hole_evaluation') or {}
    for split_name, payload in thickness_eval.items():
        if not isinstance(payload, dict):
            continue
        rows = payload.get('per_hole')
        if _write_df_sheet(writer, rows, f'{prefix}_{split_name}_厚度按孔'):
            n_written += 1
        metrics = payload.get('metrics')
        if metrics:
            metrics_df = pd.DataFrame([{
                'area': area_key,
                'split': split_name,
                **metrics,
                'evaluation_semantics': payload.get('evaluation_semantics'),
            }])
            if _write_df_sheet(writer, metrics_df, f'{prefix}_{split_name}_厚度指标'):
                n_written += 1
    thin_reports = result.get('thin_layer_reports_by_split') or {}
    for split_name, payload in thin_reports.items():
        if isinstance(payload, dict) and _write_df_sheet(
                writer, payload.get('bins'), f'{prefix}_{split_name}_薄层分箱'):
            n_written += 1
    candidate_reports = result.get('thin_candidate_components_by_split') or {}
    for split_name, payload in candidate_reports.items():
        if isinstance(payload, dict) and _write_df_sheet(
                writer, payload.get('component_table'), f'{prefix}_{split_name}_薄层候选'):
            n_written += 1
    return n_written


# ══════════════════════════════════════════════════════════════════════════════
# 主导出函数
# ══════════════════════════════════════════════════════════════════════════════

def _metric_export_row(area, metric, split, formal=False):
    row = {'area': str(area), 'split': split,
           'role': 'formal_test' if formal else 'diagnostic'}
    if getattr(metric, 'mode', 'binary') == 'regression':
        for name, field in (('RMSE', 'rmse'), ('R2', 'r2'), ('MAE', 'mae')):
            row[name] = float(getattr(metric, field, np.nan))
    else:
        for name, field in (('AUC', 'auc'), ('AP', 'interval_pr_auc_ap'), ('MCC', 'mcc'),
                            ('F1', 'f1'), ('Precision', 'precision'), ('Recall', 'recall'),
                            ('ECE', 'ece'), ('Brier', 'brier')):
            row[name] = float(getattr(metric, field, np.nan))
    return row


def _export_all_to_excel_impl(all_area_results, voxel_pipeline=None,
                              split_info=None, df_raw=None,
                              output_path='./figure/acawlr_all_data.xlsx',
                              writer=None):
    """
    将 ACAWLR 全部运算数据导出为一个多 Sheet Excel 文件。

    参数:
      all_area_results: run_final_training_and_viz 的返回值
      voxel_pipeline: VoxelPredictionPipeline 或 None
      split_info: 数据划分信息 (含 uranium_ref)
      df_raw: 原始钻孔 DataFrame (用于钻孔级统计)
      output_path: 输出路径
    """
    print(f"  导出全部运算数据为 Excel")

    owns_writer = writer is None
    writer = writer if writer is not None else pd.ExcelWriter(
        output_path, engine='openpyxl')

    # ── Sheet 1: 钻孔级岩性厚度 ──
    if df_raw is not None:
        hole_stats = _compute_per_hole_stats(df_raw)
        hole_stats.to_excel(writer, sheet_name='钻孔岩性厚度', index=False)
        print(f"  [1/9] 钻孔岩性厚度: {len(hole_stats)} 孔")

    # ── Sheet 2: 全局岩性比例 ──
    if df_raw is not None:
        grain_col = 'grain_size' if 'grain_size' in df_raw.columns else 'rock_type'
        from_c = 'depth_from' if 'depth_from' in df_raw.columns else 'seg_from'
        to_c = 'depth_to' if 'depth_to' in df_raw.columns else 'seg_to'
        from ACAWLR.thickness_conservation import classify_lithology_grain
        classified = df_raw[grain_col].apply(classify_lithology_grain)
        global_rows = []
        for lk in LITH_KEYS:
            sub = df_raw[classified == lk]
            if len(sub) > 0:
                group_cols = (['mining_area', 'hole_id']
                              if 'mining_area' in sub.columns else ['hole_id'])
                per_hole = sub.groupby(group_cols).apply(
                    lambda g: (g[to_c] - g[from_c]).abs().sum(), include_groups=False)
                global_rows.append({
                    'lithology': lk, 'total_thickness_m': per_hole.sum(),
                    'n_holes_with_lith': len(per_hole),
                    'mean_per_hole_m': per_hole.mean(),
                    'max_per_hole_m': per_hole.max(),
                    'min_per_hole_m': per_hole.min(),
                    'std_per_hole_m': per_hole.std(),
                })
        pd.DataFrame(global_rows).to_excel(
            writer, sheet_name='全局岩性比例', index=False)
        print(f"  [2/9] 全局岩性比例: {len(global_rows)} 行")

    # ── Sheet 3: 路径1+2 厚度网格 (每个矿区, 每个岩性, 每个氧化还原态) ──
    grid_sheets = []
    for area_key, r in all_area_results.items():
        area_suffix = f'_area{area_key}' if area_key is not None else ''
        area_label = f'矿区{area_key}' if area_key is not None else '全部'

        sp = r.get('sp')
        if sp is None:
            continue
        gx, gy = sp['grid_x'], sp['grid_y']

        # 3a: 路径1 IDW 厚度
        for lk in LITH_KEYS:
            for ox_label, ox_val in OX_STATES:
                try:
                    from ACAWLR.visual.lithology_mapper import draw_lithology_thickness_direct
                    df_area = r.get('area_df_clean', df_raw)
                    if df_area is None:
                        continue
                    grid = draw_lithology_thickness_direct(
                        df_area, sp, lk, ox_val, interp_method='idw',
                        closed_contour=(lk in ('mudstone', 'siltstone')),
                        area_key=area_key, render=False)
                    if grid is not None and grid.max() > 0:
                        ox_suffix = f'_{ox_label}' if ox_label != 'all' else ''
                        df_grid = _grid_to_dataframe(grid, gx, gy, f'{lk}{ox_suffix}_thickness_m')
                        sheet_name = _safe_sheet_name(
                            writer, f'{area_label}_{lk}{ox_suffix}')
                        df_grid.to_excel(writer, sheet_name=sheet_name, index=False)
                        grid_sheets.append(sheet_name)
                except Exception as e:
                    print(f"    路径1 {area_label}/{lk}/{ox_label}: {e}")

        # 3b: 路径2 守恒厚度 (从 trainer 提取)
        if voxel_pipeline is not None:
            vr = voxel_pipeline.area_results.get(area_key, {})
            trainer = vr.get('trainer')
            if trainer and hasattr(trainer, '_cons_T_grid') and trainer._cons_T_grid is not None:
                T_g = trainer._cons_T_grid
                t_g = trainer._cons_t_grids
                p_g = trainer._cons_p_grids
                cgx = trainer.conservation_grid_x
                cgy = trainer.conservation_grid_y
                if cgx is not None:
                    T_df = _safe_grid(T_g, cgx, cgy, 'total_thickness_m')
                    if T_df is not None:
                        T_df.to_excel(writer, sheet_name=_safe_sheet_name(
                            writer, f'{area_label}_T_total'), index=False)
                    for lk in LITH_KEYS:
                        if lk in t_g:
                            t_df = _safe_grid(t_g[lk], cgx, cgy, f'{lk}_conserved_m')
                            if t_df is not None:
                                t_df.to_excel(writer, sheet_name=_safe_sheet_name(
                                    writer, f'{area_label}_t_{lk}'), index=False)
                        if lk in p_g:
                            p_df = _safe_grid(p_g[lk], cgx, cgy, f'{lk}_proportion')
                            if p_df is not None:
                                p_df.to_excel(writer, sheet_name=_safe_sheet_name(
                                    writer, f'{area_label}_p_{lk}'), index=False)

    print(f"  [3/9] 厚度网格: {len(grid_sheets)} 个 sheet")

    # ── Sheet 4: 预测结果覆盖导出 ──
    pred_sheets = 0
    for area_key, r in all_area_results.items():
        if r.get('skipped'):
            continue
        pred_sheets += _write_prediction_exports(writer, area_key, r)
    print(f"  [4/9] 预测结果覆盖: {pred_sheets} 个 sheet")

    # ── Sheet 5: ASPNN 2D 投影 ──
    asppn_sheets = 0
    if voxel_pipeline is not None:
        for area_key, vr in voxel_pipeline.area_results.items():
            label = f'area{area_key}'
            volume = vr.get('probability_inference_raw')
            if volume is None:
                volume = (vr.get('probability_inference_raw_by_split') or {}).get('train')
            meta = vr.get('voxel_meta')
            if volume is None or meta is None:
                continue
            vol = np.asarray(volume).squeeze()
            from .voxel_output_contract import output_metadata, volume_by_domain
            from .geo_modeling.voxel_grid import voxel_frame
            voxel_frame(vol, meta).to_excel(
                writer, sheet_name=_safe_sheet_name(writer, f'{label}_voxel_predictions'), index=False)
            source_meta = meta
            meta = output_metadata(vol, source_meta)
            volume_by_domain(vol, source_meta, label, vr.get('output_geo_mask')).to_excel(
                writer, sheet_name=_safe_sheet_name(writer, f'{label}_volume_by_domain'), index=False)
            asppn_sheets += 2
            if vol.ndim == 3:
                # Production projection: connected-area weighted. Z-max remains
                # an explicit diagnostic sheet, not the primary map.
                p2d_zmax = voxel_pipeline.project_to_2d(
                    vol, method='valid_zmax', voxel_meta=meta)
                p2d_valid_max = p2d_zmax
                component_details = voxel_pipeline.project_to_2d(
                    vol, method='component_constrained_max', voxel_meta=meta,
                    return_details=True)
                p2d_component = component_details['constrained_max']
                p2d_weighted = voxel_pipeline.project_to_2d(
                    vol, method='connected_area_weighted', voxel_meta=meta)
                p2d_mean = voxel_pipeline.project_to_2d(
                    vol, method='valid_zmean', voxel_meta=meta)
            else:
                p2d_zmax = p2d_component = p2d_valid_max = p2d_weighted = p2d_mean = vol
                component_details = None
            xc = meta.get('x_coords', np.arange(p2d_weighted.shape[1]))
            yc = meta.get('y_coords', np.arange(p2d_weighted.shape[0]))
            _grid_to_dataframe(p2d_zmax, xc, yc, 'prospect_valid_zmax').to_excel(
                writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_zmax'), index=False)
            _grid_to_dataframe(p2d_component, xc, yc, 'prospect_component_constrained_max').to_excel(
                writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_compmax'), index=False)
            _grid_to_dataframe(p2d_valid_max, xc, yc, 'prospect_valid_max').to_excel(
                writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_validmax'), index=False)
            _grid_to_dataframe(p2d_weighted, xc, yc, 'prospect_connected_area_weighted').to_excel(
                writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_weighted'), index=False)
            _grid_to_dataframe(p2d_mean, xc, yc, 'prospect_valid_zmean').to_excel(
                writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_zmean'), index=False)
            if component_details is not None:
                _grid_to_dataframe(component_details['source_component_id'], xc, yc, 'source_component_id').to_excel(
                    writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_compid'), index=False)
                _grid_to_dataframe(component_details['peak_depth_m'], xc, yc, 'peak_depth_m').to_excel(
                    writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_peakz'), index=False)
                component_details['component_table'].to_excel(
                    writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_comptbl'), index=False)
            asppn_sheets += 5 + (3 if component_details is not None else 0)
            try:
                from ACAWLR.voxel_prediction import (
                    PRIMARY_ENVELOPE_THRESHOLD, compute_prospect_2d_range_stats)
                p2d_stats = compute_prospect_2d_range_stats(
                    p2d_weighted, voxel_meta=meta, area_label=label,
                    threshold=PRIMARY_ENVELOPE_THRESHOLD, map_source='excel_asppn_weighted')
                p2d_stats.to_excel(
                    writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_2d_gte050'), index=False)
                asppn_sheets += 1
            except Exception as e:
                print(f"    {label} ASPNN 2D≥0.50范围导出失败: {e}")

            # ASPNN 预测矿体整体范围 + 垂向深度间断
            # 与 voxel_prediction.generate_all_figures() 的 CSV 输出使用同一提取函数。
            try:
                from ACAWLR.voxel_prediction import (
                    ENVELOPE_THRESHOLDS,
                    PRIMARY_ENVELOPE_THRESHOLD,
                    extract_asppn_orebody_range_and_depth_gaps,
                    compute_orebody_occupancy_stats,
                )
                range_df, gap_df = extract_asppn_orebody_range_and_depth_gaps(
                    prospect_volume=None,
                    voxel_meta=meta,
                    area_label=label,
                    raw_volume=volume,
                    threshold=PRIMARY_ENVELOPE_THRESHOLD,
                    min_ore_voxels_per_slice=1,
                    min_gap_slices=1)
                range_df.to_excel(
                    writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_range'), index=False)
                # 即使没有间断也写空表头，表示已完成间断检查。
                gap_df.to_excel(
                    writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_depth_gaps'), index=False)
                occ_df = compute_orebody_occupancy_stats(
                    volume, voxel_meta=meta, area_label=label,
                    thresholds=ENVELOPE_THRESHOLDS)
                occ_df.to_excel(
                    writer, sheet_name=_safe_sheet_name(writer, f'{label}_asppn_occupancy'), index=False)
                asppn_sheets += 3
            except Exception as e:
                print(f"    {label} ASPNN矿体范围/深度间断导出失败: {e}")
    print(f"  [5/9] ASPNN投影/范围/深度间断: {asppn_sheets} 个 sheet")

    # ── Sheet 5: 评价指标汇总 ──
    metrics_rows = []
    for area_key, result in all_area_results.items():
        metric = result.get('metrics')
        split = result.get('evaluation_split') or ('test' if result.get('test_available') else None)
        if metric is None:
            metric = result.get('validation_metrics')
            split = 'validation'
        if metric is not None:
            row = _metric_export_row(str(area_key), metric, split,
                                     formal=bool(split == 'test' and result.get('test_available')
                                                 and result.get('test_metric_role', 'formal') == 'formal'))
            row['component'] = 'tabular'
            audit = result.get('preprocessing_audit') or {}
            row['prior_mode'] = audit.get('prior_mode')
            row['evaluation_role'] = result.get('evaluation_role')
            row['sheet7_available_fraction'] = (result.get('plane_prior_audit') or {}).get(
                'sheet7_available_fraction')
            row['dropped_constant_features'] = ','.join(audit.get('dropped_constant_features', []))
            comparison = result.get('sheet7_comparison_audit') or {}
            row['extrapolated_voxel_fraction'] = comparison.get('extrapolated_voxel_fraction')
            row['Sheet7_Pearson_common'] = (comparison.get('full_common_domain') or {}).get('pearson')
            conservation = next((value for key, value in
                                 getattr(voxel_pipeline, 'area_results', {}).items()
                                 if str(key) == str(area_key)), {})
            trainer = conservation.get('trainer')
            total_grid = getattr(trainer, '_cons_T_grid', None)
            thickness_grids = getattr(trainer, '_cons_t_grids', None)
            if total_grid is not None and thickness_grids:
                total = np.asarray(total_grid).squeeze()
                summed = sum(np.asarray(value).squeeze() for value in thickness_grids.values())
                valid = np.isfinite(total) & (total > 0.1)
                row['conservation_MAE_m'] = (float(np.abs(summed[valid] - total[valid]).mean())
                                              if valid.any() else np.nan)
            metrics_rows.append(row)

    if voxel_pipeline is not None:
        for area_key, result in voxel_pipeline.area_results.items():
            metric = result.get('test_metrics')
            if metric is None:
                metric = (result.get('metrics_by_split') or {}).get('test')
            split = 'test' if metric is not None else result.get('metrics_split', 'train')
            if metric is None:
                metric = result.get('metrics')
            if metric is not None:
                formal = bool(split == 'test' and result.get('test_available')
                              and result.get('model_selection_validated') is not False
                              and result.get('checkpoint_status') != 'last_epoch_diagnostic'
                              and result.get('test_metric_role') == 'formal'
                              and (result.get('test_support') is None
                                   or (result.get('test_support') or {}).get('ok', False)))
                row = _metric_export_row(f'voxel_{area_key}', metric, split, formal)
                row.update({
                    'component': 'voxel',
                    'checkpoint_status': result.get('checkpoint_status'),
                    'checkpoint_epoch': result.get('checkpoint_epoch'),
                    'model_selection_validated': result.get('model_selection_validated'),
                    'checkpoint_selection_metric': result.get('checkpoint_selection_metric'),
                    'checkpoint_selection_fallback_reason': result.get(
                        'checkpoint_selection_fallback_reason'),
                    'test_metric_role': result.get('test_metric_role'),
                })
                metrics_rows.append(row)

    if metrics_rows:
        pd.DataFrame(metrics_rows).to_excel(writer, sheet_name='评价指标汇总', index=False)
        print(f"  [6/9] 评价指标: {len(metrics_rows)} 行")

    # ── Sheet 6: 守恒诊断 ──
    cons_rows = []
    if voxel_pipeline is not None:
        for area_key, vr in voxel_pipeline.area_results.items():
            trainer = vr.get('trainer')
            if trainer and hasattr(trainer, '_cons_T_grid') and trainer._cons_T_grid is not None:
                T_arr = np.asarray(trainer._cons_T_grid).squeeze()
                cons_rows.append({
                    'area': str(area_key),
                    'T_mean_m': float(T_arr.mean()),
                    'T_max_m': float(T_arr.max()),
                    'T_min_m': float(T_arr.min()),
                })
                for lk in LITH_KEYS:
                    if lk in trainer._cons_t_grids:
                        t_arr = np.asarray(trainer._cons_t_grids[lk]).squeeze()
                        cons_rows[-1][f'{lk}_mean_m'] = float(t_arr.mean())
                        cons_rows[-1][f'{lk}_max_m'] = float(t_arr.max())
                # 加和验证
                t_sum = np.zeros_like(T_arr)
                for lk in LITH_KEYS:
                    if lk in trainer._cons_t_grids:
                        t_sum += np.asarray(trainer._cons_t_grids[lk]).squeeze()
                cons_rows[-1]['sum_deviation_max_m'] = float(np.abs(t_sum - T_arr).max())
    if cons_rows:
        pd.DataFrame(cons_rows).to_excel(writer, sheet_name='守恒诊断', index=False)
        print(f"  [7/9] 守恒诊断: {len(cons_rows)} 行")

    # ── 品位数据、预测体和概率组件 ──
    grade_data = split_info.get('grade_data') if split_info else None
    if grade_data is not None:
        vertices = grade_data['vertices'].drop(columns=[], errors='ignore').copy()
        intersections = grade_data['intersections'].copy()
        _write_df_sheet(writer, vertices, '品位Block顶点QC')
        _write_df_sheet(writer, intersections, '钻孔矿体品位长表')
        crosswalk = grade_data.get('orebody_interval_crosswalk')
        if crosswalk is not None:
            _write_df_sheet(writer, crosswalk, 'OBS_crosswalk')
            try:
                from ACAWLR.orebody_continuity import summarize_orebody_crosswalk
                _write_df_sheet(
                    writer, summarize_orebody_crosswalk(crosswalk), 'OBS_id_summary')
            except Exception as exc:
                print(f"  观测矿体Crosswalk汇总失败: {exc}")
        for key, sheet_name in (
            ('orebody_support_report', 'OBS_support'),
            ('orebody_layer_summary', 'OBS_layer_summary'),
            ('orebody_layer_vertices', 'OBS_layer_vertex'),
            ('orebody_layer_faces', 'OBS_layer_face'),
        ):
            table = grade_data.get(key)
            if table is not None:
                _write_df_sheet(writer, table, sheet_name)
        _write_df_sheet(writer, pd.DataFrame([
            {'metric': key, 'value': value}
            for key, value in grade_data.get('diagnostics', {}).items()]), '品位QC汇总')
        _write_df_sheet(writer, pd.DataFrame(grade_data.get('sheet_inventory', {}).get(
            'sheets', [])), '品位工作表清单')
        _write_df_sheet(writer, grade_data.get('polygon_qc'), '品位边界QC')
        _write_df_sheet(writer, grade_data.get('support_summary'), '观测矿体支持')
        selected_product = grade_data.get('target_orebody_product')
        if selected_product:
            validation = selected_product.get('validation') or {}
            _write_df_sheet(writer, pd.DataFrame([{
                'observed_orebody_key': selected_product.get('observed_orebody_key'),
                'status': selected_product.get('status'),
                'boundary_status': selected_product.get('boundary_status'),
                **(validation.get('metrics') or {}),
            }]), '目标矿体品位验证')
            if validation.get('predictions') is not None:
                _write_df_sheet(writer, validation['predictions'], '目标矿体LOHO明细')
            field = selected_product.get('grade_field')
            if field is not None:
                z, y, x = np.meshgrid(field['z_coords'], field['y_coords'],
                                       field['x_coords'], indexing='ij')
                _write_df_sheet(writer, pd.DataFrame({
                    'x_m': x.ravel(), 'y_m': y.ravel(), 'z_absolute_m': z.ravel(),
                    'grade_estimate': field['grade_estimate'].ravel(),
                    'grade_std': field['grade_std'].ravel(),
                    'support_distance_m': field['support_distance_m'].ravel(),
                    'supported': field['supported_mask'].ravel(),
                    'inside_block_xy': np.broadcast_to(
                        np.asarray(field.get('block_xy_mask', np.ones(
                            (len(field['y_coords']), len(field['x_coords'])), dtype=bool)),
                                   dtype=bool)[None, :, :],
                        field['mask'].shape).ravel(),
                    'inside_orebody': field['mask'].ravel(),
                }), '目标矿体品位体')
    if voxel_pipeline is not None:
        component_rows = []
        manifest_rows = []
        grade_quantity_rows = []
        for area_key, result in voxel_pipeline.area_results.items():
            layer_graph = result.get('layer_connectivity') or {}
            for table_key, sheet_suffix in (
                ('component_summary', 'MP6_comp_summary'),
                ('layer_nodes', 'MP6_layer_node'),
                ('layer_edges', 'MP6_layer_edge'),
            ):
                table = layer_graph.get(table_key)
                if table is not None and len(table):
                    _write_df_sheet(writer, table,
                                    f'area{area_key}_{sheet_suffix}')
            relation = result.get('observed_component_relation')
            if relation is not None and len(relation):
                _write_df_sheet(writer, relation,
                                f'area{area_key}_OBS_MP_relation')
            if layer_graph:
                provenance = layer_graph.get('provenance', {})
                manifest_rows.append({
                    'artifact': f'area{area_key}_layer_connectivity',
                    **provenance,
                    'voxel_fingerprint': result.get('voxel_fingerprint'),
                })
            grade_result = result.get('grade_result') or {}
            interval_predictions = result.get('grade_interval_predictions')
            if interval_predictions is not None:
                _write_df_sheet(
                    writer, interval_predictions,
                    f'area{area_key}_Sheet1品位补全')
            meta = result.get('voxel_meta') or {}
            grade_evaluation = grade_result.get('independent_evaluation') or {}
            if grade_evaluation:
                rows = []
                for split_name, payload in grade_evaluation.items():
                    rows.append({
                        'area_id': area_key,
                        'grade_scope': (meta.get('grade') or {}).get('grade_scope'),
                        'evaluation_semantics': grade_result.get('evaluation_semantics'),
                        'supported': payload.get('supported', False),
                        'reason': payload.get('reason'),
                        **(payload.get('metrics') or {}),
                    })
                _write_df_sheet(writer, pd.DataFrame(rows),
                                f'area{area_key}_ASPNN品位独立验证')
            grade_quantity = result.get('grade_volume_quantity') or {}
            if grade_quantity:
                grade_quantity_rows.append({
                    'area_id': area_key,
                    **grade_quantity,
                })
            if not grade_result.get('supported'):
                continue
            envelopes = result.get('probability_envelopes')
            if envelopes:
                for threshold, payload in envelopes['components'].items():
                    for row in payload['summary']:
                        component_rows.append({'area': area_key, **row})
        if grade_quantity_rows:
            _write_df_sheet(
                writer, pd.DataFrame(grade_quantity_rows), '品位体积算量')
        if component_rows:
            envelope_df = pd.DataFrame(component_rows)
            envelope_df['entity_namespace'] = \
                'model_derived_observation_supported_envelope'
            envelope_df['connectivity'] = 26
            envelope_df['uses_targets'] = False
            envelope_df['uses_observed_support'] = True
            _write_df_sheet(writer, envelope_df, 'MD26_env_summary')
        if manifest_rows:
            _write_df_sheet(writer, pd.DataFrame(manifest_rows), 'ART_manifest')

    # ── Sheet 7: 铀矿接受量对比 ──
    if split_info and 'uranium_ref' in split_info:
        uref = split_info['uranium_ref']
        u_df = _grid_to_dataframe(uref['grid'], uref['grid_x'], uref['grid_y'], 'grid_code')
        u_df.to_excel(writer, sheet_name='铀矿接受量参考', index=False)
        print(f"  [8/9] 铀矿接受量: {len(u_df)} 行")

    # ── Sheet 8: 全局参数配置 ──
    config_rows = [
        {'parameter': 'version', 'value': 'v0.9.3'},
        {'parameter': 'n_lithologies', 'value': 3},
        {'parameter': 'lithology_keys', 'value': str(LITH_KEYS)},
        {'parameter': 'output_grids', 'value': 'All thickness grids as H×W XYZ tables'},
    ]
    voxel_decision_rows = []
    area_split_rows = []
    if voxel_pipeline is not None:
        for area_key, vr in voxel_pipeline.area_results.items():
            meta = vr.get('voxel_meta', {})
            decision = vr.get('voxel_decision') or meta.get('voxel_decision') or {}
            split_audit = vr.get('area_split_audit') or meta.get('area_split_audit')
            if split_audit:
                area_split_rows.append({
                    'area_id': area_key,
                    'n_area_holes': split_audit.get('n_area_holes'),
                    'n_train_holes': split_audit.get('n_train_holes'),
                    'n_validation_holes': split_audit.get('n_validation_holes'),
                    'n_test_holes': split_audit.get('n_test_holes'),
                    'n_split_holes': split_audit.get('n_split_holes'),
                    'support_warning': split_audit.get('support_warning'),
                    'split_complete': split_audit.get('split_complete'),
                    'conservation_eligible_holes': str(
                        split_audit.get('conservation_eligible_holes', {})),
                    'conservation_excluded_holes': str(
                        split_audit.get('conservation_excluded_holes', {})),
                })
            thickness_eval = meta.get('thickness_eval') or {}
            overlap_diag = thickness_eval.get('overlap_diagnostics') or {}
            config_rows.extend([
                {'parameter': f'voxel_{area_key}_thickness_schema_version',
                 'value': str(thickness_eval.get('schema_version', 'unknown'))},
                {'parameter': f'voxel_{area_key}_thickness_target_semantics',
                 'value': str(thickness_eval.get('target_semantics', 'unknown'))},
                {'parameter': f'voxel_{area_key}_thickness_aggregation_rule',
                 'value': str(thickness_eval.get('aggregation_rule', 'unknown'))},
                {'parameter': f'voxel_{area_key}_thickness_dz_m',
                 'value': str(thickness_eval.get('voxel_dz_m', meta.get('spacing', ['unknown'] * 3)[2]))},
                {'parameter': f'voxel_{area_key}_thin_layer_policy',
                 'value': str(decision.get('mineralized_thickness_constraints', {}))},
                {'parameter': f'voxel_{area_key}_interval_conservation_max_error_m',
                 'value': str(overlap_diag.get('interval_conservation_max_error_m', 'unknown'))},
                {'parameter': f'voxel_{area_key}_interval_conflict_count',
                 'value': str(overlap_diag.get('overlap_conflict_intervals', 'unknown'))},
            ])
            config_rows.extend([
                {'parameter': f'voxel_{area_key}_frozen_lithology_prior',
                 'value': str(vr.get('frozen_lithology_prior', False))},
                {'parameter': f'voxel_{area_key}_frozen_lithology_parameters',
                 'value': str(vr.get('frozen_lithology_parameter_names', []))},
                {'parameter': f'voxel_{area_key}_requested_spacing',
                 'value': str(decision.get('requested_voxel_size_m', 'unknown'))},
                {'parameter': f'voxel_{area_key}_effective_spacing',
                 'value': str(decision.get('effective_voxel_size_m', meta.get('spacing', 'unknown')))},
                {'parameter': f'voxel_{area_key}_policy',
                 'value': str(decision.get('policy', 'unknown'))},
                {'parameter': f'voxel_{area_key}_fingerprint',
                 'value': str(vr.get('voxel_fingerprint', meta.get('voxel_fingerprint', 'unknown')))},
            ])
            estimate = decision.get('effective_estimate', {})
            voxel_decision_rows.append({
                'area': area_key,
                'status': decision.get('status', 'skipped' if vr.get('skipped') else 'unknown'),
                'reason': decision.get('reason', vr.get('skip_reason', '')),
                'policy': decision.get('policy'),
                'requested_voxel_size_m': str(decision.get('requested_voxel_size_m')),
                'effective_voxel_size_m': str(decision.get('effective_voxel_size_m')),
                'raw_shape_zyx': str(estimate.get('raw_shape_zyx', meta.get('raw_shape'))),
                'padded_shape_zyx': str(estimate.get('padded_shape_zyx', meta.get('shape'))),
                'padded_voxels': estimate.get('padded_voxels'),
                'estimated_peak_mib': (estimate.get('estimated_peak_bytes', 0) / 1024**2
                                       if estimate else None),
                'bandwidth_m': str(decision.get('bandwidth_m', meta.get('bandwidth_m'))),
                'label_dilation_radius_m': str(decision.get('label_dilation_radius_m')),
                'voxel_fingerprint': vr.get('voxel_fingerprint', meta.get('voxel_fingerprint')),
                'nearest_hole_distance_p50_m': ((decision.get('quality_diagnostics') or {})
                                                .get('nearest_hole_distance_m') or {})
                                               .get('p50'),
                'nearest_hole_distance_min_m': ((decision.get('quality_diagnostics') or {})
                                                .get('nearest_hole_distance_m') or {})
                                               .get('min'),
                'voxel_xy_to_nn_median': (decision.get('quality_diagnostics') or {})
                                          .get('voxel_xy_to_nn_median'),
                'bandwidth_xy_to_nn_median': (decision.get('quality_diagnostics') or {})
                                              .get('bandwidth_xy_to_nn_median'),
                'mineralized_lt_dz_ratio': (decision.get('quality_diagnostics') or {})
                                           .get('mineralized_lt_dz_ratio'),
                'bandwidth_sigma_zyx': str((decision.get('quality_diagnostics') or {})
                                           .get('bandwidth_sigma_zyx')),
                'quality_warnings': str((decision.get('quality_diagnostics') or {}).get('warnings', [])),
            })
    pd.DataFrame(config_rows).to_excel(writer, sheet_name='参数配置', index=False)
    if area_split_rows:
        pd.DataFrame(area_split_rows).to_excel(
            writer, sheet_name='矿区钻孔划分审计', index=False)
    if voxel_decision_rows:
        pd.DataFrame(voxel_decision_rows).to_excel(
            writer, sheet_name='体素决策诊断', index=False)
    print(f"  [9/9] 参数配置: {len(config_rows)} 行")

    if owns_writer:
        writer.close()
    print(f"\n  全部数据导出完成 → {output_path}")
    return output_path


def export_all_to_excel(all_area_results, voxel_pipeline=None,
                        split_info=None, df_raw=None,
                        output_path='./figure/acawlr_all_data.xlsx'):
    writer = pd.ExcelWriter(output_path, engine='openpyxl')
    try:
        return _export_all_to_excel_impl(
            all_area_results=all_area_results,
            voxel_pipeline=voxel_pipeline,
            split_info=split_info,
            df_raw=df_raw,
            output_path=output_path,
            writer=writer,
        )
    finally:
        writer.close()


# ══════════════════════════════════════════════════════════════════════════════
# 快速入口
# ══════════════════════════════════════════════════════════════════════════════

def export_from_main(all_area_results, voxel_pipeline, split_info, df_raw):
    """从主流程调用的一键导出。"""
    out_dir = './figure'
    os.makedirs(out_dir, exist_ok=True)
    return export_all_to_excel(
        all_area_results=all_area_results,
        voxel_pipeline=voxel_pipeline,
        split_info=split_info,
        df_raw=df_raw,
        output_path=os.path.join(out_dir, 'acawlr_all_data.xlsx'),
    )
