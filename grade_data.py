#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Grade data loading, QC, and spatial supervision helpers."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ACAWLR.hole_ids import normalize_hole_id

GRADE_SCHEMA_VERSION = 1
GRADE_HIGH_CUTOFF_PCT = 0.01
GRADE_UNIT = 'percent_raw'
# Each pair is area-local: block vertices define the XY boundary and the
# corresponding drillhole sheet supplies vertical grade intervals.  Never
# combine sheets across pairs because orebody numbers are area-local.
GRADE_AREA_SHEETS = {1: ('Sheet2', 'Sheet10'), 2: ('Sheet3', 'Sheet11')}

BLOCK_VERTEX_REQUIRED_COLUMNS = frozenset({'block', 'position_x', 'position_y', 'grade', 'mine'})


def inspect_grade_workbook(workbook_path):
    """Inspect the grade workbook contract without mutating the source file.

    The returned inventory is deliberately serializable and is included in the
    grade fingerprint/report.  A missing required sheet is reported here so a
    caller can distinguish a workbook contract failure from a model failure.
    """
    workbook_path = str(Path(workbook_path))
    excel = pd.ExcelFile(workbook_path)
    inventory = []
    missing = []
    for area_id, (block_sheet, drillhole_sheet) in sorted(GRADE_AREA_SHEETS.items()):
        for sheet_name, role in ((block_sheet, 'block_vertices'),
                                 (drillhole_sheet, 'drillhole_intervals')):
            if sheet_name not in excel.sheet_names:
                missing.append(sheet_name)
                inventory.append({'area_id': int(area_id), 'sheet': sheet_name,
                                  'role': role, 'present': False,
                                  'rows': 0, 'columns': [], 'missing_columns': []})
                continue
            frame = pd.read_excel(workbook_path, sheet_name=sheet_name)
            if role == 'block_vertices':
                required = sorted(BLOCK_VERTEX_REQUIRED_COLUMNS)
            else:
                # Source workbooks may contain a mojibake header for the hole
                # column.  The loader intentionally treats the first column as
                # the hole identifier, so validate its presence rather than a
                # locale-specific header spelling.
                required = []
                triplet_ids = sorted({int(match.group(1))
                                      for column in frame.columns
                                      if (match := re.fullmatch(
                                          r'grade_(\d+)', str(column)))})
                if not triplet_ids:
                    required.append('__at_least_one_grade_triplet__')
                required.extend([f'{prefix}_{number}'
                                 for number in triplet_ids
                                 for prefix in ('thickness', 'grade', 'z')])
            inventory.append({
                'area_id': int(area_id), 'sheet': sheet_name, 'role': role,
                'present': True, 'rows': int(len(frame)),
                'columns': [str(column) for column in frame.columns],
                'missing_columns': [column for column in required
                                    if column not in frame.columns],
                'nonempty_rows': int(frame.notna().any(axis=1).sum()),
            })
    return {
        'path': workbook_path,
        'sheet_names': [str(name) for name in excel.sheet_names],
        'required_pairs': {str(area): {'block': pair[0], 'drillhole': pair[1]}
                           for area, pair in GRADE_AREA_SHEETS.items()},
        'sheets': inventory,
        'missing_sheets': sorted(set(missing)),
        'contract_valid': not missing and not any(
            item['missing_columns'] for item in inventory),
    }

# Corrections with a unique, auditable magnitude interpretation.
_KNOWN_VALUE_CORRECTIONS = {
    ('Sheet10', 'z_2', 336922.0): 336.922,
}


def classify_grade(grade):
    value = np.asarray(grade, dtype=np.float64)
    result = np.full(value.shape, 'unknown', dtype=object)
    result[np.isfinite(value) & (value < GRADE_HIGH_CUTOFF_PCT)] = 'low'
    result[np.isfinite(value) & (value >= GRADE_HIGH_CUTOFF_PCT)] = 'high'
    return result.item() if result.ndim == 0 else result


def _content_fingerprint(frames, diagnostics):
    payload = {'schema_version': GRADE_SCHEMA_VERSION, 'diagnostics': diagnostics}
    for name, frame in sorted(frames.items()):
        canonical = frame.copy()
        canonical = canonical.reindex(sorted(canonical.columns), axis=1)
        payload[name] = hashlib.sha256(
            pd.util.hash_pandas_object(canonical, index=False)
            .to_numpy(np.uint64).tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, default=str,
        separators=(',', ':')).encode('utf-8')).hexdigest()


def _load_block_vertices(path, sheet_name, area_id):
    raw = pd.read_excel(path, sheet_name=sheet_name)
    missing = BLOCK_VERTEX_REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f'{sheet_name} 缺少列: {sorted(missing)}')
    frame = raw[list(BLOCK_VERTEX_REQUIRED_COLUMNS)].copy()
    frame['source_sheet'] = sheet_name
    frame['source_row'] = np.arange(2, len(frame) + 2)
    frame['area_id'] = int(area_id)
    frame['orebody_id'] = pd.to_numeric(frame['mine'], errors='coerce').astype('Int64')
    frame['block_id'] = pd.to_numeric(frame['block'], errors='coerce').astype('Int64')
    frame['grade_pct'] = pd.to_numeric(frame['grade'], errors='coerce')
    frame['x_raw'] = pd.to_numeric(frame['position_x'], errors='coerce')
    frame['y_raw'] = pd.to_numeric(frame['position_y'], errors='coerce')
    frame['x_clean'] = frame['x_raw']
    frame['y_clean'] = frame['y_raw']
    frame['vertex_order'] = frame.groupby(
        ['orebody_id', 'block_id'], dropna=False).cumcount()
    frame['qc_status'] = 'valid'
    frame['qc_flags'] = ''

    def _append_flag(mask, flag):
        mask = pd.Series(mask, index=frame.index).fillna(False).astype(bool)
        frame.loc[mask, 'qc_status'] = 'quarantined'
        frame.loc[mask, 'qc_flags'] = frame.loc[mask, 'qc_flags'].map(
            lambda value: ';'.join(filter(None, [str(value), flag])))

    # Coordinates outside the area-scale UTM envelope cannot be uniquely
    # repaired.  Keep raw values for audit and quarantine the vertex.
    coord_bad = (~frame['x_clean'].between(650_000, 750_000) |
                 ~frame['y_clean'].between(4_600_000, 4_750_000))
    _append_flag(coord_bad, 'coordinate_magnitude_outlier')
    _append_flag(frame['orebody_id'].isna(), 'missing_orebody_id')
    _append_flag(frame['block_id'].isna(), 'missing_block_id')
    _append_flag(~np.isfinite(frame['grade_pct']), 'missing_or_non_numeric_grade')
    _append_flag(frame['grade_pct'] < 0, 'negative_grade')

    # A block with conflicting grade becomes stable grade-specific subblocks.
    grade_rank = frame.groupby(
        ['orebody_id', 'block_id'], dropna=False)['grade_pct'].transform(
            lambda values: pd.factorize(values, sort=True)[0] + 1)
    frame['subblock_id'] = frame['block_id'].astype(str)
    conflict_groups = frame.groupby(
        ['orebody_id', 'block_id'], dropna=False)['grade_pct'].transform('nunique') > 1
    frame.loc[conflict_groups, 'subblock_id'] = (
        frame.loc[conflict_groups, 'block_id'].astype(str) + '_g' +
        grade_rank.loc[conflict_groups].astype(str))
    frame.loc[conflict_groups & frame['qc_status'].eq('valid'), 'qc_flags'] = \
        'block_split_by_conflicting_grade'

    columns = [
        'area_id', 'orebody_id', 'block_id', 'subblock_id', 'vertex_order',
        'grade_pct', 'x_raw', 'y_raw', 'x_clean', 'y_clean', 'qc_status',
        'qc_flags', 'source_sheet', 'source_row',
    ]
    return frame[columns]


def _collar_table(collar_df):
    if 'mining_area' not in collar_df.columns:
        raise ValueError(
            'grade loader requires mining_area in Sheet1 to resolve area-qualified hole IDs')
    group_cols = ['mining_area', 'hole_id']
    aggregations = {'x': 'median', 'y': 'median', 'elevation': 'median'}
    collar = collar_df.groupby(group_cols, as_index=False).agg(aggregations)
    collar['hole_id_norm'] = collar['hole_id'].map(normalize_hole_id)
    collar = collar.rename(columns={'mining_area': 'area_id', 'elevation': 'collar_elevation_m'})
    depth_from = 'depth_from' if 'depth_from' in collar_df.columns else 'seg_from'
    depth_to = 'depth_to' if 'depth_to' in collar_df.columns else 'seg_to'
    depths = collar_df.groupby(group_cols).agg(
        logged_depth_min_m=(depth_from, 'min'), logged_depth_max_m=(depth_to, 'max')).reset_index()
    depths = depths.rename(columns={'mining_area': 'area_id'})
    return collar.merge(depths, on=[c for c in ('area_id', 'hole_id') if c in collar.columns], how='left')


def _load_drillhole_grade(path, sheet_name, area_id, collar_df):
    raw = pd.read_excel(path, sheet_name=sheet_name)
    if raw.empty:
        return pd.DataFrame()
    hole_column = raw.columns[0]
    triplet_ids = sorted({int(match.group(1)) for col in raw.columns
                          if (match := re.fullmatch(r'grade_(\d+)', str(col)))})
    records = []
    for source_idx, row in raw.iterrows():
        hole_raw = row[hole_column]
        for orebody_id in triplet_ids:
            values = {}
            corrections = []
            for prefix in ('thickness', 'grade', 'z'):
                column = f'{prefix}_{orebody_id}'
                value = pd.to_numeric(pd.Series([row.get(column)]), errors='coerce').iloc[0]
                corrected = _KNOWN_VALUE_CORRECTIONS.get((sheet_name, column, value))
                if corrected is not None:
                    corrections.append(f'{column}:{value}->{corrected}')
                    value = corrected
                elif (sheet_name, column, value) == ('Sheet10', 'z_2', 336.922):
                    # The source may already contain the canonical value after
                    # a prior audited repair.  Keep provenance stable so both
                    # raw and already-normalized workbooks have the same audit.
                    corrections.append(f'{column}:336922.0->{value} (already_normalized)')
                values[prefix] = value
            if all(pd.isna(values[key]) for key in values):
                continue
            flags = []
            if any(pd.isna(values[key]) for key in values):
                flags.append('incomplete_triplet')
            if pd.notna(values['thickness']) and values['thickness'] <= 0:
                flags.append('nonpositive_thickness')
            if pd.notna(values['grade']) and values['grade'] < 0:
                flags.append('negative_grade')
            records.append({
                'area_id': int(area_id), 'hole_id_raw': hole_raw,
                'hole_id_norm': normalize_hole_id(hole_raw),
                'orebody_id': int(orebody_id),
                'thickness_m': values['thickness'], 'grade_pct': values['grade'],
                'top_z_m': values['z'],
                'bottom_z_m': (values['z'] - values['thickness']
                               if pd.notna(values['z']) and pd.notna(values['thickness']) else np.nan),
                'grade_class': classify_grade(values['grade']),
                'qc_status': 'quarantined' if flags else 'valid',
                'qc_flags': ';'.join(filter(None, [*flags,
                    'known_value_correction' if corrections else ''])),
                'corrections': ';'.join(corrections),
                'source_sheet': sheet_name, 'source_row': int(source_idx + 2),
            })
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    collar = _collar_table(collar_df)
    frame = frame.merge(collar, on=['area_id', 'hole_id_norm'], how='left', suffixes=('', '_collar'))
    unmatched = frame['x'].isna()
    frame.loc[unmatched, 'qc_status'] = 'quarantined'
    frame.loc[unmatched, 'qc_flags'] = frame.loc[unmatched, 'qc_flags'].map(
        lambda value: ';'.join(filter(None, [value, 'unmatched_hole'])))
    if 'collar_elevation_m' in frame.columns:
        frame['top_depth_m'] = frame['collar_elevation_m'] - frame['top_z_m']
        frame['bottom_depth_m'] = frame['collar_elevation_m'] - frame['bottom_z_m']
        outside = (frame['top_depth_m'] < frame['logged_depth_min_m'] - 1.0) | (
            frame['bottom_depth_m'] > frame['logged_depth_max_m'] + 1.0)
        frame.loc[outside.fillna(False), 'qc_status'] = 'quarantined'
        frame.loc[outside.fillna(False), 'qc_flags'] = frame.loc[
            outside.fillna(False), 'qc_flags'].map(
                lambda value: ';'.join(filter(None, [value, 'interval_outside_logged_depth'])))
    return frame


def build_grade_polygons(vertices, *, return_qc=False):
    """Build only complete, valid block polygons.

    A quarantined vertex invalidates its whole block/subblock.  Constructing a
    ring from the remaining vertices would silently change an authoritative
    boundary, so incomplete groups are returned in ``polygon_qc`` instead.
    ``return_qc=False`` preserves the historical list-only API.
    """
    from matplotlib.path import Path as MplPath

    polygons = []
    polygon_qc = []
    group_columns = ['area_id', 'orebody_id', 'block_id', 'subblock_id', 'grade_pct']
    for keys, group in vertices.groupby(group_columns, sort=True, dropna=False):
        key_record = dict(zip(group_columns, keys))
        invalid_rows = group[group['qc_status'].astype(str).ne('valid')]
        invalid_flags = sorted({flag for value in invalid_rows['qc_flags'].fillna('')
                                for flag in str(value).split(';') if flag})
        if len(invalid_rows):
            polygon_qc.append({
                **key_record, 'status': 'partial_boundary',
                'n_vertices': int(len(group)),
                'n_valid_vertices': int(len(group) - len(invalid_rows)),
                'qc_flags': ';'.join(invalid_flags) or 'quarantined_vertex',
            })
            continue
        coords = group.sort_values('vertex_order')[['x_clean', 'y_clean']].to_numpy(float)
        geometry_ok = (len(coords) >= 3 and
                       np.unique(coords, axis=0).shape[0] >= 3 and
                       np.isfinite(coords).all() and
                       np.isfinite(float(key_record['grade_pct'])))
        if not geometry_ok:
            polygon_qc.append({
                **key_record, 'status': 'invalid_geometry',
                'n_vertices': int(len(group)),
                'n_valid_vertices': int(len(group)),
                'qc_flags': 'fewer_than_three_unique_finite_vertices',
            })
            continue
        polygons.append({
            'area_id': int(key_record['area_id']),
            'orebody_id': int(key_record['orebody_id']),
            'block_id': int(key_record['block_id']),
            'subblock_id': str(key_record['subblock_id']),
            'grade_pct': float(key_record['grade_pct']),
            'vertices': coords,
            'path': MplPath(np.vstack([coords, coords[0]]), closed=True),
        })
    if return_qc:
        return polygons, pd.DataFrame(polygon_qc)
    return polygons


def rasterize_grade_intersections(intersections, voxel_meta, pad_to_shape=None):
    """Rasterize valid top-down drillhole grade intervals by vertical overlap."""
    shape = tuple(voxel_meta['raw_shape'])
    nz, ny, nx = shape
    ox, oy, oz = map(float, voxel_meta['origin'])
    dx, dy, dz = map(float, voxel_meta['spacing'])
    grade_sum = np.zeros(shape, dtype=np.float64)
    support = np.zeros(shape, dtype=np.float64)
    count = np.zeros(shape, dtype=np.int16)
    if intersections is None or len(intersections) == 0 or 'qc_status' not in intersections.columns:
        valid = pd.DataFrame(columns=['x', 'y', 'top_z_m', 'bottom_z_m', 'grade_pct'])
    else:
        valid = intersections[intersections['qc_status'] == 'valid']
    for _, row in valid.iterrows():
        if not all(np.isfinite(row.get(key, np.nan))
                   for key in ('x', 'y', 'top_z_m', 'bottom_z_m', 'grade_pct')):
            continue
        ix = int(np.floor((float(row['x']) - ox) / dx))
        iy = int(np.floor((float(row['y']) - oy) / dy))
        if not (0 <= ix < nx and 0 <= iy < ny):
            continue
        top = max(float(row['top_z_m']), float(row['bottom_z_m']))
        bottom = min(float(row['top_z_m']), float(row['bottom_z_m']))
        iz0 = max(0, int(np.floor((bottom - oz) / dz)))
        iz1 = min(nz - 1, int(np.floor((top - oz) / dz)))
        for iz in range(iz0, iz1 + 1):
            cell_bottom = oz + iz * dz
            cell_top = cell_bottom + dz
            overlap = max(0.0, min(top, cell_top) - max(bottom, cell_bottom))
            if overlap <= 0:
                continue
            grade_sum[iz, iy, ix] += float(row['grade_pct']) * overlap
            support[iz, iy, ix] += overlap
            count[iz, iy, ix] += 1
    target = np.divide(grade_sum, support, out=np.zeros_like(grade_sum), where=support > 0)
    observed = support > 0
    if pad_to_shape is None:
        pad_to_shape = tuple(voxel_meta.get('shape', shape))
    pads = tuple(max(0, int(pad_to_shape[i]) - shape[i]) for i in range(3))
    pad_spec = tuple((0, value) for value in pads)
    return {
        'grade_target_grid': np.pad(target.astype(np.float32), pad_spec),
        'grade_observed_mask': np.pad(observed, pad_spec),
        'grade_support_weight': np.pad(support.astype(np.float32), pad_spec),
        'grade_observation_count': np.pad(count, pad_spec),
    }


def build_oof_grade_prior(intersections, voxel_meta,
                          bandwidth_xy_m=250.0, bandwidth_z_m=45.0):
    """Cross-fit prior values at observed voxels by excluding their own hole."""
    full = build_grade_prior(
        intersections, voxel_meta, bandwidth_xy_m=bandwidth_xy_m,
        bandwidth_z_m=bandwidth_z_m)
    if intersections is None or len(intersections) == 0 or 'qc_status' not in intersections.columns:
        full['prior_mode'] = 'empty'
        return full
    valid = intersections[intersections['qc_status'] == 'valid']
    holes = sorted(set(zip(valid['area_id'].astype(int),
                           valid['hole_id_norm'].astype(str))), key=str)
    for hole_key in holes:
        hole_rows = valid[(valid['area_id'].astype(int) == hole_key[0]) &
                          (valid['hole_id_norm'].astype(str) == hole_key[1])]
        hole_raster = rasterize_grade_intersections(hole_rows, voxel_meta)
        hole_mask = hole_raster['grade_observed_mask']
        excluded = build_grade_prior(
            valid, voxel_meta, exclude_hole_keys={hole_key},
            bandwidth_xy_m=bandwidth_xy_m,
            bandwidth_z_m=bandwidth_z_m)
        for field in ('grade_prior', 'grade_prior_support', 'grade_prior_distance_m'):
            full[field][hole_mask] = excluded[field][hole_mask]
    full['source_holes'] = holes
    full['prior_mode'] = 'cross_fitted_at_observed_voxels'
    return full


def sample_grade_for_intervals(interval_df, grade_result, voxel_meta,
                               observed_intersections=None,
                               target_column='target'):
    """Attach predicted grade and provenance to Sheet1 mineralized intervals."""
    if not grade_result or not grade_result.get('supported', False):
        output = interval_df.copy()
        for column in ('predicted_grade_pct', 'predicted_grade_std_pct',
                       'predicted_grade_ci95_low_pct', 'predicted_grade_ci95_high_pct'):
            output[column] = np.nan
        output['grade_source'] = 'unsupported_no_grade_training_data'
        return output
    output = interval_df.copy()
    mu = np.asarray(grade_result['conditional_grade_pct'])
    std = np.asarray(grade_result['grade_std_pct'])
    ox, oy, oz = map(float, voxel_meta['origin'])
    dx, dy, dz = map(float, voxel_meta['spacing'])
    z_top_col = ('z_top_absolute' if 'z_top_absolute' in output.columns else None)
    z_bottom_col = ('z_bottom_absolute' if 'z_bottom_absolute' in output.columns else None)
    if z_top_col is None and 'elevation' in output.columns:
        output['_grade_top_z'] = output['elevation'] - output['depth_from']
        output['_grade_bottom_z'] = output['elevation'] - output['depth_to']
        z_top_col, z_bottom_col = '_grade_top_z', '_grade_bottom_z'
    grades, sigmas = [], []
    for _, row in output.iterrows():
        if target_column in output.columns and not float(row.get(target_column, 0)) > 0:
            grades.append(np.nan); sigmas.append(np.nan); continue
        ix = int(np.floor((float(row['x']) - ox) / dx))
        iy = int(np.floor((float(row['y']) - oy) / dy))
        top = max(float(row[z_top_col]), float(row[z_bottom_col]))
        bottom = min(float(row[z_top_col]), float(row[z_bottom_col]))
        iz0 = max(0, int(np.floor((bottom - oz) / dz)))
        iz1 = min(mu.shape[0] - 1, int(np.floor((top - oz) / dz)))
        if not (0 <= ix < mu.shape[2] and 0 <= iy < mu.shape[1] and iz0 <= iz1):
            grades.append(np.nan); sigmas.append(np.nan); continue
        values = mu[iz0:iz1+1, iy, ix]
        errors = std[iz0:iz1+1, iy, ix]
        grades.append(float(np.nanmean(values)) if np.isfinite(values).any() else np.nan)
        sigmas.append(float(np.sqrt(np.nanmean(errors**2))) if np.isfinite(errors).any() else np.nan)
    output['predicted_grade_pct'] = grades
    output['predicted_grade_std_pct'] = sigmas
    output['predicted_grade_ci95_low_pct'] = np.maximum(
        output['predicted_grade_pct'] - 1.96 * output['predicted_grade_std_pct'], 0)
    output['predicted_grade_ci95_high_pct'] = (
        output['predicted_grade_pct'] + 1.96 * output['predicted_grade_std_pct'])
    output['grade_source'] = np.where(
        output['predicted_grade_pct'].notna(),
        'model_imputed_on_observed_ore', 'not_mineralized_or_outside_grid')
    if observed_intersections is not None and len(observed_intersections):
        observed_keys = set(zip(
            observed_intersections['area_id'].astype(int),
            observed_intersections['hole_id_norm'].astype(str)))
        area = output.get('mining_area', pd.Series([None] * len(output), index=output.index))
        holes = output['hole_id'].map(normalize_hole_id)
        has_observed = [((int(a), h) in observed_keys) if pd.notna(a) else False
                        for a, h in zip(area, holes)]
        output.loc[has_observed, 'grade_source'] = 'observed_hole_grade_available'
    return output.drop(columns=['_grade_top_z', '_grade_bottom_z'], errors='ignore')


def build_grade_prior(intersections, voxel_meta, exclude_hole_keys=None,
                      bandwidth_xy_m=250.0, bandwidth_z_m=45.0):
    """Build an OOF grade prior and support-distance channels from training assays."""
    exclude = set(exclude_hole_keys or [])
    if intersections is None or len(intersections) == 0 or 'qc_status' not in intersections.columns:
        shape = tuple(voxel_meta.get('shape', voxel_meta['raw_shape']))
        return {
            'grade_prior': np.zeros(shape, dtype=np.float32),
            'grade_prior_support': np.zeros(shape, dtype=np.float32),
            'grade_prior_distance_m': np.full(shape, np.inf, dtype=np.float32),
            'source_holes': [],
        }
    valid = intersections[intersections['qc_status'] == 'valid'].copy()
    keys = list(zip(valid['area_id'].astype(int), valid['hole_id_norm'].astype(str)))
    keep = [key not in exclude for key in keys]
    valid = valid[keep]
    source_holes = [key for key, is_kept in zip(keys, keep) if is_kept]
    shape = tuple(voxel_meta.get('shape', voxel_meta['raw_shape']))
    nz, ny, nx = shape
    x_coords = np.asarray(voxel_meta['x_coords'])[:nx]
    y_coords = np.asarray(voxel_meta['y_coords'])[:ny]
    z_coords = np.asarray(voxel_meta['z_coords'])[:nz]
    prior = np.zeros(shape, dtype=np.float32)
    support = np.zeros(shape, dtype=np.float32)
    distance = np.full(shape, np.inf, dtype=np.float32)
    if valid.empty:
        return {'grade_prior': prior, 'grade_prior_support': support,
                'grade_prior_distance_m': distance, 'source_holes': []}
    centers_z = (valid['top_z_m'].to_numpy(float) +
                 valid['bottom_z_m'].to_numpy(float)) / 2.0
    points = np.column_stack([valid['x'], valid['y'], centers_z]).astype(float)
    grades = valid['grade_pct'].to_numpy(float)
    zz, yy, xx = np.meshgrid(z_coords, y_coords, x_coords, indexing='ij')
    weighted_sum = np.zeros(shape, dtype=np.float64)
    weight_sum = np.zeros(shape, dtype=np.float64)
    for point, grade in zip(points, grades):
        dxy2 = ((xx - point[0]) / bandwidth_xy_m) ** 2 + ((yy - point[1]) / bandwidth_xy_m) ** 2
        dz2 = ((zz - point[2]) / bandwidth_z_m) ** 2
        scaled = np.sqrt(dxy2 + dz2)
        weights = np.exp(-0.5 * (dxy2 + dz2))
        weighted_sum += weights * grade
        weight_sum += weights
        physical_distance = np.sqrt((xx-point[0])**2 + (yy-point[1])**2 + (zz-point[2])**2)
        distance = np.minimum(distance, physical_distance.astype(np.float32))
    prior = np.divide(weighted_sum, weight_sum, out=np.zeros_like(weighted_sum),
                      where=weight_sum > 1e-8).astype(np.float32)
    support = np.clip(weight_sum / max(weight_sum.max(), 1e-8), 0, 1).astype(np.float32)
    return {
        'grade_prior': prior, 'grade_prior_support': support,
        'grade_prior_distance_m': distance,
        'source_holes': sorted(set(source_holes), key=str),
    }


def rasterize_block_masks(polygons, voxel_meta, area_id):
    """Rasterize valid 2D block polygons to H×W weak-supervision masks."""
    x_coords = np.asarray(voxel_meta['x_coords'])
    y_coords = np.asarray(voxel_meta['y_coords'])
    yy, xx = np.meshgrid(y_coords, x_coords, indexing='ij')
    points = np.column_stack([xx.ravel(), yy.ravel()])
    records = []
    for polygon in polygons:
        if int(polygon['area_id']) != int(area_id):
            continue
        mask = polygon['path'].contains_points(points, radius=1e-9).reshape(len(y_coords), len(x_coords))
        if not mask.any():
            continue
        records.append({**{k: polygon[k] for k in (
            'area_id', 'orebody_id', 'block_id', 'subblock_id', 'grade_pct')},
            'mask': mask})
    return records


def load_grade_data(workbook_path, collar_df):
    """Load, normalize, and QC all paired grade sheets.

    Sheet pairs are loaded independently and identities remain area-qualified.
    The source workbook is never written to; all repairs and exclusions are
    represented in the returned provenance/QC tables.
    """
    workbook_path = str(Path(workbook_path))
    inventory = inspect_grade_workbook(workbook_path)
    if not inventory['contract_valid']:
        problems = [
            f"{item['sheet']}: missing={item['missing_columns']}"
            for item in inventory['sheets'] if item['missing_columns']]
        missing = inventory['missing_sheets']
        detail = '; '.join(filter(None, [
            f'missing sheets={missing}' if missing else '',
            '; '.join(problems),
        ]))
        raise ValueError(f'品位工作簿契约不完整: {detail}')

    vertices = pd.concat([
        _load_block_vertices(workbook_path, sheet, area)
        for area, (sheet, _) in GRADE_AREA_SHEETS.items()
    ], ignore_index=True)
    intersection_frames = [
        _load_drillhole_grade(workbook_path, sheet, area, collar_df)
        for area, (_, sheet) in GRADE_AREA_SHEETS.items()
    ]
    intersections = pd.concat(intersection_frames, ignore_index=True) \
        if intersection_frames else pd.DataFrame()
    if 'qc_status' not in intersections.columns:
        intersections = pd.DataFrame(columns=[
            'area_id', 'hole_id_raw', 'hole_id_norm', 'orebody_id',
            'thickness_m', 'grade_pct', 'top_z_m', 'bottom_z_m',
            'grade_class', 'qc_status', 'qc_flags', 'corrections',
            'source_sheet', 'source_row',
        ])

    polygons, polygon_qc = build_grade_polygons(vertices, return_qc=True)
    valid_intersections = intersections[
        intersections['qc_status'].astype(str).eq('valid')].copy()
    if len(valid_intersections):
        valid_intersections['observed_orebody_key'] = [
            f"A{int(area)}:O{int(orebody)}"
            for area, orebody in zip(
                valid_intersections['area_id'], valid_intersections['orebody_id'])]
        intersections.loc[valid_intersections.index, 'observed_orebody_key'] = \
            valid_intersections['observed_orebody_key']
    valid_vertices = vertices[vertices['qc_status'].astype(str).eq('valid')]
    block_ids = set(zip(
        valid_vertices['area_id'].astype(int),
        valid_vertices['orebody_id'].astype(int))) if len(valid_vertices) else set()
    interval_ids = set(zip(
        valid_intersections['area_id'].astype(int),
        valid_intersections['orebody_id'].astype(int))) \
        if len(valid_intersections) else set()
    complete_polygon_ids = set(zip(
        (int(p['area_id']) for p in polygons),
        (int(p['orebody_id']) for p in polygons)))
    vertex_group_counts = (vertices.groupby(
        ['area_id', 'orebody_id'], dropna=False)
        .size().rename('n_boundary_vertices'))
    polygon_qc_counts = (polygon_qc.groupby(
        ['area_id', 'orebody_id'], dropna=False).size().rename('n_partial_boundaries')
        if len(polygon_qc) else pd.Series(dtype='int64'))
    support_rows = []
    for (area, orebody), group in valid_intersections.groupby(
            ['area_id', 'orebody_id'], sort=True):
        key = (int(area), int(orebody))
        n_holes = int(group['hole_id_norm'].nunique())
        n_partial = int(polygon_qc_counts.get(key, 0))
        has_complete_boundary = key in complete_polygon_ids and n_partial == 0
        if not has_complete_boundary:
            support_level = 'partial_boundary' if key in complete_polygon_ids else 'unsupported'
        elif n_holes >= 5:
            support_level = 'supported'
        elif n_holes >= 3:
            support_level = 'minimal_support'
        else:
            support_level = 'unsupported'
        support_rows.append({
            'observed_orebody_key': f'A{int(area)}:O{int(orebody)}',
            'area_id': int(area), 'orebody_id': int(orebody),
            'n_valid_intersections': int(len(group)), 'n_holes': n_holes,
            'n_boundary_vertices': int(vertex_group_counts.get(key, 0)),
            'n_partial_boundaries': n_partial,
            'has_complete_polygon': key in complete_polygon_ids,
            'has_complete_boundary': has_complete_boundary,
            'support_level': support_level,
        })
    support_summary = pd.DataFrame(support_rows)
    diagnostics = {
        'schema_version': GRADE_SCHEMA_VERSION,
        'grade_unit': GRADE_UNIT,
        'high_grade_cutoff_pct': GRADE_HIGH_CUTOFF_PCT,
        'vertex_rows': int(len(vertices)),
        'valid_vertex_rows': int((vertices['qc_status'] == 'valid').sum()),
        'quarantined_vertex_rows': int((vertices['qc_status'] != 'valid').sum()),
        'valid_polygons': int(len(polygons)),
        'partial_or_invalid_polygons': int(len(polygon_qc)),
        'intersection_rows': int(len(intersections)),
        'valid_intersections': int((intersections['qc_status'] == 'valid').sum()),
        'quarantined_intersections': int((intersections['qc_status'] != 'valid').sum()),
        'matched_hole_ratio': float(intersections['x'].notna().mean()) if len(intersections) else 0.0,
        'orebody_identity_scope': 'within_area',
        'block_only_orebody_ids': sorted(block_ids - interval_ids),
        'interval_only_orebody_ids': sorted(interval_ids - block_ids),
        'orebody_id_sets_match': block_ids == interval_ids,
        'complete_polygon_orebody_ids': sorted(complete_polygon_ids),
        'block_polygons_are_authoritative_xy_boundaries': True,
    }
    frames = {'vertices': vertices, 'intersections': intersections,
              'polygon_qc': polygon_qc, 'support_summary': support_summary}
    fingerprint = _content_fingerprint(frames, diagnostics)
    return {
        'vertices': vertices,
        'polygons': polygons,
        'polygon_qc': polygon_qc,
        'intersections': intersections,
        'support_summary': support_summary,
        'sheet_inventory': inventory,
        'diagnostics': diagnostics,
        'grade_fingerprint': fingerprint,
        'schema_version': GRADE_SCHEMA_VERSION,
    }
