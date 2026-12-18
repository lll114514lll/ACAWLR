#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Sheet9 drillhole classification contract used only for visualization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ACAWLR.hole_ids import normalize_hole_id


CLASS_SHEET = 'Sheet9'
CLASS_NAME_COLUMN = '钻孔名'
CLASS_COLUMN = 'hole_class'
CLASS_ORDER = ('工业', '矿化', '异常', '无矿化', '未分类')
CLASS_LABELS = {
    '工业': '工业孔',
    '矿化': '矿化孔',
    '异常': '异常孔',
    '无矿化': '无矿孔',
    '未分类': '未分类',
}
CLASS_ALIASES = {
    '工业': '工业',
    '工业孔': '工业',
    '矿化': '矿化',
    '矿化孔': '矿化',
    '异常': '异常',
    '异常孔': '异常',
    '无矿化': '无矿化',
    '无矿': '无矿化',
    '无矿孔': '无矿化',
}


def normalize_hole_class(value):
    """Normalize accepted Sheet9 class aliases; preserve unknown text for QC."""
    if pd.isna(value):
        return ''
    text = str(value).strip()
    return CLASS_ALIASES.get(text, text)


def attach_hole_classes(points, classified_holes, area=None):
    """Attach display-only classes by normalized identity, preserving source coordinates."""
    result = points.copy()
    if classified_holes is None or classified_holes.empty or 'hole_id' not in result:
        return result
    lookup = classified_holes.copy()
    if area is not None and 'mining_area' in lookup:
        lookup = lookup[pd.to_numeric(lookup['mining_area'], errors='coerce').eq(float(area))]
    result['_class_hole_key'] = result['hole_id'].map(normalize_hole_id)
    lookup['_class_hole_key'] = lookup['hole_id'].map(normalize_hole_id)
    join_keys = ['_class_hole_key']
    if 'mining_area' in result and 'mining_area' in lookup:
        result['_class_area_key'] = pd.to_numeric(result['mining_area'], errors='coerce')
        lookup['_class_area_key'] = pd.to_numeric(lookup['mining_area'], errors='coerce')
        join_keys.append('_class_area_key')
    lookup['hole_class'] = lookup['hole_class'].map(normalize_hole_class)
    conflicts = lookup.groupby(join_keys)['hole_class'].nunique()
    if conflicts.gt(1).any():
        raise ValueError('Conflicting drillhole display classes after identity normalization')
    lookup = lookup[join_keys + ['hole_class']].drop_duplicates(join_keys)
    result = result.drop(columns=['hole_class'], errors='ignore').merge(
        lookup, on=join_keys, how='left', validate='many_to_one', sort=False)
    result['hole_class'] = result['hole_class'].where(
        result['hole_class'].isin(CLASS_ORDER), '未分类')
    return result.drop(columns=join_keys)


def build_classified_holes(source, classes, area_ids=(1, 2)):
    """Join source collars to Sheet9 and return one classified row per hole."""
    required_source = {'hole_id', 'x', 'y', 'mining_area'}
    missing_source = sorted(required_source - set(source.columns))
    if missing_source:
        raise ValueError(
            f'主表缺少钻孔绘图必需列: {missing_source}; 当前列: {list(source.columns)}')
    required_class = {CLASS_NAME_COLUMN, CLASS_COLUMN}
    missing_class = sorted(required_class - set(classes.columns))
    if missing_class:
        raise ValueError(
            f'{CLASS_SHEET} 缺少必需列: {missing_class}; 当前列: {list(classes.columns)}')

    source = source.copy()
    source['_hole_key'] = source['hole_id'].map(normalize_hole_id)
    source['_area_num'] = pd.to_numeric(source['mining_area'], errors='coerce')
    source['x'] = pd.to_numeric(source['x'], errors='coerce')
    source['y'] = pd.to_numeric(source['y'], errors='coerce')

    classes = classes[[CLASS_NAME_COLUMN, CLASS_COLUMN]].copy()
    classes['_hole_key'] = classes[CLASS_NAME_COLUMN].map(normalize_hole_id)
    classes['_class'] = classes[CLASS_COLUMN].map(normalize_hole_class)
    missing_name = classes['_hole_key'].eq('')
    if missing_name.any():
        raise ValueError(f'{CLASS_SHEET} 中存在 {int(missing_name.sum())} 条空钻孔名')

    conflicts = (
        classes.loc[classes['_class'].ne('')]
        .groupby('_hole_key')['_class']
        .agg(lambda values: sorted(set(values))))
    conflicts = conflicts[conflicts.map(len).gt(1)]
    if not conflicts.empty:
        examples = '; '.join(
            f'{hole}={values}' for hole, values in conflicts.head(10).items())
        raise ValueError(f'Sheet9 同一钻孔存在多个分类: {examples}')

    class_by_hole = (
        classes.loc[classes['_class'].ne(''), ['_hole_key', '_class']]
        .drop_duplicates('_hole_key')
        .set_index('_hole_key')['_class'])
    area_ids = tuple(area_ids) if area_ids is not None else None
    if area_ids:
        source = source[source['_area_num'].isin(area_ids)].copy()
    if source.empty:
        raise ValueError(f'主表中没有矿区 {area_ids} 的钻孔记录')

    holes = (
        source.sort_index()
        .groupby(['_area_num', '_hole_key'], sort=False, dropna=False)
        .agg(
            hole_id=('hole_id', 'first'),
            x=('x', 'first'),
            y=('y', 'first'))
        .reset_index().rename(columns={'_area_num': 'mining_area'}))
    holes['hole_class'] = holes['_hole_key'].map(class_by_hole).fillna('')

    invalid_coord = ~np.isfinite(
        holes[['x', 'y']].to_numpy(dtype=float)).all(axis=1)
    if invalid_coord.any():
        bad = holes.loc[invalid_coord, '_hole_key'].tolist()[:10]
        raise ValueError(
            f'主表中钻孔坐标无效 ({int(invalid_coord.sum())} 孔): {bad}')

    area_values = holes['mining_area'].to_numpy(dtype=float)
    invalid_area = ~np.isfinite(area_values) | (area_values % 1 != 0)
    if invalid_area.any():
        bad = holes.loc[invalid_area, '_hole_key'].tolist()[:10]
        raise ValueError(
            f'锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷 {int(invalid_area.sum())}: {bad}')

    invalid_class = ~holes['hole_class'].isin(CLASS_ORDER)
    holes.loc[invalid_class, 'hole_class'] = '未分类'
    holes['mining_area'] = holes['mining_area'].astype(int)
    return holes[[
        '_hole_key', 'hole_id', 'x', 'y', 'mining_area', 'hole_class']]


def load_sheet9_hole_classification(excel_path, source_df=None, area_ids=(1, 2)):
    """Read Sheet9 classifications and merge them with source hole collars."""
    excel_path = str(Path(excel_path))
    source = (pd.read_excel(excel_path, sheet_name=0)
              if source_df is None else source_df)
    try:
        classes = pd.read_excel(excel_path, sheet_name=CLASS_SHEET)
    except Exception as exc:
        raise ValueError(f'无法读取 {CLASS_SHEET}: {exc}') from exc
    return build_classified_holes(source, classes, area_ids=area_ids)
