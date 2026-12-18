#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Dynamic display metadata for model and visualization features."""

from __future__ import annotations

import hashlib
import json


_EXACT = {
    'seg_thickness': ('段厚度', 'm', 'continuous', 'raw'),
    'dist_to_radon': ('氡气距离', 'm', 'continuous', 'raw'),
    'radon_value': ('氡气值', 'Bq/m³', 'continuous', 'raw'),
    'dist_to_iron': ('铁染距离', 'log1p(m)', 'continuous', 'log1p'),
    'dist_to_fault': ('断层距离', 'm', 'continuous', 'raw'),
    'nearest_fault_dip': ('最近断层倾角', 'degree', 'continuous', 'raw'),
    'redox_index': ('氧化还原指数', 'dimensionless', 'categorical', 'proxy'),
    'lith_carbonaceous': ('碳质标记', 'dimensionless', 'binary', 'raw'),
    'dist_to_interface': ('岩性界面距离', 'm', 'continuous', 'raw'),
    'dist_to_interface_log': ('岩性界面距离（log1p）', 'log1p(m)', 'continuous', 'log1p'),
    'interface_available': ('岩性界面证据可用', 'boolean', 'binary', 'raw'),
    'proximity_to_interface': ('岩性界面邻近度', 'dimensionless', 'continuous', 'adaptive_exponential'),
    'aspnn_prospect': ('ASPNN先验概率', 'probability', 'probability', 'raw'),
    'aspnn_nearest_distance': ('ASPNN最近支持距离', 'm', 'continuous', 'raw'),
    'aspnn_support_count': ('ASPNN支持数', 'count', 'count', 'raw'),
    'aspnn_prior_available': ('ASPNN先验可用', 'boolean', 'binary', 'raw'),
    'x': ('X坐标', 'm', 'continuous', 'raw'),
    'y': ('Y坐标', 'm', 'continuous', 'raw'),
    'z': ('段中心绝对高程', 'm', 'continuous', 'raw'),
    'depth_from': ('段顶深度', 'm', 'continuous', 'raw'),
    'depth_to': ('段底深度', 'm', 'continuous', 'raw'),
    'elevation': ('孔口标高', 'm', 'continuous', 'raw'),
}


def _infer(name):
    if name in _EXACT:
        return _EXACT[name]
    if name.startswith(('lith_color_', 'lith_group_', 'lith_grain_', 'rock_')):
        return (name.split('_', 2)[-1], 'dimensionless', 'binary', 'one_hot')
    if name.startswith(('redox_', 'aspnn_wpca_', 'wpca_', 'aspnn_aniso_')):
        return (name, 'dimensionless', 'continuous', 'encoded')
    if name.startswith(('thick_', 'total_thickness', 'mean_seg_thickness', 'max_seg_thickness')):
        return (name, 'm', 'continuous', 'raw')
    if name.startswith(('ratio_',)) or name.endswith(('_ratio', '_fraction')):
        return (name, 'fraction', 'continuous', 'raw')
    if 'distance' in name or name.startswith('dist_to_'):
        return (name, 'm', 'continuous', 'raw')
    if 'support_count' in name or name.startswith('n_'):
        return (name, 'count', 'count', 'raw')
    return (name, None, 'continuous', 'raw')


def build_feature_metadata(feature_columns, *, dataframe=None, source='runtime_feature_columns'):
    columns = list(feature_columns)
    metadata = {}
    for name in columns:
        display, unit, kind, transform = _infer(str(name))
        item = {'name': str(name), 'display_name': display, 'unit': unit,
                'unit_status': 'known' if unit is not None else 'unknown',
                'kind': kind, 'transform': transform, 'source': source}
        if dataframe is not None and name in dataframe.columns:
            item['dtype'] = str(dataframe[name].dtype)
            item['n_unique'] = int(dataframe[name].nunique(dropna=True))
        metadata[str(name)] = item
    schema = {'schema_version': 1, 'columns': columns, 'count': len(columns),
              'metadata': metadata}
    schema['hash'] = feature_schema_hash(columns, metadata)
    return schema


def validate_feature_schema(feature_columns, schema):
    columns = list(feature_columns)
    if list(schema.get('columns', [])) != columns:
        raise ValueError('feature metadata column order differs from model feature order')
    missing = [name for name in columns if name not in schema.get('metadata', {})]
    if missing:
        raise ValueError(f'feature metadata missing columns: {missing}')
    return True


def feature_schema_hash(feature_columns, metadata):
    definition_keys = (
        'name', 'display_name', 'unit', 'unit_status',
        'kind', 'transform', 'source',
    )
    stable_metadata = {
        str(name): {key: item.get(key) for key in definition_keys
                    if key in item}
        for name, item in metadata.items()
    }
    payload = {'columns': list(feature_columns), 'metadata': stable_metadata}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str,
                     separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def feature_units_map(schema):
    return {name: item.get('unit') for name, item in schema.get('metadata', {}).items()}
