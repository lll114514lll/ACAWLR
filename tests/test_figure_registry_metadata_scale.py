import json
from pathlib import Path

import numpy as np

from ACAWLR.visual.figure_registry import FigureRegistry
from ACAWLR.visual.feature_metadata import (
    build_feature_metadata, feature_schema_hash, validate_feature_schema,
)
from ACAWLR.visual.scale_cache import VisualScaleCache


def test_figure_registry_deduplicates_and_writes_manifest(tmp_path):
    root = tmp_path / 'figure'
    registry = FigureRegistry(root, run_id='test', strict=True)
    path = root / 'a.png'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'png')
    assert registry.claim('figure.a|scope=area:1', path=path)
    registry.register_existing(path, 'figure.a|scope=area:1', scope='area:1')
    assert not registry.claim('figure.a|scope=area:1', path=path)
    json_path, csv_path = registry.write_manifest()
    assert json_path.exists() and csv_path.exists()
    payload = json.loads(json_path.read_text(encoding='utf-8'))
    assert len(payload['figures']) == 1
    assert len(payload['deduplicated']) == 1
    assert payload['figures'][0]['path'] == 'a.png'


def test_feature_metadata_is_dynamic_and_units_are_explicit():
    columns = ['seg_thickness', 'dist_to_radon', 'radon_value', 'dist_to_iron',
               'lith_color_灰色', 'aspnn_prospect', 'aspnn_support_count', 'mystery']
    schema = build_feature_metadata(columns)
    assert schema['count'] == len(columns)
    validate_feature_schema(columns, schema)
    meta = schema['metadata']
    assert meta['seg_thickness']['unit'] == 'm'
    assert meta['dist_to_radon']['unit'] == 'm'
    assert meta['radon_value']['unit'] == 'Bq/m³'
    assert meta['dist_to_iron']['unit'] == 'log1p(m)'
    assert meta['lith_color_灰色']['unit'] == 'dimensionless'
    assert meta['aspnn_prospect']['unit'] == 'probability'
    assert meta['aspnn_support_count']['unit'] == 'count'
    assert meta['mystery']['unit'] is None
    assert schema['hash'] != feature_schema_hash(list(reversed(columns)), schema['metadata'])


def test_scale_cache_is_order_independent_and_symmetric():
    a = np.array([-2.0, -1.0, 0.0, 3.0, 50.0])
    b = np.array([4.0, -5.0, 1.0])
    first = VisualScaleCache().fit('shapley.x', np.r_[a, b], kind='shapley',
                                   symmetric=True, quantile=0.9)
    second = VisualScaleCache().fit('shapley.x', np.r_[b, a], kind='shapley',
                                    symmetric=True, quantile=0.9)
    assert first['vmin'] == second['vmin']
    assert first['vmax'] == second['vmax']
    assert first['vmin'] == -first['vmax']


def test_scale_cache_keeps_semantics_separate():
    cache = VisualScaleCache()
    cache.fit_max('thickness.sandstone.all', 12.1, kind='measured', unit='m', round_to=5)
    cache.fit_max('thickness.sandstone.oxidized', 3.2, kind='measured', unit='m', round_to=5)
    assert cache.require('thickness.sandstone.all')['vmax'] == 15
    assert cache.require('thickness.sandstone.oxidized')['vmax'] == 5
