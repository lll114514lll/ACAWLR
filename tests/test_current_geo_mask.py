import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ACAWLR.geo_modeling import current_geo_mask as current
from ACAWLR.geo_modeling.stratiform_mask import (
    GEO_MASK_ARTIFACT, build_stratiform_geo_mask, save_geo_mask,
)


def inputs(tmp_path):
    workbook = tmp_path / 'source.xlsx'
    workbook.write_bytes(b'source observations')
    meta = {'x_coords': np.arange(4) * 50., 'y_coords': np.arange(4) * 50.,
            'z_coords': np.arange(6) * 5. + 100., 'spacing': (50., 50., 5.)}
    frame = pd.DataFrame({'hole_id': ['H1'], 'mining_area': [2],
                          'x': [50.], 'y': [50.], 'elevation': [200.],
                          'depth_from': [90.], 'depth_to': [100.],
                          'mineralized': [.2], 'target': [0.]})
    return workbook, meta, frame


def mock_sources(monkeypatch, frame, labels=None, outcomes=()):
    pair = SimpleNamespace(provenance={})
    monkeypatch.setattr(current, 'load_drillhole_frames',
                        lambda workbook: (frame, {'intersections': pd.DataFrame()}))
    monkeypatch.setattr(current, 'load_observed_orebody_pairs',
                        lambda **kwargs: ([pair], pd.DataFrame()))
    monkeypatch.setattr(current, '_model_family',
                        lambda pairs: (labels, list(outcomes), {}, {}))
    return pair


@pytest.mark.parametrize('area', [1, 2])
def test_missing_mask_is_built_on_current_grid_from_sheet1(tmp_path, monkeypatch, capsys, area):
    workbook, meta, frame = inputs(tmp_path)
    frame['mining_area'] = area
    pair = mock_sources(monkeypatch, frame)
    directory = tmp_path / f'area{area}'
    mask, details = current.ensure_current_geo_mask(area, meta, directory, workbook)
    assert mask.shape == (6, 4, 4)
    assert mask[:2, 1, 1].all()
    assert not mask[:, 0, 0].any()
    assert details['sheet1_evidence']['retained_holes'] == 1
    assert details['source_borehole_controls'] == [{'hole_id': 'H1', 'x': 50., 'y': 50.}]
    assert details['source_workbook_fingerprint'] == current.workbook_fingerprint(workbook)
    assert details['mask_policy'] == current.resolve_interpretation_mask_policy(area, meta)
    assert (directory / GEO_MASK_ARTIFACT).is_file()
    assert pair.provenance['_voxel_meta']['shape'] == mask.shape
    np.testing.assert_array_equal(pair.provenance['_voxel_meta']['x_coords'], meta['x_coords'])
    assert 'Sheet1 observations only' in capsys.readouterr().out
    audit = json.loads((directory / 'geo_mask_build_audit.json').read_text(encoding='utf-8'))
    assert not audit['uses_probability_or_prior_as_label']


def test_matching_cache_avoids_repeated_gempy_computation(tmp_path, monkeypatch):
    workbook, meta, frame = inputs(tmp_path)
    mock_sources(monkeypatch, frame)
    first, _ = current.ensure_current_geo_mask(2, meta, tmp_path, workbook)
    monkeypatch.setattr(current, 'build_current_geo_mask',
                        lambda *args: pytest.fail('matching cache must not refit'))
    second, _ = current.ensure_current_geo_mask(2, meta, tmp_path, workbook)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize('cause', ['schema', 'source', 'coordinates', 'corrupt', 'policy', 'domain', 'implementation'])
def test_stale_or_invalid_cache_rebuilds(tmp_path, monkeypatch, cause):
    workbook, meta, frame = inputs(tmp_path)
    mock_sources(monkeypatch, frame)
    labels = np.zeros((6, 4, 4), dtype=int)
    labels[2:4, 1:3, 1:3] = 1
    result = build_stratiform_geo_mask(labels, None, meta)
    result['details']['source_workbook_fingerprint'] = current.workbook_fingerprint(workbook)
    result['details']['mask_policy'] = current.resolve_interpretation_mask_policy(2, meta)
    result['details']['geometry_grid_fingerprint'] = current.geometry_grid_fingerprint(meta)
    result['details']['geometry_implementation_fingerprint'] = current.geometry_implementation_fingerprint()
    if cause == 'schema':
        result['details']['schema_version'] = 2
    if cause == 'source':
        result['details']['source_workbook_fingerprint']['size'] = 0
    if cause == 'policy':
        result['details']['mask_policy']['lateral_gap_m'] = 0.
    if cause == 'domain':
        meta['inference_domain_mask'] = np.ones(labels.shape, dtype=bool)
        meta['inference_domain_mask'][:, :, 0] = False
    if cause == 'implementation':
        result['details']['geometry_implementation_fingerprint'] = 'obsolete_code'
    cached_meta = dict(meta)
    if cause == 'coordinates':
        cached_meta['x_coords'] = meta['x_coords'] + 10.
    save_geo_mask(tmp_path / GEO_MASK_ARTIFACT, result, cached_meta)
    if cause == 'corrupt':
        (tmp_path / GEO_MASK_ARTIFACT).write_bytes(b'not a mask')
    mask, details = current.ensure_current_geo_mask(2, meta, tmp_path, workbook)
    assert details['sheet1_evidence']['retained_holes'] == 1
    assert mask[:2, 1, 1].all()


def test_no_evidence_remains_unavailable_not_full_domain(tmp_path, monkeypatch):
    workbook, meta, frame = inputs(tmp_path)
    frame['mineralized'] = 0.
    mock_sources(monkeypatch, frame)
    mask, reason = current.ensure_current_geo_mask(2, meta, tmp_path, workbook)
    assert mask is None
    assert reason == 'unavailable_no_source_mineralization_or_supported_gempy'
    assert not (tmp_path / GEO_MASK_ARTIFACT).exists()


def test_gempy_and_sheet1_fused_without_inventing_labels(tmp_path, monkeypatch, capsys):
    workbook, meta, frame = inputs(tmp_path)
    labels = np.zeros((6, 4, 4), dtype=int)
    labels[2:4, 1:3, 1:3] = 1
    outcome = SimpleNamespace(to_dict=lambda: {
        'object_key': 'area2_orebody1', 'status': 'computed', 'reason': ''})
    mock_sources(monkeypatch, frame, labels, [outcome])
    mask, details = current.ensure_current_geo_mask(2, meta, tmp_path, workbook)
    assert mask[:2, 1, 1].all()
    assert mask[:, 2, 2].any()
    assert not mask[:, 0, 0].any()
    assert details['truth_figure_domain'] == 'Sheet10_11_only_not_fused_mask'
    assert '[WARN]' not in capsys.readouterr().out


def test_gempy_failure_preserves_sheet1_and_audit(tmp_path, monkeypatch, capsys):
    workbook, meta, frame = inputs(tmp_path)
    mock_sources(monkeypatch, frame)

    def failed(pairs):
        raise RuntimeError('GemPy compute failed')

    monkeypatch.setattr(current, '_model_family', failed)
    mask, details = current.ensure_current_geo_mask(2, meta, tmp_path, workbook)
    assert mask[:2, 1, 1].all()
    assert details['gempy_failure'] == 'RuntimeError: GemPy compute failed'
    assert 'GemPy unavailable' in capsys.readouterr().out


def test_missing_source_cannot_reuse_unverifiable_mask(tmp_path):
    _, meta, _ = inputs(tmp_path)
    with pytest.raises(FileNotFoundError):
        current.ensure_current_geo_mask(2, meta, tmp_path, tmp_path / 'missing.xlsx')


def test_all_source_controls_include_nonmineralized_holes_and_float_area_ids(tmp_path, monkeypatch):
    workbook, meta, frame = inputs(tmp_path)
    other = frame.copy()
    other['hole_id'] = 'nonmineralized'
    other['mineralized'] = 0.
    other['x'] = 150.
    frame = pd.concat([frame, other], ignore_index=True)
    frame['mining_area'] = 2.
    mock_sources(monkeypatch, frame)
    _, details = current.ensure_current_geo_mask(2, meta, tmp_path, workbook)
    assert {point['hole_id'] for point in details['source_borehole_controls']} == {'H1', 'nonmineralized'}
    assert details['sheet1_evidence']['retained_holes'] == 1


def test_transient_gempy_failure_is_retried_not_permanently_cached(tmp_path, monkeypatch):
    workbook, meta, frame = inputs(tmp_path)
    mock_sources(monkeypatch, frame)

    def failed(pairs):
        raise RuntimeError('temporary failure')

    monkeypatch.setattr(current, '_model_family', failed)
    _, details = current.ensure_current_geo_mask(2, meta, tmp_path, workbook)
    assert details['gempy_failure']
    mock_sources(monkeypatch, frame)
    _, details = current.ensure_current_geo_mask(2, meta, tmp_path, workbook)
    assert details['gempy_failure'] is None


def test_external_matching_cache_can_be_reused(tmp_path, monkeypatch):
    workbook, meta, frame = inputs(tmp_path)
    mock_sources(monkeypatch, frame)
    external = tmp_path / 'external'
    first, _ = current.ensure_current_geo_mask(2, meta, external / 'area2', workbook)
    monkeypatch.setattr(current, 'build_current_geo_mask',
                        lambda *args: pytest.fail('compatible external cache should be reused'))
    second, _ = current.ensure_current_geo_mask(2, meta, tmp_path / 'figures' / 'area2',
                                                workbook, external)
    np.testing.assert_array_equal(first, second)
