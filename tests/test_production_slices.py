import json

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest
from matplotlib.figure import Figure

from ACAWLR.standalone.render_production_slices import threshold_body
from ACAWLR.visual.prospect_mapper import plot_depth_slices


def test_slice_and_grade_selection_share_raw_threshold_and_geometry(tmp_path, monkeypatch):
    probability = np.full((4, 3, 5), .8, dtype=np.float32)
    probability[1, 1, 1] = .79
    probability[2, 1, 2] = .95
    probability[3, 1, 3] = np.nan
    geometry = np.ones_like(probability, bool)
    geometry[2, 1, 2] = False
    excluded = np.zeros_like(geometry)
    excluded[:, 0, :] = True
    meta = {'inference_domain_mask': np.ones_like(geometry), 'padding_mask': np.zeros_like(geometry)}
    meta['padding_mask'][:, :, -1] = True
    original = probability.copy()
    domain, body, displayed = threshold_body(probability, meta, geometry, excluded, .8)
    assert not body[1, 1, 1] and not body[2, 1, 2]
    assert body[0, 1, 1]
    assert not (body & ~domain).any()
    np.testing.assert_array_equal(np.isfinite(displayed), body)
    np.testing.assert_array_equal(displayed[body], probability[body])
    np.testing.assert_array_equal(probability, original)
    captured = []
    monkeypatch.setattr(Figure, 'savefig', lambda figure, *args, **kwargs: captured.append(figure))
    plot_depth_slices(np.arange(5.), np.arange(3.), np.arange(4.), displayed,
                      input_order='DHW', threshold=.8, save_dir=str(tmp_path), figure_title='Production P >= 0.80')
    audit = json.loads((tmp_path / 'depth_slices_audit.json').read_text(encoding='utf-8'))
    assert audit['threshold'] == .8
    assert audit['threshold_voxel_count'] == int(body.sum())
    assert captured[0]._suptitle.get_text() == 'Production P >= 0.80'
    for record in audit['selected']:
        assert record['threshold_voxels'] == int(body[record['index']].sum())


@pytest.mark.parametrize('threshold', [-.1, 1.1, np.nan, np.inf])
def test_invalid_slice_threshold_refused(threshold):
    probability = np.ones((2, 2, 2))
    with pytest.raises(ValueError, match='Threshold'):
        threshold_body(probability, {}, probability.astype(bool), np.zeros_like(probability, bool), threshold)


def test_higher_threshold_body_is_subset():
    probability = np.array([.59, .60, .79, .80, .90, np.nan]).reshape(1, 2, 3)
    geometry = np.ones_like(probability, bool)
    excluded = np.zeros_like(geometry)
    _, lower, _ = threshold_body(probability, {}, geometry, excluded, .60)
    _, higher, _ = threshold_body(probability, {}, geometry, excluded, .80)
    assert lower.sum() == 4 and higher.sum() == 2
    assert not (higher & ~lower).any()
