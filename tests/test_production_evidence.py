import json

import numpy as np
import pandas as pd
import pytest
import torch

from ACAWLR.geo_modeling.production_evidence import (
    collar_extent, production_evidence, constrain_production_geometry)
from ACAWLR.implicit_layer_prior import fit_layer_affinity, implicit_layer_config, layer_prior_loss
from ACAWLR.visual.production_3d import write_production_3d_suite


def grid():
    return {'area_id': 1, 'shape': (8, 5, 9), 'spacing': (50., 50., 5.),
            'origin': np.array([-25., -25., 97.5]),
            'x_coords': np.arange(9) * 50., 'y_coords': np.arange(5) * 50.,
            'z_coords': np.arange(8) * 5. + 100.}


def intervals():
    return pd.DataFrame({'hole_id': ['west', 'barren', 'east', 'unknown', 'west'],
        'mining_area': [1] * 5, 'x': [50., 200., 350., 250., 50.], 'y': [100.] * 5,
        'mineralized': [1., 0., 1., np.nan, 0.],
        'z_top_absolute': [120., 125., 120., 120., 110.],
        'z_bottom_absolute': [115., 105., 115., 115., 105.]})


def test_barren_hole_veto_and_negative_interval_without_fabricating_unknown_labels():
    meta = grid()
    evidence = production_evidence(intervals(), meta, 1)
    original = np.ones(meta['shape'], bool)
    extra = np.zeros(meta['shape'], bool)
    extra[3, 2, 4] = True
    result, audit = constrain_production_geometry(original, evidence, extra)
    assert not result[:, 2, 4].any()
    assert result[:, 2, 5].all()
    assert result[evidence['positive']].all()
    assert not result[1, 2, 1]
    assert original.all()
    assert audit['grade_vs_Sheet1_conflict_cells'] == 1
    assert not audit['unknown_assigned_negative']


def test_collar_geometry_includes_both_edge_holes_with_margin_not_labels():
    frame = intervals()
    extent = collar_extent(frame, (50., 50., 5.))
    assert extent['x_range'] == (-150., 550.)
    changed = frame.assign(mineralized=0.)
    assert collar_extent(changed, (50., 50., 5.)) == extent
    configured = collar_extent(frame, (50., 50., 5.), configured={'x_range': (-1000., 1000.)})
    assert configured['x_range'] == (-1000., 1000.)
    with pytest.raises(ValueError):
        collar_extent(frame, (50., 50., 5.), margin_m=-1)


def test_inside_weak_shape_gradient_never_changes_observed_supervision():
    logits = torch.zeros((1, 1, 1, 1, 2), requires_grad=True)
    affinity = torch.ones((1, 1, 1, 2))
    loss = layer_prior_loss(logits, affinity, torch.tensor([[[[True, False]]]]), .6, inside_weight=.05)
    loss.backward()
    assert logits.grad[..., 0].item() < 0
    assert logits.grad[..., 1].item() == 0


def test_shape_input_is_cross_fitted_and_never_reads_heldout_holes(monkeypatch):
    from ACAWLR import implicit_layer_prior as prior
    frame = intervals().loc[lambda table: table.hole_id.isin(['west', 'east', 'barren'])]
    seen = []

    def labels(grade_data, area, holes, voxel_meta):
        seen.append(set(holes))
        output = np.zeros(voxel_meta['shape'], np.int32)
        output[3, 2, 2:7] = 1
        return output, []

    monkeypatch.setattr(prior, '_layer_labels', labels)
    meta = grid()
    affinity, audit = fit_layer_affinity({}, 1, frame, meta,
        implicit_layer_config({'oof_folds': 2, 'observed_shape_enabled': True}), oof=True)
    assert affinity.shape == meta['shape']
    assert seen[0] == {'west', 'east', 'barren'}
    assert all(sources < seen[0] for sources in seen[1:])
    assert all('unknown' not in sources for sources in seen)
    assert not audit['uses_validation_or_test_labels']


def test_production_3d_series_and_missing_grade_are_explicit(tmp_path):
    meta = grid()
    probability = np.full(meta['shape'], .9, np.float32)
    original = probability.copy()
    geometry = np.zeros(meta['shape'], bool)
    geometry[2:5, 1:4, 1:8] = True
    values = np.full(meta['shape'], .01, np.float32)
    result = write_production_3d_suite(1, probability, meta, geometry, intervals(), tmp_path,
        {'predicted_conditional_grade_pct': values, 'grade_prediction_valid_mask': np.ones(meta['shape'], bool)})
    for name in ('production_probability_3d_views.png', 'production_probability_3d_thresholds.png',
                 'production_implicit_shape_3d.png', 'production_edge_hole_sections.png',
                 'probability_grade_3d_predicted.png'):
        assert result['figures'][name]['status'] == 'generated'
        assert (tmp_path / name).is_file()
    assert result['figures']['probability_grade_3d_observed_support.png']['status'] == 'skipped'
    assert not result['raw_probability_modified']
    np.testing.assert_array_equal(probability, original)
    persisted = json.loads((tmp_path / 'production_3d_manifest.json').read_text(encoding='utf-8'))
    assert persisted['negative_evidence']['barren_columns'] == 1
    assert persisted['production_threshold'] == .60
    assert persisted['display_body_threshold'] == .60
    assert persisted['resource_calculation_threshold'] == .82
    assert not persisted['display_body_is_resource_body']
    assert persisted['comparison_thresholds'] == [.5, .6, .7]
