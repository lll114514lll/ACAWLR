import json

import numpy as np
import pandas as pd
import pytest
import torch

from ACAWLR.geo_modeling.voxel_grid import write_voxel_excel
from ACAWLR.standalone import render_production_evaluation_maps as renderer
from ACAWLR.standalone.predict_connected_production import (
    FrozenVoxelPredictor, align_features, expanded_geometry,
)


def grid():
    shape = (3, 9, 15)
    return {'area_id': 1, 'x_coords': np.arange(15) * 50. + 25.,
            'y_coords': np.arange(9) * 50. + 25., 'z_coords': np.arange(3) * 5. + 2.5,
            'spacing': np.array([50., 50., 5.]),
            'inference_domain_mask': np.ones(shape, dtype=bool),
            'valid_mask': np.ones(shape, dtype=bool),
            'padding_mask': np.zeros(shape, dtype=bool)}


def test_lateral_extension_retains_profile_and_excludes_negative_padding():
    meta = grid()
    geometry = np.zeros((3, 9, 15), dtype=bool)
    geometry[1, 4, 5:10] = True
    negative = np.zeros_like(geometry)
    negative[1, 4, 3] = True
    meta['padding_mask'][:, 0] = True
    controls = pd.DataFrame({'hole_id': ['west', 'east'], 'x': [275., 475.], 'y': [225., 225.]})
    before = geometry.copy()
    expanded, audit = expanded_geometry(geometry, meta, controls, negative, 200.)
    assert np.array_equal(geometry, before)
    assert not expanded[0].any() and not expanded[2].any()
    assert not expanded[1, 4, 3]
    assert not expanded[:, 0].any()
    assert expanded[1, 4, 2]
    assert audit['added_in_domain_cells'] > 0
    assert audit['added_observed_negative_cells'] == 0
    with pytest.raises(ValueError, match='radius'):
        expanded_geometry(geometry, meta, controls, negative, -1.)


def test_checkpoint_alignment_is_strict_and_does_not_fill_missing_channels():
    features = np.array([[[[1.]]], [[[2.]]]])
    aligned = align_features(features, {'all_channel_names': ['first', 'second']}, ['second', 'first'])
    assert aligned[:, 0, 0, 0].tolist() == [2., 1.]
    with pytest.raises(ValueError, match='missing'):
        align_features(features, {'all_channel_names': ['first', 'second']}, ['unknown'])


def test_frozen_predictor_uses_no_optimizer_and_leaves_buffers_unchanged():
    model = torch.nn.Sequential(torch.nn.Conv3d(1, 1, 1), torch.nn.BatchNorm3d(1), torch.nn.Sigmoid())

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = model

        def forward(self, features, spatial_coords=None):
            return self.network(features)

    predictor = FrozenVoxelPredictor(Probe(), {'inference_tile_size': (3, 3, 3),
                                              'inference_tile_overlap': (1, 1, 1)}, 'cpu')
    before = {name: value.clone() for name, value in predictor.model.state_dict().items()}
    probability = predictor.predict_grid(np.ones((1, 3, 4, 5), dtype=np.float32))
    assert probability.shape == (3, 4, 5)
    assert np.isfinite(probability).all()
    assert not hasattr(predictor, 'optimizer')
    assert not any(parameter.requires_grad for parameter in predictor.model.parameters())
    assert all(torch.equal(value, before[name]) for name, value in predictor.model.state_dict().items())


def test_renderer_keeps_production_inputs_separate_from_frozen_test(tmp_path, monkeypatch):
    meta = grid()
    shape = meta['valid_mask'].shape
    canonical = tmp_path / 'canonical'
    production = tmp_path / 'production'
    canonical.mkdir()
    production.mkdir()
    for directory, probability in ((canonical, .2), (production, .8)):
        write_voxel_excel(directory / 'voxel_predictions.xlsx', np.full(shape, probability), meta, 1)
        geometry = np.zeros(shape, dtype=bool)
        geometry[1] = True
        np.savez_compressed(directory / 'gempy_stratiform_geo_mask.npz', geo_mask=geometry,
                            **{axis: meta[axis] for axis in ('x_coords', 'y_coords', 'z_coords')})
    for split, column in (('train', 3), ('validation', 5), ('test', 7)):
        observed = np.zeros(shape, dtype=bool)
        observed[1, 4, column] = True
        np.savez_compressed(canonical / ('asppn_redox_classification_' + split + '.npz'),
                            observed_mask=observed,
                            **{axis: meta[axis] for axis in ('x_coords', 'y_coords', 'z_coords')})
    test = {'n': 10, 'positives': 2, 'roc_auc': .7, 'average_precision': .4,
            'thresholds': {'production': {'threshold': .6, 'confusion_matrix': [[7, 1], [1, 1]],
                                          'accuracy': .8, 'balanced_accuracy': .6875,
                                          'precision': .5, 'recall': .5, 'f1': .5, 'mcc': .375}}}
    report = {'test': test, 'validation': {'n': 999}}
    (canonical / 'voxel_metrics_heldout.json').write_text(json.dumps(report), encoding='utf-8')
    workbook = tmp_path / 'source.xlsx'
    workbook.write_bytes(b'unchanged source')
    intervals = pd.DataFrame({'hole_id': ['train', 'validation', 'test'], 'mining_area': [1, 1, 1],
                              'x': [175., 275., 375.], 'y': [225., 225., 225.],
                              'mineralized': [1., 0., 1.], 'z_top_absolute': [9., 9., 9.],
                              'z_bottom_absolute': [6., 6., 6.]})
    monkeypatch.setattr(renderer, 'load_drillhole_frames', lambda path: (intervals, {}))
    paths = list(canonical.iterdir()) + list(production.iterdir()) + [workbook]
    before = {path: path.read_bytes() for path in paths}
    output = tmp_path / 'maps'
    manifest = renderer.render(1, canonical, workbook, output, production_directory=production)
    assert manifest['test_report'] == test
    assert not manifest['evaluation_metrics_recomputed']
    assert manifest['split_hole_counts'] == {'train': 1, 'validation': 1, 'test': 1}
    values = pd.read_csv(output / 'map_values.csv')
    assert values['production_raw_zmax'].dropna().to_numpy() == pytest.approx(.8)
    assert values['independent_raw_zmax'].dropna().to_numpy() == pytest.approx(.2)
    assert all(path.read_bytes() == contents for path, contents in before.items())
    assert (output / 'area1_production_interpretation.png').exists()
    assert (output / 'area1_independent_test_evaluation.png').exists()


def test_independent_report_rejects_inconsistent_matrix():
    with pytest.raises(ValueError, match='sample count'):
        renderer.test_metrics({'test': {'n': 100, 'thresholds': {'production': {
            'confusion_matrix': [[1, 2], [3, 4]]}}}})
