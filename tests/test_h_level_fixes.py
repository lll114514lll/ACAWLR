import numpy as np
import pandas as pd
import pytest
import torch

from ACAWLR.drillhole_gnnwr import (
    DrillholeDataset,
    aggregate_drillhole_features,
)
from ACAWLR.models import GeologicalGNNWR
from ACAWLR.networks import AnisotropyEstimator
from ACAWLR.run_example import build_training_fingerprint
from ACAWLR.voxel_prediction import (
    _build_conservation_meta,
    _physical_label_dilation,
)


def test_h5_anisotropy_gradients_use_physical_spacing():
    estimator = AnisotropyEstimator(1, spacing=(2.0, 3.0, 5.0))
    z = torch.arange(3).view(3, 1, 1) * 5.0
    y = torch.arange(3).view(1, 3, 1) * 3.0
    x = torch.arange(3).view(1, 1, 3) * 2.0
    field = (x + y + z).view(1, 1, 3, 3, 3)
    dx, dy, dz = estimator._extract_gradients(field)
    assert torch.allclose(dx[..., :-1], torch.ones_like(dx[..., :-1]))
    assert torch.allclose(dy[:, :, :, :-1], torch.ones_like(dy[:, :, :, :-1]))
    assert torch.allclose(dz[:, :, :-1], torch.ones_like(dz[:, :, :-1]))


def test_h6_physical_dilation_and_raw_identity():
    raw = np.zeros((7, 7, 7), dtype=np.float32)
    raw[3, 3, 3] = 1
    unchanged, size0 = _physical_label_dilation(raw, (10, 20, 5), 0)
    expanded, size = _physical_label_dilation(raw, (10, 20, 5), (20, 40, 10))
    assert np.array_equal(unchanged, raw)
    assert size0 == (1, 1, 1)
    assert size == (5, 5, 5)
    assert expanded.sum() == 125


def test_h11_anchor_init_is_effective_value():
    model = GeologicalGNNWR(n_features=2, aniso_feat_dim=3, anchor_init=0.1)
    assert float(model.effective_anchor_scale()) == pytest.approx(0.1, abs=1e-6)
    assert float(model.anchor_scale) < 0


def test_h10_drillhole_coordinates_are_not_regular_features():
    df = pd.DataFrame({
        'mining_area': [1, 1, 1, 1],
        'hole_id': ['A', 'A', 'B', 'B'],
        'x': [10, 10, 20, 20], 'y': [30, 30, 40, 40], 'z': [1, 2, 1, 2],
        'target': [0, 0, 1, 1], 'feature': [1.0, 2.0, 3.0, 4.0],
        'seg_thickness': [1.0] * 4,
    })
    _, _, _, names = aggregate_drillhole_features(
        df, ['x', 'y', 'z', 'feature'], ['x', 'y', 'z'])
    assert not ({'x', 'y', 'z'} & set(names))


def test_h8_drillhole_dataset_reuses_train_preprocessing():
    train = pd.DataFrame({'f': [0.0, np.nan, 2.0], 'x': [0.0, 1.0, 2.0]})
    test = pd.DataFrame({'f': [100.0, np.nan], 'x': [10.0, 20.0]})
    train_ds = DrillholeDataset(train, ['f'], [0, 1, 0], ['x'])
    test_ds = DrillholeDataset(
        test, ['f'], [0, 1], ['x'], preprocessing=train_ds.preprocessing)
    assert test_ds.preprocessing is train_ds.preprocessing
    # test NaN receives train median (=1), hence standardized value 0.
    assert test_ds.X[1, 0] == pytest.approx(0.0, abs=1e-6)


def test_h7_fingerprint_is_order_independent_and_content_sensitive():
    df = pd.DataFrame({
        'mining_area': [1, 1], 'hole_id': ['A', 'B'],
        'target': [0.0, 1.0], 'f': [2.0, 3.0], 'x': [1.0, 2.0],
    })
    split = {
        'train_holes': {(1, 'A')}, 'val_holes': set(),
        'test_holes': {(1, 'B')}, 'seed': 42,
    }
    kwargs = dict(feature_columns=['f'], spatial_columns=['x'],
                  target_column='target', split_info=split,
                  model_config={'class': 'M'}, preprocessing={'fill': 0})
    first = build_training_fingerprint(df, **kwargs)
    reordered = build_training_fingerprint(df.iloc[::-1], **kwargs)
    changed_df = df.copy(); changed_df.loc[0, 'f'] = 9.0
    changed = build_training_fingerprint(changed_df, **kwargs)
    assert len(first) == 64
    assert first == reordered
    assert first != changed


def test_h12_spatial_proportion_targets_vary_and_sum_to_one(monkeypatch):
    df = pd.DataFrame({
        'mining_area': [1, 1, 1, 1],
        'hole_id': ['A', 'A', 'B', 'B'],
        'x': [0.0, 0.0, 10.0, 10.0], 'y': [0.0, 0.0, 0.0, 0.0],
        'depth_from': [0.0, 9.0, 0.0, 1.0],
        'depth_to': [9.0, 10.0, 1.0, 10.0],
        'grain_size': ['砂岩', '泥岩', '砂岩', '泥岩'],
    })
    # Keep the test independent from visualization dependencies.
    monkeypatch.setitem(__import__('sys').modules, 'ACAWLR.visual.lithology_mapper', None)
    x = np.linspace(0, 10, 5); y = np.linspace(0, 1, 2)
    meta = _build_conservation_meta(
        df, x, y, (1, 2, 5), {'valid_mask': np.ones((1, 2, 5), bool)})
    targets = meta['p_target_grids']
    assert meta['p_target_source'] == 'per_composite_hole_idw'
    assert targets['sandstone'][0, 0] > targets['sandstone'][0, -1]
    total = np.stack(list(targets.values())).sum(axis=0)
    assert np.allclose(total, 1.0)
    assert all(np.isscalar(v) for v in meta['global_prior'].values())
