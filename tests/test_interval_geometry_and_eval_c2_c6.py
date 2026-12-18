import numpy as np
import pandas as pd
import torch

from ACAWLR.data_utils import (
    assign_orebody_event_ids,
    derive_interval_geometry,
    merge_consecutive_mineralized,
)
from ACAWLR.datasets import holdout_validation_by_hole_key, make_hole_key_series
from ACAWLR.drillhole_gnnwr import DrillholeGNNWR, DrillholeGNNWRTrainer


def test_geometry_is_recomputed_after_interval_merge():
    raw = pd.DataFrame([
        {'mining_area': 1, 'hole_id': 'H1', 'elevation': 100.0,
         'depth_from': 0.0, 'depth_to': 10.0, 'mineralized': 10.0},
        {'mining_area': 1, 'hole_id': 'H1', 'elevation': 100.0,
         'depth_from': 10.0, 'depth_to': 20.0, 'mineralized': 10.0},
    ])
    reference = raw[['mining_area', 'elevation']].copy()
    derived = derive_interval_geometry(raw, reference)
    merged = merge_consecutive_mineralized(derived, verbose=False)
    result = derive_interval_geometry(merged, reference)

    assert len(result) == 1
    row = result.iloc[0]
    assert row['depth_from'] == 0.0
    assert row['depth_to'] == 20.0
    assert row['seg_thickness'] == 20.0
    assert row['z_top_absolute'] == 100.0
    assert row['z_bottom_absolute'] == 80.0
    assert row['z_center_absolute'] == 90.0
    assert row['z'] == row['z_absolute'] == 90.0
    assert row['reference_elevation'] == 100.0
    assert row['depth_ref_top'] == 0.0
    assert row['depth_ref_bottom'] == 20.0
    assert row['depth_ref_center'] == 10.0
    assert row['depth_from_reference'] == 10.0
    assert row['seg_thickness'] == abs(row['z_top_absolute'] - row['z_bottom_absolute'])


def test_cross_lithology_positive_intervals_remain_atomic():
    raw = pd.DataFrame([
        {'mining_area': 1, 'hole_id': 'H1', 'depth_from': 0.0,
         'depth_to': 10.0, 'mineralized': 10.0, 'rock_type': '灰色砂岩'},
        {'mining_area': 1, 'hole_id': 'H1', 'depth_from': 10.0,
         'depth_to': 20.0, 'mineralized': 10.0, 'rock_type': '黑色泥岩'},
    ])
    merged = merge_consecutive_mineralized(raw, verbose=False)
    atomic = assign_orebody_event_ids(raw)

    assert len(merged) == 2
    assert len(atomic) == 2
    assert atomic['source_interval_id'].nunique() == 2
    assert atomic['orebody_event_id'].nunique() == 1


def test_geometry_reuses_original_area_reference_after_filtering():
    raw_reference = pd.DataFrame([
        {'mining_area': 1, 'elevation': 120.0},
        {'mining_area': 1, 'elevation': 100.0},
    ])
    filtered = pd.DataFrame([
        {'mining_area': 1, 'hole_id': 'H', 'elevation': 100.0,
         'depth_from': 0.0, 'depth_to': 10.0},
    ])
    result = derive_interval_geometry(filtered, raw_reference)
    assert result.iloc[0]['reference_elevation'] == 120.0
    assert result.iloc[0]['depth_ref_top'] == 20.0


def test_validation_holdout_moves_complete_composite_holes_only():
    df = pd.DataFrame([
        {'mining_area': area, 'hole_id': hole, 'segment': segment}
        for area, hole in [(1, 'H1'), (1, 'H2'), (2, 'H1')]
        for segment in range(3)
    ])
    train, val, heldout = holdout_validation_by_hole_key(
        df, valid_ratio=0.34, seed=42)
    train_keys = set(make_hole_key_series(train))
    val_keys = set(make_hole_key_series(val))
    assert heldout == val_keys
    assert train_keys.isdisjoint(val_keys)
    assert train_keys | val_keys == set(make_hole_key_series(df))
    assert all(len(group) == 3 for _, group in val.groupby(['mining_area', 'hole_id']))


def test_drillhole_trainer_restores_best_validation_state():
    model = DrillholeGNNWR(n_features=2, spatial_dim=3)
    trainer = DrillholeGNNWRTrainer(model, device=torch.device('cpu'))
    best_state = {name: tensor.detach().clone()
                  for name, tensor in model.state_dict().items()}
    trainer.best_state = {name: tensor.detach().cpu().clone()
                          for name, tensor in best_state.items()}
    trainer.best_epoch = 2
    trainer.best_val_auc = 0.8
    with torch.no_grad():
        for param in model.parameters():
            param.add_(1.0)
    trainer.restore_best_model()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor.cpu(), best_state[name])
