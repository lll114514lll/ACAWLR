import numpy as np
import pandas as pd

from ACAWLR.datasets import AugmentedTabularDataset
from ACAWLR.run_example import (
    _build_composite_hole_oof_prior,
    _build_full_train_wpca_grid_encoding,
)
from ACAWLR.voxel_prediction import VoxelPredictionPipeline


def test_main_oof_prior_covers_rows_and_preserves_hole_isolation():
    rows = []
    for hole in range(8):
        for segment in range(3):
            rows.append({
                'mining_area': 1,
                'hole_id': f'H{hole}',
                'depth_from': segment * 10.0,
                'depth_to': (segment + 1) * 10.0,
                'x': 1000.0 + hole * 20.0,
                'y': 2000.0 + (hole % 3) * 30.0,
                'z': 500.0 - segment * 10.0,
                'z_center_absolute': 500.0 - segment * 10.0,
                'target': float((hole + segment) % 3 == 0),
            })
    frame = pd.DataFrame(rows)
    split_info = {
        'train_holes': {(1, f'H{h}') for h in range(6)},
        'val_holes': {(1, 'H6')},
        'test_holes': {(1, 'H7')},
        'seed': 42,
        'hole_key_columns': ['mining_area', 'hole_id'],
    }

    augmented, columns = _build_composite_hole_oof_prior(
        frame, split_info, ['x', 'y', 'z'], seed=42)

    assert len(augmented) == len(frame)
    assert augmented['row_id'].is_unique
    assert set(columns) <= set(augmented.columns)
    assert augmented['aspnn_prospect'].between(0, 1).all()
    assert augmented['aspnn_prior_fit_group_hash'].notna().all()
    assert augmented['aspnn_prior_model_fingerprint'].notna().all()
    assert np.isfinite(augmented[['aspnn_wpca_0', 'aspnn_wpca_1',
                                  'aspnn_wpca_2']].to_numpy()).all()


def test_grid_wpca_encoding_uses_training_contract_not_voxel_anisotropy():
    frame = pd.DataFrame({
        'mining_area': [1, 1, 1, 1],
        'hole_id': ['a', 'b', 'c', 'd'],
        'x': [0., 100., 0., 100.], 'y': [0., 0., 100., 100.],
        'z': [0., 0., 0., 0.], 'target': [1., 1., 0., 0.],
    })
    encoding = _build_full_train_wpca_grid_encoding(
        frame, np.array([[50., 50., 0.]]), ['x', 'y', 'z'])
    assert encoding.values.shape == (1, 3)
    assert encoding.available.tolist() == [True]
    assert np.isfinite(encoding.values).all()


    frame = pd.DataFrame({
        'feature': [1.0, 2.0], 'x': [0.0, 1.0], 'y': [0.0, 1.0],
        'z': [0.0, 1.0], 'target': [0.0, 1.0],
        'aspnn_prospect': [0.2, 0.8], 'aspnn_wpca_0': [10.0, 20.0],
    })
    dataset = AugmentedTabularDataset(
        frame, ['feature'], ['aspnn_prospect', 'aspnn_wpca_0'],
        'target', ['x', 'y', 'z'], scale_fn='minmax_scale')
    assert np.allclose(dataset.aniso_features[:, 0], [0.2, 0.8])
    assert np.allclose(dataset.aniso_features[:, 1], [0.0, 1.0])


def test_grade_holdout_evaluation_rejects_target_holes_in_prior():
    grade_meta = {
        'grade_target_grid': np.array([[[0.02]]], dtype=np.float32),
        'grade_observed_mask': np.array([[[True]]]),
        'target_grade_holes': [(1, 'heldout')],
        'prior_grade_holes': [(1, 'train')],
    }
    prediction = {'conditional_grade_pct': np.array([[[0.03]]], dtype=np.float32)}
    result = VoxelPredictionPipeline._evaluate_grade_prediction(
        prediction, grade_meta, 'test')
    assert result['supported']
    assert result['metrics']['n_target_holes'] == 1
    assert result['metrics']['n_prior_holes'] == 1
    assert result['metrics']['prior_target_hole_overlap'] == 0
    assert np.isclose(result['metrics']['mae_pct'], 0.01)

    grade_meta['prior_grade_holes'] = [(1, 'heldout')]
    leaked = VoxelPredictionPipeline._evaluate_grade_prediction(
        prediction, grade_meta, 'test')
    assert not leaked['supported']
    assert leaked['reason'] == 'prior_uses_target_holes'


def test_grade_intersection_selection_keeps_area_qualified_holes_isolated():
    intersections = pd.DataFrame({
        'area_id': [1, 1, 2],
        'hole_id_norm': ['train-a', 'heldout-a', 'train-a'],
        'orebody_id': [2, 2, 2],
    })
    selected = VoxelPredictionPipeline._select_grade_intersections(
        intersections, 1, {(1, 'train-a')})
    assert selected[['area_id', 'hole_id_norm']].to_dict('records') == [
        {'area_id': 1, 'hole_id_norm': 'train-a'}]
