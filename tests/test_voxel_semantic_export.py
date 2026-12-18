import json

import numpy as np
import pytest

from ACAWLR.voxel_prediction import build_voxel_semantic_artifact
from ACAWLR.utils import ACAWLR_VoxelTrainer


def test_trainer_semantic_default_keys_are_resolved(tmp_path):
    import torch

    class SemanticModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pred_head = torch.nn.Conv3d(1, 1, 1)
            self.proportion_head = torch.nn.Conv3d(1, 3, 1)

        def encode_combined(self, geo, spatial_coords=None):
            return geo, {}

    model = SemanticModel()
    trainer = ACAWLR_VoxelTrainer(
        model, device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path))
    result = trainer.predict_voxel_semantics(np.zeros((1, 2, 2, 2), dtype=np.float32))
    assert result['lithology_keys'] == ['mudstone', 'siltstone', 'sandstone']
    explicit = trainer.predict_voxel_semantics(
        np.zeros((1, 2, 2, 2), dtype=np.float32),
        lithology_keys=('a', 'b', 'c'))
    assert explicit['lithology_keys'] == ['a', 'b', 'c']


def test_trainer_semantic_rejects_key_channel_mismatch(tmp_path):
    import torch

    class SemanticModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pred_head = torch.nn.Conv3d(1, 1, 1)
            self.proportion_head = torch.nn.Conv3d(1, 3, 1)

        def encode_combined(self, geo, spatial_coords=None):
            return geo, {}

    trainer = ACAWLR_VoxelTrainer(
        SemanticModel(), device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match='岩性键数量'):
        trainer.predict_voxel_semantics(
            np.zeros((1, 2, 2, 2), dtype=np.float32), lithology_keys=['only'])


def test_voxel_semantic_artifact_distinguishes_blank_and_supported_cells():
    valid = np.array([[[False, True], [True, True]]], dtype=bool)
    evidence = np.array([[[False, False], [True, True]]], dtype=bool)
    probabilities = np.array([
        [[[0.2, 0.4], [0.7, 0.1]]],
        [[[0.3, 0.5], [0.2, 0.7]]],
        [[[0.5, 0.1], [0.1, 0.2]]],
    ], dtype=np.float32)
    result = {
        'voxel_meta': {
            'valid_mask': valid,
            'lith_evidence_mask': evidence,
            'target_raw': np.zeros_like(valid, dtype=np.uint8),
            'target_train': np.zeros_like(valid, dtype=np.uint8),
        },
        'prospect_volume_raw': np.zeros_like(valid, dtype=np.float32),
        'prospect_volume': np.zeros_like(valid, dtype=np.uint8),
        'voxel_semantics': {
            'lithology_probabilities': probabilities,
            'lithology_keys': ['mudstone', 'siltstone', 'sandstone'],
        },
    }
    artifact = build_voxel_semantic_artifact(result)
    assert artifact['voxel_semantic_code'].tolist() == [[[0, 1], [2, 2]]]
    assert artifact['predicted_dominant_lithology'].tolist() == [[[0, 0], [1, 2]]]
    assert np.isnan(artifact['lithology_confidence'][0, 0, 0])
    assert np.isnan(artifact['lithology_confidence'][0, 0, 1])
    assert artifact['lithology_confidence'][0, 1, 0] == np.float32(0.7)
    assert np.allclose(probabilities.sum(axis=0), 1.0)


def test_voxel_semantic_artifact_rejects_probability_shape_mismatch():
    result = {
        'voxel_meta': {
            'valid_mask': np.ones((2, 2, 2), dtype=bool),
            'lith_evidence_mask': np.ones((2, 2, 2), dtype=bool),
        },
        'voxel_semantics': {
            'lithology_probabilities': np.ones((3, 2, 2), dtype=np.float32),
        },
    }
    try:
        build_voxel_semantic_artifact(result)
    except ValueError as exc:
        assert 'lithology probability shape' in str(exc)
    else:
        raise AssertionError('shape mismatch must fail closed')
