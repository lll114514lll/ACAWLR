import json
from types import SimpleNamespace

import numpy as np

from ACAWLR.voxel_prediction import VoxelPredictionPipeline


def test_redox_artifact_uses_invalid_sentinel_and_preserves_split_metadata(tmp_path):
    shape = (2, 2, 2)
    valid = np.ones(shape, dtype=bool)
    valid[0, 0, 0] = False
    prediction = {
        'supported': True,
        'probability_reduced': np.full(shape, 0.4, dtype=np.float32),
        'probability_oxidized': np.full(shape, 0.6, dtype=np.float32),
        'predicted_class': np.ones(shape, dtype=np.uint8),
        'confidence': np.full(shape, 0.6, dtype=np.float32),
        'entropy': np.full(shape, 0.9, dtype=np.float32),
        'signed_score': np.full(shape, 0.2, dtype=np.float32),
        'metrics': {'macro_f1': 0.75},
    }
    meta = {
        'valid_mask': valid,
        'lith_evidence_mask': valid.copy(),
        'target_raw': np.zeros(shape, dtype=np.uint8),
        'target_train': np.zeros(shape, dtype=np.uint8),
        'x_coords': np.arange(2), 'y_coords': np.arange(2),
        'z_coords': np.arange(2), 'origin': (0, 0, 0), 'spacing': (1, 1, 1),
        'redox': {
            'observed_mask': valid.copy(),
            'conflict_mask': np.zeros(shape, dtype=bool),
            'source_grid': np.ones(shape, dtype=np.uint8),
            'target_grid': np.ones(shape, dtype=np.int8),
            'hole_code_grid': np.zeros(shape, dtype=np.int32),
        },
    }
    result = {
        'trainer': SimpleNamespace(best_epoch=2, _cons_T_grid=None),
        'voxel_meta': meta,
        'voxel_fingerprint': 'fingerprint',
        'prospect_volume': np.zeros(shape, dtype=np.uint8),
        'prospect_volume_raw': np.zeros(shape, dtype=np.float32),
        'voxel_semantics': {
            'lithology_probabilities': np.full((3, *shape), 1 / 3, dtype=np.float32),
            'lithology_keys': ['mudstone', 'siltstone', 'sandstone'],
        },
        'redox_result': {
            'trained': True,
            'hidden_channels': ['redox_index'],
            'predictions_by_split': {'train': prediction},
        },
    }
    pipeline = object.__new__(VoxelPredictionPipeline)
    pipeline.area_results = {1: result}
    pipeline.export_voxel_artifacts(str(tmp_path))
    artifact = np.load(
        tmp_path / 'area1' / 'asppn_redox_classification_train.npz',
        allow_pickle=False)
    assert artifact['predicted_class'][0, 0, 0] == 255
    assert np.isnan(artifact['probability_oxidized'][0, 0, 0])
    metadata = json.loads(str(artifact['metadata_json']))
    assert metadata['split'] == 'train'
    assert not metadata['formal']
