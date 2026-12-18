import numpy as np
import pandas as pd
import pytest

from ACAWLR.run_example import (
    _get_area_entry,
    _save_aspnn_projection_npz,
    _save_model_fields_npz,
)
from ACAWLR.spatial_priors import compute_connectivity_features


def test_area_entry_lookup_accepts_string_and_integer_keys():
    payload = {'3': {'value': 7}}

    assert _get_area_entry(payload, 3) == {'value': 7}
    assert _get_area_entry(payload, '3') == {'value': 7}
    assert _get_area_entry(payload, 4, 'missing') == 'missing'


def test_connectivity_features_preserve_nonconsecutive_index():
    frame = pd.DataFrame({
        'hole_id': ['h1'] * 3,
        'z': [30.0, 10.0, 0.0],
        'grain_size': ['娉ュ博', '鐮傚博', '鐮傚博'],
        'mineralized': [1, 0, 1],
    }, index=[101, 7, 55])

    result, _ = compute_connectivity_features(frame)

    assert result.index.tolist() == frame.index.tolist()
    assert result['min_continuity_score'].to_numpy() == pytest.approx(
        [0.5, 2.0 / 3.0, 0.5])


class _ProjectionBridge:
    bridge_fingerprint = 'bridge-fingerprint'
    prospect_projection_info = {1: {'finite_voxels': 4}}

    def project_prospect_2d(self, area_key):
        assert str(area_key) == '1'
        return (
            np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
            np.array([10.0, 20.0]),
            np.array([30.0, 40.0]),
        )

    def get_area_fingerprint(self, area_key):
        return f'area-{area_key}'


def test_refined_and_aspnn_reference_npz_files_do_not_overwrite(tmp_path):
    split_info = {
        'uranium_ref': {
            'grid': np.ones((2, 2), dtype=np.float32),
            'grid_x': np.array([10.0, 20.0]),
            'grid_y': np.array([30.0, 40.0]),
        }
    }
    refined_maps = {
        1: {
            'prospect_2d': np.full((2, 2), 0.8, dtype=np.float32),
            'grid_x': np.array([10.0, 20.0]),
            'grid_y': np.array([30.0, 40.0]),
            'metadata': {'source': 'refined'},
            'voxel_fingerprint': 'refined-fingerprint',
        }
    }

    _save_model_fields_npz(refined_maps, split_info, save_dir=str(tmp_path))
    _save_aspnn_projection_npz(
        _ProjectionBridge(), [1], split_info, save_dir=str(tmp_path))

    refined_ref = np.load(tmp_path / 'uranium_ref_refined.npz')
    aspnn_ref = np.load(tmp_path / 'uranium_ref_aspnn_projection.npz')
    refined_area = np.load(tmp_path / 'refined_model_area1.npz')
    aspnn_area = np.load(tmp_path / 'refined_model_area1_aspnn_projection.npz')

    assert np.array_equal(refined_ref['grid'], split_info['uranium_ref']['grid'])
    assert np.array_equal(aspnn_ref['grid'], split_info['uranium_ref']['grid'])
    assert np.all(refined_area['prospect_2d'] == 0.8)
    assert np.all(aspnn_area['prospect_2d'] == [[0.1, 0.2], [0.3, 0.4]])
    assert not (tmp_path / 'uranium_ref.npz').exists()
