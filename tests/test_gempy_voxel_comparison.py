import numpy as np
import pytest

from ACAWLR.geo_modeling.schema import ModelOutcome
from ACAWLR.standalone import gempy_voxel_comparison
from ACAWLR.standalone.gempy_voxel_comparison import display_quads, grid_factor


def test_coarse_blocks_keep_thin_bodies_and_equal_per_body_extents():
    labels = np.zeros((9, 8, 10), dtype=int)
    labels[1, 1:4, 1:8] = 1
    labels[7, 5:7, 7:9] = 2
    original = labels.copy()
    meta = {'origin': np.array([697950., 4664350., 29.71]),
            'spacing': np.array([50., 50., 5.])}
    fine_quads, fine = display_quads(labels, meta, (50., 50., 5.))
    coarse_quads, coarse = display_quads(labels, meta, (150., 150., 50.))
    assert len(fine) == len(coarse) == 2
    for first, second in zip(fine, coarse):
        assert first['model_code'] == second['model_code']
        np.testing.assert_allclose(first['geometry_bounds_xyz'], second['geometry_bounds_xyz'])
        assert first['display_block_count'] >= second['display_block_count'] > 0
    np.testing.assert_allclose(fine_quads.min((0, 1)), coarse_quads.min((0, 1)))
    np.testing.assert_allclose(fine_quads.max((0, 1)), coarse_quads.max((0, 1)))
    np.testing.assert_array_equal(labels, original)


def test_one_boundary_cell_has_all_six_faces():
    labels = np.ones((1, 1, 1), dtype=int)
    meta = {'origin': np.zeros(3), 'spacing': np.ones(3)}
    quads, bodies = display_quads(labels, meta, (3., 3., 10.))
    assert len(quads) == 6
    assert bodies[0]['display_block_count'] == 1
    np.testing.assert_allclose(quads.min((0, 1)), np.zeros(3))
    np.testing.assert_allclose(quads.max((0, 1)), np.ones(3))


def test_native_display_does_not_bridge_separate_layers():
    labels = np.zeros((5, 1, 1), dtype=int)
    labels[0] = labels[4] = 1
    meta = {'origin': np.zeros(3), 'spacing': np.ones(3)}
    quads, bodies = display_quads(labels, meta, np.ones(3))
    assert len(quads) == 12
    assert bodies[0]['display_block_count'] == 2
    assert not np.any((quads[:, :, 2] > 1) & (quads[:, :, 2] < 4))


@pytest.mark.parametrize('spacing', [
    (0., 1., 1.), (np.nan, 1., 1.), (1., 1.), (.5, 1., 1.), (1.5, 1., 1.),
])
def test_invalid_spacing_is_rejected(spacing):
    with pytest.raises(ValueError):
        grid_factor(np.ones(3), spacing)


def test_empty_reconstruction_is_rejected():
    with pytest.raises(ValueError):
        display_quads(np.zeros((2, 2, 2)),
                      {'origin': np.zeros(3), 'spacing': np.ones(3)}, np.ones(3))


def prediction_artifact(tmp_path):
    source = tmp_path / 'archived_prediction.npz'
    probability = np.full((2, 2, 2), .9)
    probability[0, 0, 1] = np.nan
    valid = np.zeros((2, 2, 2), dtype=bool)
    valid[0, 0, :2] = True
    np.savez(source, probability_raw=probability, valid_mask=valid,
             inference_domain_mask=np.ones_like(valid), origin=np.zeros(3),
             spacing=np.ones(3), x_coords=np.array([.5, 1.5]),
             y_coords=np.array([.5, 1.5]), z_coords=np.array([.5, 1.5]))
    return source


def test_reconstruction_uses_explicit_snapshot_and_finite_valid_mask(tmp_path, monkeypatch):
    source = prediction_artifact(tmp_path)
    original = source.read_bytes()
    expected = np.zeros((2, 2, 2), dtype=bool)
    expected[0, 0, 0] = True

    def extract(probability, meta, **kwargs):
        np.testing.assert_array_equal(kwargs['domain_mask'], expected)
        assert kwargs['threshold'] == .6
        return [], []

    outcome = ModelOutcome('test', 'predicted_component', 'computed')
    monkeypatch.setattr(gempy_voxel_comparison, 'extract_component_interfaces', extract)
    monkeypatch.setattr(gempy_voxel_comparison, '_model_family',
                        lambda pairs: (expected.astype(int), [outcome], {}, {}))
    labels, _, audit = gempy_voxel_comparison.reconstruct_prediction(source, 1, .6)
    assert audit['threshold_prediction_voxels'] == 1
    np.testing.assert_array_equal(labels, expected)
    assert source.read_bytes() == original


@pytest.mark.parametrize('status, details', [
    ('compute_failed', {}), ('computed', {'sampling': {'decimated': True}}),
])
def test_failed_or_decimated_reconstruction_is_not_published(tmp_path, monkeypatch, status, details):
    source = prediction_artifact(tmp_path)
    outcome = ModelOutcome('test', 'predicted_component', status, details=details)
    monkeypatch.setattr(gempy_voxel_comparison, 'extract_component_interfaces',
                        lambda *args, **kwargs: ([], []))
    monkeypatch.setattr(gempy_voxel_comparison, '_model_family',
                        lambda pairs: (np.ones((2, 2, 2)), [outcome], {}, {}))
    with pytest.raises(RuntimeError):
        gempy_voxel_comparison.reconstruct_prediction(source, 1, .6)
