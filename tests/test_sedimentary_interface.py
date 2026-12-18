import copy

import numpy as np
import pandas as pd
import pytest
import torch

from ACAWLR.sedimentary_interface import (
    CHANNELS, SedimentaryInterface, append_voxel_fields, contact_points,
    experiment_config, geometry_loss, select_contact_horizon,
)
from ACAWLR.voxel_prediction_config import resolve_training_config
from ACAWLR.voxel_prediction_data import VoxelPatchDataset


def lithology_frame(area=2):
    records = []
    for index, (east, north) in enumerate(((0., 0.), (200., 0.), (0., 200.), (200., 200.))):
        for start, stop, rock in ((0., 50., '砂岩'), (50., 100., '泥岩')):
            records.append(dict(hole_id=f'h{index}', mining_area=area, x=east, y=north,
                elevation=100., depth_from=start, depth_to=stop, rock_type=rock,
                mineralized=index % 2, target=index % 2))
    return pd.DataFrame(records)


@pytest.fixture(scope='module')
def flat_interface():
    pytest.importorskip('gempy')
    return SedimentaryInterface.fit(lithology_frame(),
        {'enabled': True, 'resolution': (8, 8, 12)}, bounds=[[-10, 210], [-10, 210], [0, 100]])


def test_gempy_metric_distance_normals_area2_confidence(flat_interface):
    sampled = flat_interface.sample([[100., 100., 45.], [100., 100., 50.], [100., 100., 55.]])
    np.testing.assert_allclose(sampled[:, 0], [-5., 0., 5.], atol=.02)
    np.testing.assert_allclose(sampled[:, 1], np.abs(sampled[:, 0]))
    np.testing.assert_allclose(sampled[:, 2:5], [[0., 0., 1.]] * 3, atol=.01)
    assert np.all((sampled[:, 6] > 0) & (sampled[:, 6] <= .5))
    state = copy.deepcopy(flat_interface.state)
    state['area'] = '1'
    full_weight = SedimentaryInterface(state).sample([[100., 100., 50.]])
    assert sampled[1, 6] == pytest.approx(full_weight[0, 6] * .5)
    outside = flat_interface.sample([[-5., 100., 50.], [500., 500., 50.]])
    assert np.all(outside[:, 6] == 0) and np.all(outside[:, 7] == 1)


def test_contact_geometry_never_uses_mineralization_labels():
    frame = lithology_frame()
    original = contact_points(frame)
    frame['target'] = 99
    frame['mineralized'] = -1
    pd.testing.assert_frame_equal(original, contact_points(frame))
    assert len(select_contact_horizon(frame)) == 4
    with pytest.raises(ValueError, match='sufficient'):
        select_contact_horizon(frame[frame.hole_id.isin(['h0', 'h1'])])


def grid_meta():
    names = ['feature', 'interface_available', 'thickness']
    return {'x_coords': np.array([50., 100., 150.]), 'y_coords': np.array([50., 100., 150.]),
            'z_coords': np.array([40., 50., 60.]), 'shape': (3, 3, 3),
            'all_channel_names': names, 'core_channel_names': names[:2],
            'channel_slices': {'core': slice(0, 2), 'derived': slice(2, 2),
                               'thickness': slice(2, 3), 'lith_thick': slice(3, 3)}}


def test_append_schema_preserves_targets_and_thickness(flat_interface):
    target = np.arange(27).reshape(3, 3, 3).astype(np.float32)
    geo = np.ones((3, 3, 3, 3), np.float32)
    geo[2] = 42.
    meta = grid_meta()
    meta['padding_mask'] = np.zeros_like(target, bool)
    meta['padding_mask'][-1] = True
    result, unchanged, info = append_voxel_fields((geo, target, meta), flat_interface)
    assert unchanged is target
    assert result.shape[0] == 10
    assert info['all_channel_names'].count('interface_available') == 1
    np.testing.assert_array_equal(result[info['name_to_idx']['thickness']], geo[2])
    assert info['channel_slices']['thickness'] == slice(9, 10)
    assert np.all(info['sedimentary_constraint_fields']['interface_confidence'][-1] == 0)
    assert not info['sedimentary_interface']['uses_mineralization_labels']
    raw = info['sedimentary_constraint_fields']['interface_distance_signed']
    confidence = info['sedimentary_constraint_fields']['interface_confidence']
    np.testing.assert_allclose(result[info['name_to_idx']['interface_distance_signed']],
                               np.tanh(raw / 20.) * confidence)


def loss_fields(confidence=1.):
    shape = (1, 2, 2, 2)
    fields = {name: torch.zeros(shape) for name in CHANNELS}
    fields['interface_confidence'].fill_(confidence)
    fields['interface_normal_z'].fill_(1.)
    fields['interface_distance_signed'][:, 0] = -1.
    fields['interface_distance_signed'][:, 1] = 1.
    return fields


def test_losses_confidence_scaling_tangent_and_weak_crossing():
    logits = torch.tensor([[[[[-1., 1.], [-1., 1.]], [[1., 1.], [1., 1.]]]]], requires_grad=True)
    config = {'enabled': True, 'tangent_weight': .1, 'cross_weight': .01}
    full = geometry_loss(logits, loss_fields(), config)
    half = geometry_loss(logits, loss_fields(.5), config)
    assert half.item() == pytest.approx(full.item() * .5)
    assert geometry_loss(logits, loss_fields(0.), config).item() == 0
    assert geometry_loss(logits, loss_fields(), {'enabled': False}).item() == 0
    full.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    homogeneous = torch.full_like(logits, -5., requires_grad=True)
    assert geometry_loss(homogeneous, loss_fields(), config).item() == 0


def test_geometry_patch_does_not_create_layer_positive_labels(flat_interface):
    shape = (6, 6, 6)
    fields = {name: np.ones(shape, np.float32) for name in CHANNELS}
    target = np.zeros(shape, np.float32)
    observed = np.zeros(shape, bool)
    observed[:, 2, 2] = True
    dataset = VoxelPatchDataset(np.ones((1,) + shape, np.float32), target,
        patch_sizes=[shape], n_samples=2, valid_mask=np.ones(shape, bool),
        enable_noise=False, classification_observation_mask=observed,
        thickness_fraction_target=target, thickness_m_target=target,
        thickness_observation_mask=observed, sedimentary_fields=fields)
    patch = dataset[0]
    assert len(patch) == 9 and not patch[8]['layer_mask'].any()
    assert not patch[8]['protected_gap'].any() and not patch[1].any()
    assert set(patch[8]['sedimentary']) == set(CHANNELS) | {'observed_positive'}
    assert patch[8]['sedimentary']['interface_confidence'].dtype == torch.float32


def test_configuration_default_off_validation(monkeypatch):
    monkeypatch.delenv('ACAWLR_SEDIMENTARY_EXPERIMENT', raising=False)
    assert not experiment_config()['enabled']
    assert not resolve_training_config()['sedimentary_interface']['enabled']
    monkeypatch.setenv('ACAWLR_SEDIMENTARY_EXPERIMENT', '1')
    assert experiment_config()['enabled']
    assert resolve_training_config()['sedimentary_interface']['enabled']
    resolved = resolve_training_config({'sedimentary_interface': {'enabled': False,
                                                                 'area2_weight': .25}})
    assert not resolved['sedimentary_interface']['enabled']
    assert resolved['sedimentary_interface']['area2_weight'] == .25
    assert resolved['sedimentary_interface']['support_radius_m'] > 0
    assert not experiment_config({'enabled': False})['enabled']
    for settings in ({'area2_weight': 2}, {'tangent_weight': -1}, {'min_holes': 2}):
        with pytest.raises(ValueError):
            experiment_config(settings)
        with pytest.raises(ValueError):
            resolve_training_config({'sedimentary_interface': settings})


def test_cross_loss_preserves_observed_positive_connections():
    logits = torch.full((1, 1, 2, 2, 2), 3., requires_grad=True)
    fields = loss_fields()
    config = {'enabled': True, 'tangent_weight': 0., 'cross_weight': .01}
    assert geometry_loss(logits, fields, config).item() > 0
    fields['observed_positive'] = torch.ones((1, 2, 2, 2), dtype=torch.bool)
    assert geometry_loss(logits, fields, config).item() == 0


def test_oof_geometry_fit_restricts_source_to_fit_holes(monkeypatch):
    from ACAWLR import run_example
    frame = lithology_frame()
    frame['z'] = frame.elevation - (frame.depth_from + frame.depth_to) / 2
    frame['target'] = (frame.depth_from > 0).astype(np.float32)
    query = frame[frame.hole_id.eq('h3')].copy()
    fit = frame[~frame.hole_id.eq('h3')].copy()
    captured = {}

    class FakeInterface:
        state = {'fingerprint': 'fold_geometry'}

        @classmethod
        def fit(cls, source, config):
            captured['holes'] = set(source.hole_id)
            return cls()

        def prior_features(self, points, include_availability=True):
            return np.zeros((len(points), 8), np.float32)

    def train(model, encoding, target, **kwargs):
        captured['encoding'] = encoding
        captured['target'] = target.copy()
        return {'model': model}

    monkeypatch.setattr('ACAWLR.sedimentary_interface.SedimentaryInterface', FakeInterface)
    monkeypatch.setattr('ACAWLR.spatial_proximity.fit_proximity_classifier', train)
    monkeypatch.setattr('ACAWLR.spatial_proximity.predict_proximity_probability',
                        lambda model, encoding: np.full(len(encoding), .4))
    result = run_example._fit_fold_local_proximity_prior(fit, query, ['x', 'y', 'z'],
        sedimentary_config={'enabled': True}, sedimentary_source=frame)
    assert captured['holes'] == {'h0', 'h1', 'h2'}
    assert captured['encoding'].shape[1] == 11
    np.testing.assert_array_equal(captured['target'], fit.target.to_numpy(np.float32))
    assert result['encoding'].shape[1] == 3
    assert result['model'].input_dim == 11


def test_unavailable_geometry_has_zero_confidence_and_consistent_schema():
    geo, target = np.ones((3, 3, 3, 3), np.float32), np.zeros((3, 3, 3), np.float32)
    result, unchanged, meta = append_voxel_fields((geo, target, grid_meta()), None)
    assert unchanged is target and result.shape[0] == len(meta['all_channel_names'])
    assert np.all(meta['sedimentary_constraint_fields']['interface_confidence'] == 0)
    assert np.all(meta['sedimentary_constraint_fields']['interface_extrapolated'] == 1)


def test_gempy_tilted_contact_preserves_xyz_axis_order():
    pytest.importorskip('gempy')
    frame = lithology_frame()
    frame['elevation'] += .1 * frame.x + .2 * frame.y
    model = SedimentaryInterface.fit(frame, {'enabled': True, 'resolution': (8, 8, 16),
                                            'correlation_tolerance_m': 80.},
        bounds=[[-10, 210], [-10, 210], [0, 160]])
    sampled = model.sample([[100., 100., 80.], [100., 100., 90.]])
    expected_normal = np.array([-.1, -.2, 1.]) / np.sqrt(1.05)
    np.testing.assert_allclose(sampled[:, 2:5], np.tile(expected_normal, (2, 1)), atol=.02)
    assert sampled[0, 0] == pytest.approx(0, abs=.03)
    assert sampled[1, 0] == pytest.approx(10. / np.sqrt(1.05), abs=.05)


def test_actual_backbone_trains_one_geometry_patch(tmp_path):
    from torch.utils.data import DataLoader
    from ACAWLR.utils import ACAWLR_VoxelTrainer
    from ACAWLR.voxel_prediction_pipeline import VoxelPredictionPipeline
    shape = (6, 6, 6)
    target = np.zeros(shape, np.float32)
    target[:2] = 1.
    fields = {name: values[0].numpy() for name, values in loss_fields().items()}
    fields = {name: np.resize(values, shape) for name, values in fields.items()}
    observed = np.ones(shape, bool)
    dataset = VoxelPatchDataset(np.random.RandomState(2).normal(size=(1,) + shape).astype(np.float32),
        target, patch_sizes=[shape], n_samples=2, valid_mask=observed,
        enable_noise=False, classification_observation_mask=observed,
        thickness_fraction_target=target, thickness_m_target=target * 5,
        thickness_observation_mask=observed, sedimentary_fields=fields)
    pipeline = VoxelPredictionPipeline(['feature'], base_channels=4, n_levels=1, n_coefficients=2,
        training_config={'sedimentary_interface': {'enabled': False}}, device='cpu')
    model = pipeline._make_model(1, use_attention_fusion=False, use_checkpoint=False,
                                 voxel_spacing=(25., 25., 5.))
    trainer = ACAWLR_VoxelTrainer(model, device=torch.device('cpu'), scheduler=None,
        enable_conservation=False, model_save_dir=str(tmp_path), log_dir=str(tmp_path / 'logs'),
        thickness_dz=5., thickness_loss_weight=.1)
    trainer.sedimentary_config = experiment_config({'enabled': True})
    loss = trainer.train_epoch(DataLoader(dataset, batch_size=2))
    assert np.isfinite(loss)
    assert trainer.last_train_loss_components['sedimentary_geometry'] > 0


def test_deployment_geometry_checkpoint_roundtrip(flat_interface):
    import torch
    from ACAWLR.run_example import _deployment_prior_state
    from ACAWLR.spatial_proximity import GeologicalProximityASPNN, WPCAProximityTransformer
    points = np.array([[0., 0., 40.], [200., 0., 45.], [0., 200., 55.], [200., 200., 60.]])
    transformer = WPCAProximityTransformer(ndim=3).fit(points, groups=['h0', 'h1', 'h2', 'h3'])
    fitted = {'transformer': transformer, 'model': GeologicalProximityASPNN(seed=42),
              'sedimentary_interface': flat_interface, 'model_fingerprint': 'roundtrip'}
    state = _deployment_prior_state({'_oof_deployment_models': {2: fitted}}, 2)
    assert state['prior_input_dim'] == 11 and not state['uses_validation_test_labels']
    restored_geometry = SedimentaryInterface(state['sedimentary_interface_state'])
    np.testing.assert_allclose(restored_geometry.sample(points), flat_interface.sample(points))
    model = GeologicalProximityASPNN(seed=0)
    model.load_state_dict(state['model_state_dict'])
    model.eval()
    fitted['model'].eval()
    encoding = torch.zeros(4, 11)
    torch.testing.assert_close(model(encoding), fitted['model'](encoding))
