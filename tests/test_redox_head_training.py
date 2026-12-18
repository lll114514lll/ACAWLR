import numpy as np
import torch

from ACAWLR.networks import AnisotropicVoxelBackbone3D
from ACAWLR.utils import ACAWLR_VoxelTrainer


def _small_model():
    return AnisotropicVoxelBackbone3D(
        geo_channels=3, base_channels=4, n_levels=1,
        n_coefficients=2, use_attention_fusion=False,
        n_lithologies=3)


def _redox_meta(shape):
    target = np.zeros(shape, dtype=np.int8)
    target[..., shape[-1] // 2:] = 1
    mask = np.ones(shape, dtype=bool)
    return {
        'all_channel_names': ['redox_index', 'lith_color_red', 'independent'],
        'redox': {
            'target_grid': target,
            'observed_mask': mask,
            'conflict_mask': np.zeros(shape, dtype=bool),
            'source_grid': np.ones(shape, dtype=np.uint8),
            'hole_code_grid': np.zeros(shape, dtype=np.int32),
            'class_names': ['reduced', 'oxidized'],
        },
    }


def test_redox_class_head_has_two_logits_and_masked_training_changes_only_head(tmp_path):
    shape = (8, 8, 8)
    model = _small_model()
    trainer = ACAWLR_VoxelTrainer(
        model, device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path))
    geo = np.random.RandomState(42).normal(size=(3, *shape)).astype(np.float32)
    meta = _redox_meta(shape)
    masked, hidden = trainer._redox_input_copy(geo, meta)
    assert hidden == ['redox_index', 'lith_color_red']
    assert np.all(masked[:2] == 0)
    assert np.any(geo[:2] != 0)

    before_backbone = {k: v.detach().clone() for k, v in model.geo_encoder.state_dict().items()}
    result = trainer.train_redox_class_head(
        geo, meta, geo, meta, n_epochs=2, patience=2)
    assert result['supported']
    assert result['trained']
    assert result['gradient_verified']
    assert result['parameter_changed']
    for key, value in model.geo_encoder.state_dict().items():
        assert torch.equal(value, before_backbone[key])
    prediction = trainer.predict_redox_grid(geo, meta)
    assert prediction['probability_reduced'].shape == shape
    assert prediction['probability_oxidized'].shape == shape
    assert np.allclose(
        prediction['probability_reduced'] + prediction['probability_oxidized'], 1.0,
        atol=1e-6)


def test_redox_training_fails_closed_for_single_class(tmp_path):
    shape = (8, 8, 8)
    model = _small_model()
    trainer = ACAWLR_VoxelTrainer(
        model, device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path))
    geo = np.zeros((3, *shape), dtype=np.float32)
    meta = _redox_meta(shape)
    meta['redox']['target_grid'][:] = 0
    result = trainer.train_redox_class_head(geo, meta, geo, meta, n_epochs=1)
    assert not result['trained']
    assert 'single_class' in result['reason']
