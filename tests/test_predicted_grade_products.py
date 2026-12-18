import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel, write_voxel_excel
from ACAWLR.utils import ACAWLR_VoxelTrainer
from ACAWLR.visual.grade_viz import plot_orebody_grade_3d


class GradeProbe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Conv3d(1, 2, 1)
        self.pred_head = torch.nn.Conv3d(2, 1, 1)
        self.grade_head = torch.nn.Sequential(torch.nn.Conv3d(5, 2, 1))

    def encode_combined(self, features, spatial_coords=None):
        return self.encoder(features), None


def inputs(shape=(4, 4, 4)):
    support = np.zeros(shape, dtype=bool)
    support[1, 1, 1] = True
    domain = np.ones(shape, dtype=bool)
    domain[-1] = False
    meta = {
        'grade_supported': True,
        'grade_target_grid': np.full(shape, .01, dtype=np.float32),
        'grade_support_weight': support.astype(np.float32),
        'grade_observed_mask': support,
        'valid_mask': support.copy(), 'inference_domain_mask': domain,
        'padding_mask': ~domain,
        'grade_prior': np.zeros(shape, dtype=np.float32),
        'grade_prior_support': np.zeros(shape, dtype=np.float32),
        'grade_prior_distance_m': np.ones(shape, dtype=np.float32),
    }
    return meta


def cached_prediction():
    trainer = object.__new__(ACAWLR_VoxelTrainer)
    trainer.model = GradeProbe()
    meta = inputs()
    result = trainer._grade_prediction_from_cache(
        torch.zeros(1, 2, 4, 4, 4), torch.zeros(1, 1, 4, 4, 4),
        torch.zeros(1, 3, 4, 4, 4), meta)
    result['supported'] = True
    return result, meta


def test_model_prediction_is_distinct_from_observed_support_without_padding():
    result, meta = cached_prediction()
    assert np.isfinite(result['conditional_grade_pct']).sum() == 1
    assert np.isfinite(result['predicted_conditional_grade_pct']).sum() == 48
    assert np.isnan(result['predicted_conditional_grade_pct'][-1]).all()
    assert result['grade_prediction_extrapolated_mask'].sum() == 47
    assert np.array_equal(result['grade_valid_mask'], meta['grade_observed_mask'])
    assert result['grade_semantics'] == 'support_only_observed_assay'
    assert result['grade_prediction_semantics'] == 'model_prediction_including_unvalidated_extrapolation'


def test_grade_fields_roundtrip_excel_preserves_missing_values_and_masks(tmp_path):
    result, grade_meta = cached_prediction()
    meta = {
        'x_coords': np.arange(4) * 50. + 25.,
        'y_coords': np.arange(4) * 50. + 25.,
        'z_coords': np.arange(4) * 5. + 2.5,
        'inference_domain_mask': grade_meta['inference_domain_mask'],
        'padding_mask': grade_meta['padding_mask'],
    }
    probability = np.full((4, 4, 4), .8)
    path = tmp_path / 'predicted_grade.xlsx'
    write_voxel_excel(path, probability, meta, 1, grade_result=result)
    loaded = load_area_volume_from_excel(1, path)
    for field in ('conditional_grade_pct', 'predicted_conditional_grade_pct',
                  'grade_prediction_valid_mask', 'grade_prediction_extrapolated_mask'):
        np.testing.assert_allclose(loaded[field], result[field], equal_nan=True)
    assert np.isnan(loaded['conditional_grade_pct'][0, 0, 0])
    assert loaded['predicted_conditional_grade_pct'][0, 0, 0] > 0


def test_predicted_figure_uses_distinct_semantics_and_shared_geometry(tmp_path):
    result, _ = cached_prediction()
    probability = np.full((4, 4, 4), .8)
    body = np.zeros_like(probability, dtype=bool)
    body[:3, 1:3, 1:3] = True
    meta = {'spacing': (50., 50., 5.), 'origin': (0., 0., 0.),
            'x_coords': np.arange(4) * 50. + 25.,
            'y_coords': np.arange(4) * 50. + 25.,
            'z_coords': np.arange(4) * 5. + 2.5}
    predicted = dict(result)
    predicted['conditional_grade_pct'] = result['predicted_conditional_grade_pct']
    predicted['grade_semantics'] = result['grade_prediction_semantics']
    predicted['source_excel'] = 'prediction.xlsx'
    figure = plot_orebody_grade_3d(
        probability, meta, body_mask=body, grade_result=predicted,
        grade_support_mask=result['grade_prediction_valid_mask'],
        save_path=str(tmp_path / 'predicted.png'))
    audit = figure._acawlr_orebody
    assert audit['body_voxels'] == int(body.sum())
    assert audit['n_grade_faces'] > 0
    assert audit['grade_semantics'] == 'model_prediction_including_unvalidated_extrapolation'
    assert audit['source_excel'] == 'prediction.xlsx'
    plt.close(figure)


def test_trained_grade_checkpoint_preserves_frozen_backbone_and_predictions(tmp_path):
    torch.manual_seed(33)
    trainer = ACAWLR_VoxelTrainer(
        GradeProbe(), device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path), log_dir=str(tmp_path / 'logs'))
    features = np.zeros((1, 4, 4, 4), dtype=np.float32)
    trainer.model._direction_prior = torch.tensor([[0., -1., 0.]])
    before = {name: value.clone() for name, value in trainer.model.state_dict().items()
              if not name.startswith('grade_head.')}
    result = trainer.train_grade_head(features, inputs(), n_epochs=2, patience=1)
    assert result['supported']
    checkpoint = torch.load(result['grade_checkpoint_path'], map_location='cpu', weights_only=False)
    torch.testing.assert_close(checkpoint['direction_prior'], trainer.model._direction_prior)
    assert checkpoint['grade_training']['observed_voxels'] == 1
    for name, value in before.items():
        torch.testing.assert_close(checkpoint['model_state_dict'][name], value, rtol=0, atol=0)
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(checkpoint['model_state_dict'][name], value)
    if trainer.writer is not None:
        trainer.writer.close()


def test_no_grade_updates_does_not_publish_untrained_grade(tmp_path):
    trainer = ACAWLR_VoxelTrainer(
        GradeProbe(), device=torch.device('cpu'), enable_conservation=False,
        model_save_dir=str(tmp_path), log_dir=str(tmp_path / 'logs'))
    result = trainer.train_grade_head(np.zeros((1, 4, 4, 4), dtype=np.float32),
                                      inputs(), n_epochs=0)
    assert not result['supported']
    assert result['reason'] == 'grade_training_no_finite_updates'
    assert not (tmp_path / 'grade_head_model.pt').exists()
    if trainer.writer is not None:
        trainer.writer.close()
