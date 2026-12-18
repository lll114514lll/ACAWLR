import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from ACAWLR.datasets import AugmentedTabularDataset
from ACAWLR.models import GeologicalGNNWR
from ACAWLR.oof_spatial_support import (
    PRIOR_COLUMNS, PRIOR_MASK_COLUMNS, SUPPORT_COLUMNS,
    Sheet7SoftReference, fold_spatial_support,
    shortcut_feature,
)
from ACAWLR import run_example


def control_frame():
    return pd.DataFrame({
        'mining_area': [1] * 4, 'hole_id': ['a', 'b', 'c', 'd'],
        'x': [0., 200., 0., 200.], 'y': [0., 0., 200., 200.],
        'z': [0.] * 4, 'target': [1., 0., 1., 0.],
    })


def soft_reference():
    return Sheet7SoftReference({
        'grid_x': np.array([0., 100., 200.]),
        'grid_y': np.array([0., 100., 200.]),
        'grid': np.full((3, 3), .9),
    })


def query_frame():
    return pd.DataFrame({
        'mining_area': [1] * 5, 'hole_id': ['query'] * 5,
        'x': [100., 0., 300., 100., 100.],
        'y': [100., 0., 100., 100., 100.],
        'z': [0., 0., 0., 300., -300.], 'target': [0.] * 5,
    }, index=[17, 8, 40, 1, 2])


def test_sheet7_only_between_controls_never_creates_labels_or_depth():
    query = query_frame()
    original = query.copy(deep=True)
    support = fold_spatial_support(
        control_frame(), query, ['x', 'y', 'z'], sheet7=soft_reference())
    assert support['aspnn_sheet7_available'].tolist() == [True, False, False, True, True]
    assert support['aspnn_sheet7_prior'].tolist() == [.9, .5, .5, .9, .9]
    assert 'target' not in support
    pd.testing.assert_frame_equal(query, original)
    np.testing.assert_allclose(
        support['aspnn_nearest_hole_xy_distance_m'].iloc[[0, 3, 4]], np.sqrt(20000))
    np.testing.assert_allclose(support['aspnn_nearest_hole_distance_m'],
                               support['aspnn_nearest_interval_distance_m'])
    np.testing.assert_allclose(
        support['aspnn_nearest_interval_distance_m'].iloc[[3, 4]], np.sqrt(110000))
    assert support['aspnn_nearest_z_distance_m'].iloc[3] == 300.
    assert support['aspnn_local_support_holes'].iloc[0] == 4


def test_fold_support_uses_fit_holes_only_and_not_query_targets():
    fit, query = control_frame(), query_frame()
    support = fold_spatial_support(fit, query, ['x', 'y', 'z'], sheet7=soft_reference())
    query['target'] = 1.
    pd.testing.assert_frame_equal(
        support, fold_spatial_support(fit, query, ['x', 'y', 'z'], sheet7=soft_reference()))
    reduced = fold_spatial_support(
        fit.iloc[:2], query, ['x', 'y', 'z'], sheet7=soft_reference())
    assert not reduced['aspnn_sheet7_available'].any()
    assert reduced['aspnn_local_support_holes'].iloc[0] == 2
    excluded = fold_spatial_support(
        fit, fit.iloc[:1], ['x', 'y', 'z'], exclude_same_hole=True)
    assert excluded['aspnn_nearest_hole_distance_m'].iloc[0] == 200.
    assert excluded['aspnn_local_support_holes'].iloc[0] == 3


def test_sheet7_retains_missing_coverage_and_descending_axes():
    reference = Sheet7SoftReference({
        'grid_x': [200., 100., 0.], 'grid_y': [200., 100., 0.],
        'grid': [[.9, .8, .7], [.6, np.nan, .4], [.3, .2, .1]],
    })
    values, covered, inside = reference.sample(np.array([[50., 50.], [250., 100.]]))
    assert not covered.any()
    assert inside.tolist() == [True, False]
    assert np.isnan(values).all()
    assert reference.metadata['resolution_xy_m'] == [100., 100.]
    assert reference.metadata['extent_xy'] == [0., 200., 0., 200.]
    assert not reference.metadata['source_independent']


def dual_dataset(scale_fn='minmax_scale', enable_noise=False):
    frame = control_frame()
    frame['feature'] = [1., 2., 3., 4.]
    frame['encoding'] = [10., 20., 30., 40.]
    frame['aspnn_prospect'] = [.2, .8, np.nan, .4]
    frame['aspnn_sheet7_prior'] = [.9, .1, .7, np.nan]
    frame['aspnn_prior_available'] = [True, True, False, True]
    frame['aspnn_sheet7_available'] = [True, True, True, np.nan]
    columns = PRIOR_COLUMNS + ['encoding'] + PRIOR_MASK_COLUMNS
    return AugmentedTabularDataset(
        frame, ['feature'], columns, 'target', ['x', 'y', 'z'],
        scale_fn=scale_fn, enable_noise=enable_noise)


@pytest.mark.parametrize('scale_fn', ['minmax_scale', 'standard_scale', None])
def test_dual_dataset_explicit_masks_unscaled_priors_and_targets(scale_fn):
    dataset = dual_dataset(scale_fn)
    batch = next(iter(DataLoader(dataset, batch_size=4)))
    assert len(batch) == 6
    assert batch[2].shape == (4, 1)
    torch.testing.assert_close(batch[3], torch.tensor([[.2, .9], [.8, .1], [.5, .7], [.4, .5]]))
    assert batch[4].dtype == torch.bool
    assert batch[4].tolist() == [[True, True], [True, True], [False, True], [True, False]]
    torch.testing.assert_close(batch[5], torch.tensor([[1.], [0.], [1.], [0.]]))
    _, _, transformed = dataset.apply_scale_to_new(dataset.dataframe)
    np.testing.assert_allclose(transformed, dataset.aniso_features)


def test_dual_dataset_rejects_missing_availability_column():
    dataset = dual_dataset()
    columns = [column for column in dataset.aniso_feature_columns
               if column != 'aspnn_sheet7_available']
    with pytest.raises(ValueError, match='dual prior columns missing'):
        AugmentedTabularDataset(dataset.dataframe, ['feature'], columns, 'target')


def test_dual_dataset_retains_training_noise_without_changing_priors(monkeypatch):
    monkeypatch.setattr('ACAWLR.datasets.inject_measurement_noise',
                        lambda features, spatial, *args, **kwargs: (features + 1., spatial + 2.))
    quiet, noisy = dual_dataset(enable_noise=False), dual_dataset(enable_noise=True)
    quiet_row, noisy_row = quiet[0], noisy[0]
    torch.testing.assert_close(noisy_row[0], quiet_row[0] + 1.)
    torch.testing.assert_close(noisy_row[1], quiet_row[1] + 2.)
    for column in range(2, 6):
        torch.testing.assert_close(noisy_row[column], quiet_row[column])


def test_sheet7_source_fingerprint_tracks_values_and_rejects_bad_grid():
    first = soft_reference()
    changed = Sheet7SoftReference({'grid_x': [0., 100., 200.],
                                  'grid_y': [0., 100., 200.],
                                  'grid': np.full((3, 3), .8)})
    assert first.metadata['source_fingerprint'] != changed.metadata['source_fingerprint']
    with pytest.raises(ValueError, match='matching YX'):
        Sheet7SoftReference({'grid_x': [0., 100.], 'grid_y': [0., 100.], 'grid': [[.5]]})


def test_malformed_sheet7_disables_only_soft_reference():
    split = {'uranium_ref': {'grid_x': [], 'grid_y': [], 'grid': []}}
    assert run_example._prior_support_reference(split) is None
    assert split['_sheet7_soft_disabled']


def test_raw_sheet7_points_preserve_missing_cells_and_are_order_invariant():
    points = pd.DataFrame({'X': [0., 100., 0., 100.], 'Y': [0., 0., 100., 100.],
                           'grid_code': [.2, .3, .4, np.nan]})
    reference = Sheet7SoftReference({'points': points})
    shuffled = Sheet7SoftReference({'points': points.iloc[::-1]})
    assert reference.source_fingerprint == shuffled.source_fingerprint
    _, available, inside = reference.sample(np.array([[100., 100.]]))
    assert inside.tolist() == [True]
    assert available.tolist() == [False]


def test_excel_exports_planar_priors_and_diagnostic_role(tmp_path):
    from ACAWLR.export_to_excel import export_all_to_excel
    from ACAWLR.utils import ProspectMetrics
    plane = run_example._predict_deployment_prior(
        control_frame(), query_frame().drop(columns='target'), ['x', 'y', 'z'],
        {'_sheet7_soft_reference': soft_reference()}, 1)
    plane['prediction'] = .4
    metric = ProspectMetrics(np.array([0, 1]), np.array([.2, .8]), mode='binary')
    result = {'plane_prediction_df': plane, 'metrics': metric, 'test_available': True,
              'test_metric_role': 'diagnostic_sheet7_assisted',
              'evaluation_role': 'diagnostic_sheet7_assisted',
              'preprocessing_audit': {'prior_mode': 'dual_spatial_sheet7_soft'},
              'plane_prior_audit': {'sheet7_available_fraction': .6}}
    output = tmp_path / 'dual_priors.xlsx'
    export_all_to_excel({1: result}, output_path=str(output))
    exported = pd.read_excel(output, sheet_name='area1_plane_predictions')
    assert set(PRIOR_COLUMNS + PRIOR_MASK_COLUMNS + SUPPORT_COLUMNS) <= set(exported.columns)
    assert len(exported) == len(plane)
    summary = pd.read_excel(output, sheet_name='评价指标汇总').iloc[0]
    assert summary['role'] == 'diagnostic'
    assert summary['evaluation_role'] == 'diagnostic_sheet7_assisted'


def test_shapley_conditions_on_both_priors_without_renaming_them_as_geology():
    from ACAWLR.visual.shapley_viz import compute_shapley_acawlr
    dataset = dual_dataset()
    model = GeologicalGNNWR(n_features=1, spatial_dim=3, aniso_feat_dim=1,
                            dense_layers=[4, 2], drop_out=0., n_priors=2)
    priors = dataset.aniso_features[:, dataset.prior_indices]
    masks = dataset.aniso_features[:, dataset.mask_indices].astype(bool)
    encoding = dataset.aniso_features[:, dataset.encoding_indices]
    values, baseline, names = compute_shapley_acawlr(
        model, dataset.X, dataset.spatial, feature_names=['feature'], n_samples=2,
        aniso_encoding=encoding, prior_probability=priors, prior_available=masks)
    with torch.no_grad():
        prediction = model(torch.tensor(dataset.X), torch.tensor(dataset.spatial),
                           torch.tensor(encoding), prior_probability=torch.tensor(priors),
                           prior_available=torch.tensor(masks)).numpy().flatten()
    assert values.shape == (4, 1)
    assert names == ['feature']
    np.testing.assert_allclose(values.sum(axis=1) + baseline, prediction, atol=1e-6)


def test_dual_prior_missing_branch_renormalizes_without_dilution():
    model = GeologicalGNNWR(n_features=1, spatial_dim=2, aniso_feat_dim=0,
                            dense_layers=[4, 2], drop_out=0., n_priors=2)
    model.eval()
    with torch.no_grad():
        for parameter in model.spatial_weight_net.parameters():
            parameter.zero_()
        model.prior_mix_logits.zero_()
        logits, parts = model(
            torch.zeros(4, 1), torch.zeros(4, 2),
            prior_probability=torch.tensor([[.2, .8]] * 4),
            prior_available=torch.tensor([[True, True], [True, False],
                                           [False, True], [False, False]]),
            return_logits=True, return_components=True)
    torch.testing.assert_close(torch.sigmoid(logits).flatten(), torch.tensor([.5, .2, .8, .5]))
    torch.testing.assert_close(parts['prior_weights'],
                               torch.tensor([[.5, .5], [1., 0.], [0., 1.], [0., 0.]]))


def test_fallback_keeps_original_order_and_schema_without_voxel_bridge(monkeypatch):
    frame = control_frame().iloc[[3, 0, 2, 1]].copy()
    frame.index = [20, 7, 7, 100]
    frame['row_id'] = ['r3', 'r0', 'r2', 'r1']
    frame['feature'] = [4., 1., 3., 2.]
    split = {'train_holes': {(1, 'a'), (1, 'b')},
             'val_holes': {(1, 'c')}, 'test_holes': {(1, 'd')},
             '_oof_deployment_models': {1: {'stale': True}}}

    def fail_prior(*args, **kwargs):
        raise ValueError('insufficient positive references')

    class BrokenBridge:
        def get_bridge(self):
            raise RuntimeError('voxel unavailable')

    monkeypatch.setattr(run_example, '_build_composite_hole_oof_prior', fail_prior)
    augmented, columns, bridge = run_example.augment_with_aspnn(
        frame, ['feature'], ['x', 'y', 'z'], BrokenBridge(), split)
    pd.testing.assert_frame_equal(augmented[frame.columns], frame)
    expected = {column for column in PRIOR_COLUMNS + PRIOR_MASK_COLUMNS + SUPPORT_COLUMNS
                if not shortcut_feature(column)}
    assert expected <= set(columns)
    assert set(SUPPORT_COLUMNS) <= set(augmented.columns)
    assert set(columns) <= set(augmented.columns)
    assert not augmented['aspnn_prior_available'].any()
    assert bridge is None
    assert 1 not in split['_oof_deployment_models']


def test_plane_deployment_uses_training_prior_not_voxel_or_query_labels(monkeypatch):
    from ACAWLR.spatial_proximity import WPCAProximityTransformer
    fit = control_frame()
    transformer = WPCAProximityTransformer(ndim=3).fit(
        fit.loc[fit.target > 0, ['x', 'y', 'z']].to_numpy(), groups=['a', 'c'])
    split = {'_sheet7_soft_reference': soft_reference(),
             '_oof_deployment_models': {1: {'transformer': transformer, 'model': object()}}}
    monkeypatch.setattr('ACAWLR.spatial_proximity.predict_proximity_probability',
                        lambda model, values: np.full(len(values), .3))
    query = query_frame().drop(columns='target')
    result = run_example._predict_deployment_prior(fit, query, ['x', 'y', 'z'], split, 1)
    assert result['aspnn_prospect'].eq(.3).all()
    assert result['aspnn_sheet7_available'].iloc[0]
    assert 'target' not in result
    empty = run_example._predict_deployment_prior(fit, query.iloc[:0], ['x', 'y', 'z'], split, 1)
    assert empty.empty
    assert set(PRIOR_COLUMNS + PRIOR_MASK_COLUMNS) <= set(empty.columns)


def test_successful_oof_preserves_rows_and_real_targets(monkeypatch):
    rows = []
    for hole in range(8):
        for segment in range(3):
            rows.append({
                'mining_area': 1, 'hole_id': f'H{hole}',
                'depth_from': segment * 10., 'depth_to': (segment + 1) * 10.,
                'x': hole * 100., 'y': (hole % 3) * 100.,
                'z': 500. - segment * 10., 'z_center_absolute': 500. - segment * 10.,
                'feature': float(hole + segment), 'target': float(segment == 0),
            })
    frame = pd.DataFrame(rows).sample(frac=1., random_state=42)
    split = {'train_holes': {(1, f'H{hole}') for hole in range(6)},
             'val_holes': {(1, 'H6')}, 'test_holes': {(1, 'H7')}}
    augmented, columns, _ = run_example.augment_with_aspnn(
        frame, ['feature'], ['x', 'y', 'z'], None, split)
    assert set(PRIOR_COLUMNS + PRIOR_MASK_COLUMNS) <= set(columns)
    pd.testing.assert_frame_equal(augmented[frame.columns], frame)
    assert augmented['aspnn_prior_available'].any()
    assert augmented['aspnn_prior_fallback_reason'].eq('').all()
    state = run_example._deployment_prior_state(split, 1)
    assert not state['uses_validation_test_labels']
    assert not state['uses_voxel_probability']
    assert not state['sheet7_creates_labels']


def test_dual_trainer_train_validate_predict_and_calibrate(tmp_path, monkeypatch):
    from ACAWLR.utils import ACAWLR_TabularTrainer
    monkeypatch.setattr('ACAWLR.utils._get_summary_writer', lambda: None)
    dataset = dual_dataset()
    loader = DataLoader(dataset, batch_size=4)
    model = GeologicalGNNWR(n_features=1, spatial_dim=3, aniso_feat_dim=1,
                            dense_layers=[4, 2], drop_out=0., n_priors=2)
    trainer = ACAWLR_TabularTrainer(
        model, device='cpu', scheduler=None, aniso_enabled=True,
        model_save_dir=str(tmp_path / 'checkpoints'), log_dir=str(tmp_path / 'logs'))
    train_loss, _ = trainer.train_epoch(loader)
    val_loss, _ = trainer.validate_epoch(loader)
    assert np.isfinite([train_loss, val_loss]).all()
    probability = trainer.predict(loader)
    assert probability.shape == (4, 1)
    np.testing.assert_allclose(dataset.y.flatten(), [1., 0., 1., 0.])
    assert ((probability >= 0) & (probability <= 1)).all()
    trainer.calibrate_threshold(loader)
