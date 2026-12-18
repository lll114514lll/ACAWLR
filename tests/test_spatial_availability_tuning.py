import numpy as np
import pandas as pd
import pytest

from ACAWLR import run_example
from ACAWLR.datasets import AugmentedTabularDataset
from ACAWLR.oof_spatial_support import (
    PHYSICAL_ENCODING_COLUMNS, PRIOR_COLUMNS, PRIOR_MASK_COLUMNS,
    fold_spatial_support, shortcut_feature,
)
from ACAWLR.spatial_proximity import WPCAProximityTransformer
from ACAWLR.spatial_tuning import select_spatial_parameters


def training_frame(holes=9):
    rows = []
    for hole in range(holes):
        for segment in range(4):
            rows.append({'mining_area': 1, 'hole_id': f'h{hole}',
                         'x': float(hole * 100), 'y': float(hole % 3 * 200),
                         'z': 100. - segment * 10, 'z_center_absolute': 100. - segment * 10,
                         'depth_from': float(segment * 10), 'depth_to': float((segment + 1) * 10),
                         'target': float(segment % 2), 'feature': float(segment + hole)})
    return pd.DataFrame(rows)


def test_shortcut_features_excluded_but_explicit_prior_masks_retained():
    frame = training_frame()
    flags = ['interface_available', 'interface_extrapolated', 'boundary_mask',
             'aspnn_sheet7_coverage', 'aspnn_sheet7_inside_extent', 'dist_to_interface_log']
    for flag in flags:
        frame[flag] = frame.target
    frame['aspnn_prior_available'] = True
    frame['aspnn_sheet7_available'] = True
    columns, config, audit = run_example._tabular_feature_contract(frame,
        ['feature'] + flags, {'use_geological': True, 'original_feat_cols': ['feature'] + flags,
                             'aspnn_cols': PRIOR_COLUMNS + PRIOR_MASK_COLUMNS + flags})
    assert not set(flags) & set(columns)
    assert set(PRIOR_MASK_COLUMNS) <= set(config['aspnn_cols'])
    assert audit['prior_availability_policy'] == 'fusion_only_not_residual_condition'
    assert audit['availability_shortcut_audit']
    assert all(item['positive_rate_available'] == 1 for item in audit['availability_shortcut_audit'])


@pytest.mark.parametrize('scale_fn', ['minmax_scale', 'standard_scale', None])
def test_physical_features_not_rescaled_and_coverage_not_in_encoding(scale_fn):
    frame = training_frame(3)
    frame['aspnn_prospect'] = .6
    frame['aspnn_sheet7_prior'] = .8
    frame['aspnn_prior_available'] = True
    frame['aspnn_sheet7_available'] = True
    frame['aspnn_sheet7_coverage'] = frame.target
    for column in PHYSICAL_ENCODING_COLUMNS:
        frame[column] = np.linspace(.05, .95, len(frame))
    columns = PRIOR_COLUMNS + PRIOR_MASK_COLUMNS + sorted(PHYSICAL_ENCODING_COLUMNS) + ['aspnn_sheet7_coverage']
    dataset = AugmentedTabularDataset(frame, ['feature'], columns, 'target',
                                     ['x', 'y', 'z'], scale_fn=scale_fn)
    assert len(dataset.encoding_indices) == len(PHYSICAL_ENCODING_COLUMNS)
    assert run_example._geological_aniso_feat_dim(columns) == len(dataset.encoding_indices)
    for index in dataset.physical_indices:
        np.testing.assert_allclose(dataset.aniso_features[:, index], frame[columns[index]])
    _, _, deployed = dataset.apply_scale_to_new(frame)
    np.testing.assert_allclose(deployed, dataset.aniso_features, atol=1e-7)


def test_independent_physical_scales_and_provenance_ignore_query_labels():
    fit = training_frame(4)
    query = training_frame(1).assign(hole_id='new', x=175., y=75., z=66.)
    base = fold_spatial_support(fit, query, ['x', 'y', 'z'])
    for parameter, field, value in [
            ('xy_bandwidth_m', 'aspnn_xy_kernel', 400.),
            ('z_bandwidth_m', 'aspnn_z_kernel', 40.),
            ('nearest_distance_scale_m', 'aspnn_nearest_hole_weight', 400.),
            ('local_radius_m', 'aspnn_local_support_weight', 100.),
            ('min_local_holes', 'aspnn_local_support_weight', 3)]:
        changed = fold_spatial_support(fit, query, ['x', 'y', 'z'], config={parameter: value})
        assert not np.allclose(base[field], changed[field]), parameter
    flipped = fold_spatial_support(fit, query.assign(target=1-query.target), ['x', 'y', 'z'])
    pd.testing.assert_frame_equal(base, flipped)
    assert not base.attrs['provenance']['uses_query_labels']
    assert len(base.attrs['provenance']['fit_groups']) == 4
    assert not any(shortcut_feature(name) for name in PHYSICAL_ENCODING_COLUMNS)


def test_physical_transform_roundtrip_and_xy_z_separation():
    points = np.array([[0., 0., 0.], [1000., 1000., 500.]])
    query = np.array([[40., 30., 5.]])
    base = WPCAProximityTransformer(3, physical_bandwidths=[100., 100., 10.]).fit(points)
    different_z = WPCAProximityTransformer(3, physical_bandwidths=[100., 100., 20.]).fit(points)
    first, second = base.transform(query), different_z.transform(query)
    np.testing.assert_allclose(first.values[:, :2], second.values[:, :2])
    assert first.values[0, 2] > second.values[0, 2]
    restored = WPCAProximityTransformer.from_state_dict(base.state_dict())
    np.testing.assert_allclose(restored.transform(query).values, first.values)


def test_coordinate_search_whole_holes_and_separate_candidates():
    frame = training_frame()
    calls = []

    def evaluate(fit, query, config, fold):
        assert not set(fit.hole_id) & set(query.hole_id)
        calls.append((set(fit.hole_id), set(query.hole_id)))
        ap = .5 + .1 * (config['xy_bandwidth_m'] == 400.) + .1 * (config['z_bandwidth_m'] == 5.)
        return {'ap': ap, 'auc': .6}

    config, audit = select_spatial_parameters(frame, evaluate, candidates={
        'xy_bandwidth_m': [200., 400.], 'z_bandwidth_m': [5., 20.]})
    assert config['xy_bandwidth_m'] == 400.
    assert config['z_bandwidth_m'] == 5.
    assert audit['status'] == 'selected'
    assert not audit['uses_outer_query_labels']
    assert calls and audit['trials']


def test_small_support_does_not_tune_on_outer_holdout():
    config, audit = select_spatial_parameters(training_frame(2),
        lambda *args: pytest.fail('insufficient support must not evaluate'))
    assert audit['status'] == 'insufficient_inner_support'
    assert not audit['trials']


def test_nested_gnnwr_tuning_executes_and_reuses_selected_deployment_contract(monkeypatch):
    def fit_stub(model, encoding, target, **kwargs):
        return {'model': model.eval()}

    monkeypatch.setattr('ACAWLR.spatial_proximity.fit_proximity_classifier', fit_stub)
    config, audit = run_example._select_fold_spatial_config(training_frame(9), ['x', 'y', 'z'], {
        'spatial_tuning_config': {'enabled': True, 'epochs': 1, 'feature_columns': ['feature'],
                                  'n_splits': 2, 'candidates': {'z_bandwidth_m': [20.]}}}, 42)
    assert audit['status'] == 'selected'
    assert len(audit['trials']) == 1
    assert len(audit['trials'][0]['fold_scores']) == 2
    assert config['z_bandwidth_m'] == 20.


def test_unproven_interface_and_masks_rejected_by_voxel_input_filter():
    from ACAWLR.voxel_prediction_support import _prediction_safe_feature_columns
    assert _prediction_safe_feature_columns(['feature', 'interface_available',
        'dist_to_interface_log', 'boundary_mask', 'aspnn_sheet7_coverage']) == ['feature']


def test_prior_masks_cannot_modulate_residual_weights():
    import torch
    from ACAWLR.models import GeologicalGNNWR
    model = GeologicalGNNWR(n_features=1, spatial_dim=3, aniso_feat_dim=1,
                            dense_layers=[4, 2], drop_out=0., n_priors=2).eval()
    with torch.no_grad():
        _, components = model(torch.ones(2, 1), torch.zeros(2, 3), torch.zeros(2, 1),
            prior_probability=torch.tensor([[.6, .9], [.6, .9]]),
            prior_available=torch.tensor([[True, True], [True, False]]),
            return_components=True)
    torch.testing.assert_close(components['residual_logit'][0], components['residual_logit'][1])
    assert components['prior_logit'][0] != components['prior_logit'][1]


def test_deployment_reuses_selected_support_parameters_and_geometry_policy(monkeypatch):
    from ACAWLR.spatial_proximity import ExtendedWPCAASPNN3D
    fit = training_frame(4)
    query = training_frame(1).assign(hole_id='heldout', x=175., y=75., z=66.)
    config = {'xy_bandwidth_m': 400., 'z_bandwidth_m': 5.,
              'local_radius_m': 100., 'nearest_distance_scale_m': 400.}
    fitted = {'transformer': WPCAProximityTransformer(3, physical_bandwidths=[400., 400., 5.]).fit(
                  fit[['x', 'y', 'z']].to_numpy()), 'model': ExtendedWPCAASPNN3D().eval(),
              'spatial_config': config, 'geometry_availability_inputs': False,
              'model_fingerprint': 'test'}
    monkeypatch.setattr('ACAWLR.spatial_proximity.predict_proximity_probability',
                        lambda model, encoding: np.full(len(encoding), .6))
    info = {'_oof_deployment_models': {1: fitted}}
    deployed = run_example._predict_deployment_prior(fit, query, ['x', 'y', 'z'], info, 1)
    expected = fold_spatial_support(fit, query, ['x', 'y', 'z'], config=config)
    for column in PHYSICAL_ENCODING_COLUMNS:
        np.testing.assert_allclose(deployed[column], expected[column])
    state = run_example._deployment_prior_state(info, 1)
    assert state['spatial_config'] == config
    assert not state['geometry_availability_inputs']
    assert not state['uses_validation_test_labels']


def test_oof_outer_query_label_changes_do_not_change_prior_or_selection(monkeypatch):
    frame = training_frame(8)
    split = {'schema_version': 2, 'train_holes': {(1, f'h{hole}') for hole in range(6)},
             'val_holes': {(1, 'h6')}, 'test_holes': {(1, 'h7')}}
    captured = []

    def select(fit, columns, info, seed):
        assert not set(fit.hole_id) & {'h6', 'h7'}
        captured.append(set(fit.hole_id))
        from ACAWLR.oof_spatial_support import DEFAULT_SUPPORT_CONFIG
        return dict(DEFAULT_SUPPORT_CONFIG), {'status': 'disabled'}

    monkeypatch.setattr(run_example, '_select_fold_spatial_config', select)
    monkeypatch.setattr('ACAWLR.spatial_proximity.fit_proximity_classifier',
                        lambda model, encoding, target, **kwargs: {'model': model.eval()})
    monkeypatch.setattr('ACAWLR.spatial_proximity.predict_proximity_probability',
                        lambda model, encoding: np.asarray(encoding)[:, 0] * .2 + .5)
    first, _ = run_example._build_composite_hole_oof_prior(frame, dict(split), ['x', 'y', 'z'])
    changed = frame.copy()
    heldout = changed.hole_id.isin(['h6', 'h7'])
    changed.loc[heldout, 'target'] = 1. - changed.loc[heldout, 'target']
    second, _ = run_example._build_composite_hole_oof_prior(changed, dict(split), ['x', 'y', 'z'])
    for column in ['aspnn_prospect', 'aspnn_prior_model_fingerprint',
                   'aspnn_xy_kernel', 'aspnn_z_kernel']:
        np.testing.assert_array_equal(first[column], second[column])
    assert captured
