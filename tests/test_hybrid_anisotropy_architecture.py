import numpy as np
import pandas as pd
import pytest
import torch

from ACAWLR.model_comparison import (
    BalancedCompositeHoleKFold,
    NestedOOFComparison,
    build_interval_contract,
    interval_metrics,
    paired_cluster_bootstrap,
    select_default_arm,
)
from ACAWLR.models import ACAWLR_Tabular, GeologicalGNNWR
from ACAWLR.datasets import PriorAwareTabularDataset
from ACAWLR.networks import ASPNN, AnisotropicVoxelBackbone3D
from ACAWLR.spatial_proximity import (
    ExtendedWPCAASPNN3D,
    PaperASPNN2D,
    WPCAProximityTransformer,
    fit_proximity_classifier,
    predict_proximity_probability,
)


def _contract(n_holes=8):
    rows = []
    for hole in range(n_holes):
        for segment in range(4):
            rows.append({
                'mining_area': 1 + hole % 2,
                'hole_id': f'H{hole}',
                'depth_from': segment * 10.0,
                'depth_to': (segment + 1) * 10.0,
                'x': 1000.0 + hole * 25.0,
                'y': 2000.0 + (hole % 3) * 35.0,
                'z_center_absolute': 500.0 - segment * 10.0,
                'target': float((hole + segment) % 3 == 0),
            })
    return build_interval_contract(pd.DataFrame(rows))


def test_voxel_backbone_legacy_alias():
    assert ASPNN is AnisotropicVoxelBackbone3D


def test_paper_and_extended_layer_widths():
    paper = PaperASPNN2D()
    extended = ExtendedWPCAASPNN3D()
    paper_linear = [m for m in paper.modules() if isinstance(m, torch.nn.Linear)]
    extended_linear = [m for m in extended.modules() if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in paper_linear] == [
        (2, 16), (16, 8), (8, 4), (4, 1)]
    assert [(m.in_features, m.out_features) for m in extended_linear] == [
        (3, 16), (16, 8), (8, 4), (4, 1)]
    assert paper.metadata['activation_source'] == 'GNNWR_SWNN_reference_assumption'


def test_fold_local_proximity_classifier_smoke():
    x = np.array([[0.0, 0.0], [0.2, 0.1], [2.0, 2.0], [2.2, 2.1]], dtype=np.float32)
    y = np.array([1, 1, 0, 0], dtype=np.float32)
    fitted = fit_proximity_classifier(
        PaperASPNN2D(seed=7), x, y, n_epochs=2, patience=2,
        batch_size=4, device=torch.device('cpu'), seed=7)
    probability = predict_proximity_probability(fitted['model'], x,
                                                device=torch.device('cpu'))
    assert probability.shape == (4,)
    assert np.isfinite(probability).all()
    assert np.all((probability >= 0) & (probability <= 1))


def test_wpca_is_translation_and_row_order_stable():
    points = np.array([[0., 0.], [2., 1.], [4., 2.], [6., 4.]])
    groups = np.array(['a', 'b', 'c', 'd'], dtype=object)
    query = np.array([[3., 1.5]])
    first = WPCAProximityTransformer(2).fit(points, groups=groups)
    shifted = WPCAProximityTransformer(2).fit(points[::-1] + [1000., 5000.], groups=groups[::-1])
    a = first.transform(query)
    b = shifted.transform(query + [1000., 5000.])
    assert np.allclose(a.values, b.values, atol=1e-6)
    assert np.allclose(first.eigenvalues_, shifted.eigenvalues_)


def test_wpca_excludes_entire_query_hole():
    points = np.array([[0., 0.], [10., 0.], [20., 0.]])
    groups = np.array(['a', 'b', 'c'], dtype=object)
    model = WPCAProximityTransformer(2).fit(points, groups=groups)
    included = model.transform([[0., 0.]], groups=['a'])
    excluded = model.transform([[0., 0.]], groups=['a'], exclude_same_group=True)
    assert included.nearest_distance[0] == pytest.approx(0.0)
    assert excluded.nearest_distance[0] > 0
    assert excluded.support_count[0] == 2


def test_three_dimensional_wpca_uses_elevation():
    points = np.array([[1000., 2000., 500.], [1020., 2020., 450.], [1050., 2010., 400.]])
    model = WPCAProximityTransformer(3).fit(points, groups=['a', 'b', 'c'])
    assert model.axes_.shape == (3, 3)
    assert model.scales_.shape == (3,)
    assert np.all(model.scales_ > 0)
    assert model.state_dict()['schema'].startswith('extended-wpca')


def test_gnnwr_prior_logit_residual_contract():
    model = GeologicalGNNWR(n_features=2, spatial_dim=2, aniso_feat_dim=0,
                            dense_layers=[4, 2], drop_out=0.0, n_priors=1)
    model.eval()
    x = torch.zeros(3, 2)
    conditions = torch.zeros(3, 2)
    prior = torch.tensor([[0.2], [0.5], [0.8]])
    with torch.no_grad():
        for parameter in model.spatial_weight_net.parameters():
            parameter.zero_()
        logits, parts = model(x, conditions, weight_conditions=conditions,
                              prior_probability=prior, return_logits=True,
                              return_components=True)
    assert torch.allclose(parts['residual_logit'], torch.zeros_like(logits))
    assert torch.allclose(logits, torch.logit(prior), atol=1e-6)
    assert torch.allclose(torch.sigmoid(logits), prior, atol=1e-6)


def test_gnnwr_dual_prior_is_convex_in_logit_space():
    model = GeologicalGNNWR(n_features=1, spatial_dim=1, aniso_feat_dim=0,
                            dense_layers=[2, 2], drop_out=0.0, n_priors=2)
    model.eval()
    x = torch.zeros(1, 1); c = torch.zeros(1, 1)
    with torch.no_grad():
        for parameter in model.spatial_weight_net.parameters():
            parameter.zero_()
        model.prior_mix_logits.zero_()
        logits, parts = model(x, c, weight_conditions=c,
                              prior_probability=torch.tensor([[0.2, 0.8]]),
                              return_logits=True, return_components=True)
    assert logits.item() == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(parts['prior_weights'], torch.tensor([0.5, 0.5]))


def test_model_contracts_reject_unknown_modes_and_disabled_priors():
    with pytest.raises(ValueError, match='Unsupported ACAWLR_Tabular mode'):
        ACAWLR_Tabular(n_features=1, mode='unknown')
    with pytest.raises(ValueError, match='Unsupported GeologicalGNNWR mode'):
        GeologicalGNNWR(n_features=1, mode='unknown')

    model = GeologicalGNNWR(n_features=1, n_priors=0)
    assert model.anchor_scale.requires_grad is False
    with pytest.raises(ValueError, match='n_priors=0'):
        model(torch.zeros(1, 1), torch.zeros(1, 3),
              prior_probability=torch.tensor([[0.5]]))


def test_prior_aware_dataset_never_scales_probability():
    frame = _contract().frame.copy()
    frame['prior'] = np.linspace(0.2, 0.8, len(frame))
    frame['prior_ok'] = True
    train = PriorAwareTabularDataset(
        frame, ['x'], 'target', condition_columns=['y', 'z_center_absolute'],
        prior_columns=['prior'], prior_available_columns=['prior_ok'])
    assert np.allclose(train.prior_probability[:, 0], frame['prior'])
    other = frame.copy(); other['x'] += 10_000; other['prior'] = 0.37
    val = PriorAwareTabularDataset(
        other, ['x'], 'target', condition_columns=['y', 'z_center_absolute'],
        prior_columns=['prior'], prior_available_columns=['prior_ok'],
        fitted_state=train.scaling_state)
    assert np.allclose(val.prior_probability[:, 0], 0.37)


def test_nested_oof_builder_covers_rows_without_group_leakage():
    contract = _contract()
    runner = NestedOOFComparison(outer_splits=3, inner_splits=2,
                                 mode='dry_run')
    def builder(fit_df, query_df, context):
        fit_groups = set(zip(fit_df.mining_area,
                             fit_df.hole_id.astype(str).str.casefold()))
        query_groups = set(zip(query_df.mining_area,
                               query_df.hole_id.astype(str).str.casefold()))
        assert fit_groups.isdisjoint(query_groups)
        return {'prior_probability': np.full(len(query_df), .4, dtype=np.float32),
                'prior_available': np.ones(len(query_df), dtype=bool),
                'fit_group_hash': str(context['outer_fold'])}
    result = runner.build_prior_oof(contract, 'synthetic_oof', builder)
    assert len(result['outer_oof']) == len(contract.frame)
    assert result['outer_oof']['row_id'].is_unique
    assert set(result['outer_oof']['prior_kind']) == {'synthetic_oof'}


def test_grouped_nested_manifest_has_no_hole_overlap():
    contract = _contract()
    manifest = NestedOOFComparison(outer_splits=3, inner_splits=2,
                                   mode='dry_run').split_manifest(contract)
    assert not manifest['promotion_enabled']
    for fold in manifest['folds']:
        assert set(fold['train_groups']).isdisjoint(fold['test_groups'])
        for inner in fold['inner']:
            assert set(inner['train_groups']).isdisjoint(inner['test_groups'])


def test_interval_metrics_and_cluster_bootstrap():
    contract = _contract()
    frame = contract.frame.copy()
    frame['m1'] = np.where(frame.target > 0, 0.8, 0.2)
    frame['m2'] = np.where(frame.target > 0, 0.7, 0.3)
    metrics = interval_metrics(frame.target, frame.m1)
    assert metrics['interval_pr_auc_ap'] == pytest.approx(1.0)
    boot, diag = paired_cluster_bootstrap(frame, ['m1', 'm2'], n_bootstrap=20)
    assert diag['valid'] > 0
    assert {'m1__ap', 'm2__brier'} <= set(boot.columns)


def test_dual_promotion_rule_requires_all_gates():
    summary = {
        'paper_2d_gnnwr': {'interval_pr_auc_ap': .50, 'brier': .20},
        'wpca_3d_extension_gnnwr': {'interval_pr_auc_ap': .45, 'brier': .22},
        'voxel_3d_gnnwr': {'interval_pr_auc_ap': .48, 'brier': .21},
        'paper_2d_voxel_3d_gnnwr': {'interval_pr_auc_ap': .52, 'brier': .19},
    }
    folds = pd.DataFrame([
        {'fold': f, 'arm': arm, 'interval_pr_auc_ap': value}
        for f, values in enumerate([[.50, .52], [.49, .51], [.51, .53], [.50, .49], [.48, .51]])
        for arm, value in zip(['paper_2d_gnnwr', 'paper_2d_voxel_3d_gnnwr'], values)
    ])
    selected = select_default_arm(summary, folds)
    assert selected['promoted']
    assert selected['selected'] == 'paper_2d_voxel_3d_gnnwr'
