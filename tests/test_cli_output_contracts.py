import ast
import importlib.util
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from ACAWLR.datasets import AugmentedTabularDataset, TabularProspectDataset
from ACAWLR.export_to_excel import _metric_export_row
from ACAWLR.run_example import (
    _has_formal_independent_test, _print_voxel_result_summary,
    _reported_voxel_metrics, _safe_correlations, _tabular_feature_contract,
    _diagnose_thickness_vs_truth, _conservation_redox_grid,
    _normalise_comparison_grid,
)
from ACAWLR.utils import ACAWLR_TabularTrainer, ProspectMetrics


def test_verbose_default_and_environment_opt_in(monkeypatch, capsys):
    from ACAWLR import cli_logging
    filename = Path(cli_logging.__file__)
    for enabled in (False, True):
        monkeypatch.setenv('ACAWLR_VERBOSE', '1' if enabled else '0')
        spec = importlib.util.spec_from_file_location('logging_contract_probe', filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.vprint('detail')
        assert capsys.readouterr().out == ('detail\n' if enabled else '')


@pytest.mark.parametrize('result,formal', [
    ({'metrics_split': 'train', 'test_available': True, 'test_metric_role': 'formal'}, False),
    ({'metrics_split': 'test', 'test_available': True}, False),
    ({'metrics_split': 'test', 'test_available': True, 'test_support': {'ok': False}}, False),
    ({'metrics_split': 'test', 'test_available': True, 'test_support': {'ok': True}}, True),
    ({'metrics_split': 'test', 'test_available': True, 'test_metric_role': 'formal'}, True),
    ({'metrics_split': 'test', 'test_available': True, 'test_metric_role': 'formal',
      'test_support': {'ok': False}}, False),
])
def test_formal_report_requires_test_and_support(result, formal):
    result['metrics'] = SimpleNamespace(auc=0.7, f1=0.5)
    assert _has_formal_independent_test(result) is formal


def test_report_prefers_low_support_test_over_training_and_separates_headline(capsys):
    train = SimpleNamespace(auc=0.8296, f1=0.4)
    test = SimpleNamespace(auc=0.8584, f1=0.6)
    result = {'metrics': train, 'metrics_split': 'train', 'test_metrics': test,
              'test_available': False, 'test_metric_role': 'diagnostic_low_support'}
    assert _reported_voxel_metrics(result) == (test, 'test')
    assert _print_voxel_result_summary('矿区2', result)
    output = capsys.readouterr().out.splitlines()
    assert '无正式独立测试' in output[0] and 'AUC=' not in output[0]
    assert 'test(low_support)' in output[1] and '0.8584' in output[1]
    assert '0.8296' not in ''.join(output)
    result.update(test_available=True, test_metric_role='formal')
    assert _has_formal_independent_test(result)


def test_diagnostic_last_checkpoint_never_gets_formal_headline(capsys):
    result = {'metrics': SimpleNamespace(auc=.7, f1=.5), 'metrics_split': 'test',
              'test_available': True, 'test_support': {'ok': True},
              'test_metric_role': 'formal', 'best_checkpoint_written': False,
              'checkpoint_status': 'last_epoch_diagnostic',
              'model_selection_validated': False}
    assert not _has_formal_independent_test(result)
    assert _print_voxel_result_summary('矿区1', result)
    output = capsys.readouterr().out.splitlines()
    assert '无正式独立测试' in output[0]
    assert 'checkpoint=last_epoch_diagnostic' in output[0]
    assert 'AUC=' not in output[0]
    assert '诊断[test(unvalidated_checkpoint)]' in output[1]


@pytest.mark.parametrize('offset', [0.0, 1e-14])
def test_near_constant_correlation_has_no_warning(offset):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        values = np.array([1.0, 1.0 + offset, 1.0])
        assert np.isnan(_safe_correlations(values, np.arange(3))).all()
    assert not caught


def test_train_fitted_feature_contract_disables_missing_prior_without_val_leakage():
    train = pd.DataFrame({'varying': [1., 2., 3.], 'radon_value': [7., 7., 7.],
                          'aspnn_prospect': [0.5] * 3, 'aspnn_prior_available': [False] * 3})
    features, config, audit = _tabular_feature_contract(
        train, ['varying', 'radon_value', 'aspnn_prospect'],
        {'use_geological': True, 'original_feat_cols': ['varying', 'radon_value'],
         'aspnn_cols': ['aspnn_prospect']})
    assert features == ['varying']
    assert not config['use_geological'] and config['aspnn_cols'] == []
    assert audit['dropped_constant_features'] == ['radon_value']
    assert audit['fit_source'] == 'train'


@pytest.mark.parametrize('augmented', [False, True])
def test_single_hole_spatial_scaling_does_not_amplify_validation(augmented):
    train = pd.DataFrame({'feature': [0., 1.], 'x': [708994., 708994.],
                          'y': [4665359., 4665359.], 'z': [10., 20.], 'target': [0., 1.],
                          'aspnn_prospect': [.2, .8], 'aspnn_prior_available': [True, True]})
    query = train.copy()
    query['x'] -= 992.; query['y'] += 582.
    if augmented:
        dataset = AugmentedTabularDataset(train, ['feature'], ['aspnn_prospect'],
                                          'target', ['x', 'y', 'z'])
        scaled, spatial, prior = dataset.apply_scale_to_new(query)
        assert np.allclose(prior[:, 0], [.2, .8])
    else:
        dataset = TabularProspectDataset(train, ['feature'], 'target', ['x', 'y', 'z'])
        scaled, spatial = dataset.apply_scale_to_new(query)
    assert np.all(spatial[:, :2] == 0.)
    assert np.allclose(spatial[:, 2], [0., 1.])
    assert np.max(np.abs(scaled)) <= 1.


def test_unavailable_prior_is_neutral_before_and_after_scaling():
    frame = pd.DataFrame({'feature': [0., 1.], 'x': [0., 1.], 'target': [0., 1.],
                          'aspnn_prospect': [.01, .99], 'aspnn_prior_available': [False, True]})
    dataset = AugmentedTabularDataset(frame, ['feature'], ['aspnn_prospect'], 'target', ['x'])
    assert np.allclose(dataset.aniso_features[:, 0], [.5, .99])
    assert np.allclose(dataset.apply_scale_to_new(frame)[2][:, 0], [.5, .99])


class _PriorOnlyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, features, spatial, encoding=None, aspnn_prospect=None, return_logits=False):
        return torch.logit(aspnn_prospect.clamp(.001, .999)) + self.bias


def test_validation_single_prior_column_reads_target_not_prior(tmp_path):
    frame = pd.DataFrame({'feature': [0., 1.], 'x': [0., 1.], 'target': [0., 1.],
                          'aspnn_prospect': [.2, .8]})
    dataset = AugmentedTabularDataset(frame, ['feature'], ['aspnn_prospect'], 'target', ['x'])
    trainer = ACAWLR_TabularTrainer(_PriorOnlyModel(), device='cpu', scheduler=None,
                                    aniso_enabled=True, model_save_dir=str(tmp_path),
                                    log_dir=str(tmp_path / 'logs'))
    loss, metrics = trainer.validate_epoch(DataLoader(dataset, batch_size=2))
    assert loss == pytest.approx(-np.log(.8))
    assert metrics.auc == pytest.approx(1.)
    with pytest.raises(ValueError, match='shape mismatch'):
        trainer._checked_tabular_loss(torch.zeros(2, 1), torch.zeros(2))
    with pytest.raises(ValueError, match='outside'):
        trainer._checked_tabular_loss(torch.zeros(2, 1), torch.full((2, 1), 2.))


def test_metrics_summary_and_export_use_ap_mcc_and_explicit_split():
    metrics = ProspectMetrics([0, 0, 1, 1], [.1, .2, .7, .9], mode='binary')
    assert 'AP=' in metrics.summary() and 'MCC=' in metrics.summary()
    assert 'Accuracy=' not in metrics.summary()
    row = _metric_export_row('area2', metrics, 'test', formal=False)
    assert row['role'] == 'diagnostic' and row['split'] == 'test'
    assert {'AUC', 'AP', 'MCC', 'F1', 'ECE', 'Brier'} <= row.keys()


@pytest.mark.parametrize('validated', [False, True])
def test_excel_voxel_metric_preserves_checkpoint_role_and_provenance(tmp_path, validated):
    from ACAWLR.export_to_excel import export_all_to_excel
    status = 'best_validation' if validated else 'last_epoch_diagnostic'
    result = {'test_metrics': ProspectMetrics(np.array([0, 1]), np.array([.1, .9]), mode='binary'),
              'test_available': True, 'test_metric_role': 'formal',
              'test_support': {'ok': True}, 'checkpoint_status': status,
              'checkpoint_epoch': 40, 'model_selection_validated': validated,
              'checkpoint_selection_metric': ('validation_average_precision' if validated
                                              else 'unvalidated_last_epoch'),
              'checkpoint_selection_fallback_reason': (None if validated else
                                                        'validation_insufficient_voxels')}
    output = tmp_path / 'checkpoint_metrics.xlsx'
    export_all_to_excel({}, voxel_pipeline=SimpleNamespace(area_results={1: result}),
                        output_path=str(output))
    row = pd.read_excel(output, sheet_name='评价指标汇总').iloc[0]
    assert row['role'] == ('formal_test' if validated else 'diagnostic')
    assert row['split'] == 'test' and row['checkpoint_status'] == status
    assert row['checkpoint_epoch'] == 40
    assert bool(row['model_selection_validated']) is validated
    if not validated:
        assert row['checkpoint_selection_fallback_reason'] == 'validation_insufficient_voxels'


def test_prior_only_geological_adapter_keeps_zero_encoding_dimensions(tmp_path):
    from ACAWLR.models import GeologicalGNNWR
    model = GeologicalGNNWR(n_features=1, spatial_dim=1, aniso_feat_dim=0,
                            dense_layers=[4, 2], drop_out=0.)
    trainer = ACAWLR_TabularTrainer(model, device='cpu', scheduler=None,
                                    aniso_enabled=True, model_save_dir=str(tmp_path),
                                    log_dir=str(tmp_path / 'logs'))
    encoding, prior = trainer._split_geological_features(torch.full((2, 1), .7), torch.ones(2, 1))
    assert encoding.shape == (2, 0) and prior.shape == (2, 1)
    model.eval()
    assert model(torch.ones(2, 1), torch.zeros(2, 1), encoding,
                 aspnn_prospect=prior, return_logits=True).shape == (2, 1)


def test_excel_progress_is_one_ordered_nine_step_counter():
    source = Path('ACAWLR/export_to_excel.py').read_text(encoding='utf-8')
    steps = re.findall(r'\[(\d+)/(\d+)\]', source)
    assert steps == [(str(number), '9') for number in range(1, 10)]


def test_metrics_counts_current_call_and_keeps_failures(tmp_path, monkeypatch, capsys):
    from ACAWLR.visual import metrics_viz
    (tmp_path / 'stale.png').write_bytes(b'stale')
    monkeypatch.setattr(metrics_viz, 'plot_roc_pr_curve', lambda *args, **kwargs: (.7, .6))
    monkeypatch.setattr(metrics_viz, 'plot_confusion_matrix', lambda *args, **kwargs: np.ones((2, 2)))
    monkeypatch.setattr(metrics_viz, 'plot_prediction_distribution', lambda *args, **kwargs: (.5, .5, .5))
    monkeypatch.setattr(metrics_viz, 'plot_threshold_analysis', lambda *args, **kwargs: None)
    def failed_reliability(*args, **kwargs):
        raise RuntimeError('reliability sentinel')
    monkeypatch.setattr(metrics_viz, 'plot_reliability_diagram', failed_reliability)
    metrics_viz.plot_all_quantitative([0, 1], [.2, .8], save_dir=str(tmp_path))
    output = capsys.readouterr().out
    assert 'reliability sentinel' in output and 'metrics 图表 4 张' in output
    assert '定量评估汇总' not in output


def test_total_thickness_uses_cached_conservation_result(monkeypatch):
    from ACAWLR import thickness_conservation
    from ACAWLR.visual import lithology_mapper
    def forbidden_recompute(*args, **kwargs):
        raise AssertionError('duplicated conservation computation')
    monkeypatch.setattr(thickness_conservation, 'compute_conserved_lithology_maps', forbidden_recompute)
    monkeypatch.setattr(lithology_mapper, '_render_lithology_map', lambda *args, **kwargs: None)
    grid = np.full((2, 2), 10.)
    assert np.array_equal(lithology_mapper.draw_total_thickness_field(
        pd.DataFrame(), {}, conserved_result={'total_thickness': grid}), grid)


def test_thickness_diagnostic_labels_cumulative_and_mean_units(capsys):
    frame = pd.DataFrame({'depth_from': [0., 0.], 'depth_to': [2., 8.],
                          'grain_size': ['泥岩', '砂岩']})
    grids = {'mudstone': np.full((2, 2), 2.), 'sandstone': np.full((2, 2), 8.)}
    _diagnose_thickness_vs_truth(frame, grids, np.full((2, 2), 10.), 'area1')
    output = capsys.readouterr().out
    assert '钻孔累计(m)' in output and '参考均值(m)' in output
    assert '不是观测误差' in output and '组成差值(m)' in output


def test_conservation_detail_quiet_still_persists_audit(tmp_path, monkeypatch, capsys):
    from ACAWLR.visual import lithology_mapper
    monkeypatch.setattr(lithology_mapper, '_render_lithology_map', lambda *args, **kwargs: None)
    total = np.full((2, 2), 10.)
    lithology_mapper.render_conserved_thickness_maps(
        total, {'sandstone': total}, {'sandstone': np.ones((2, 2))}, [0, 1], [0, 1],
        save_dir=str(tmp_path), redox_grid=np.array([[1., -1.], [1., -1.]]), report_details=False)
    output = capsys.readouterr().out
    assert '条件掩膜 2 张' in output and '加和守恒:' not in output
    assert (tmp_path / 'conservation_verification.json').is_file()


def test_box_plot_does_not_apply_tight_layout(monkeypatch):
    from matplotlib.figure import Figure
    from ACAWLR.visual.orebody_3d_viz import plot_orebody_pointcloud_box
    def forbidden_layout(*args, **kwargs):
        raise AssertionError('box invoked tight_layout')
    monkeypatch.setattr(Figure, 'tight_layout', forbidden_layout)
    points = np.arange(18, dtype=float).reshape(6, 3)
    figure = plot_orebody_pointcloud_box(sample_points=points, sample_values=np.linspace(.6, .9, 6), title='Box')
    assert np.allclose(figure.get_size_inches(), [14, 10])


def test_conservation_masks_ignore_untrained_legacy_and_use_train_grid_only():
    prediction = {'supported': True, 'signed_score': np.ones((2, 2, 2))}
    result = {'redox_result': {'trained': False, 'predictions_by_split': {'train': prediction}}}
    assert _conservation_redox_grid(result, (2, 2)) is None
    result['redox_result']['trained'] = True
    assert np.array_equal(_conservation_redox_grid(result, (2, 2)), np.ones((2, 2)))
    result['redox_result']['predictions_by_split'] = {'test': prediction}
    assert _conservation_redox_grid(result, (2, 2)) is None


def test_sheet7_grid_axis_normalization_keeps_asymmetric_values_aligned():
    field = np.array([[1., 2., 3.], [10., 20., 30.]])
    result, xcoords, ycoords = _normalise_comparison_grid(
        field[::-1, ::-1], [30., 20., 10.], [2., 1.], 'reference')
    assert np.array_equal(result, field)
    assert np.array_equal(xcoords, [10., 20., 30.])
    assert np.array_equal(ycoords, [1., 2.])
    with pytest.raises(ValueError, match='monotonic'):
        _normalise_comparison_grid(field, [1., 3., 2.], [1., 2.], 'invalid')


def test_tabular_checkpoint_preserves_feature_and_scaling_contract(tmp_path):
    model = torch.nn.Linear(2, 1)
    metadata = {'feature_columns': ['retained'], 'prior_mode': 'disabled',
                'preprocessing': {'constant_spatial_policy': 'zero_train_constant_axes'}}
    trainer = ACAWLR_TabularTrainer(model, device='cpu', scheduler=None,
                                    model_save_dir=str(tmp_path), log_dir=str(tmp_path / 'logs'),
                                    artifact_metadata=metadata)
    trainer.train_epoch = lambda loader: (.5, None)
    trainer.validate_epoch = lambda loader: (.2, SimpleNamespace(
        interval_pr_auc_ap=.7, auc=.7, valid_binary_ranking=True,
        brier=.2, f1=.5, recall=.5, summary=lambda: 'ok'))
    trainer.train(None, [], n_epochs=1)
    for name in ('best_model.pt', 'last_model.pt'):
        checkpoint = torch.load(tmp_path / name, map_location='cpu', weights_only=False)
        assert checkpoint['artifact_metadata'] == metadata
