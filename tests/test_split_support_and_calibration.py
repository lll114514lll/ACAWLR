import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ACAWLR.spatial_training import (
    estimate_site_voxel_labels, spatial_train_validation_test,
    support_aware_spatial_split)
from ACAWLR.voxel_prediction_config import resolve_training_config
from ACAWLR.voxel_prediction_data import (
    _aggregate_interval_voxel_overlaps, _build_interval_voxel_overlap_table)
from ACAWLR.voxel_prediction_support import (
    apply_probability_calibration, fit_probability_calibration)


def _interval(hole, x, z_top, z_bottom, target):
    return {'mining_area': 1, 'hole_id': hole, 'x': x, 'y': 0.0,
            'z_top_absolute': z_top, 'z_bottom_absolute': z_bottom,
            'target': target, 'source_interval_id': f'{hole}-{z_top}'}


def test_thin_layer_is_positive_and_occupancy_conserves_thickness():
    # 1.7 m mineralized layer straddling the 10 m voxel boundary (dz=5).
    frame = pd.DataFrame([_interval('H0', 0., 9.0, 0.0, 0),
                          _interval('H0', 0., 10.7, 9.0, 1),
                          _interval('H0', 0., 20.0, 10.7, 0)])
    dz, nz = 5.0, 4
    low = frame[['z_top_absolute', 'z_bottom_absolute']].min(axis=1).to_numpy()
    high = frame[['z_top_absolute', 'z_bottom_absolute']].max(axis=1).to_numpy()
    table, audit = _build_interval_voxel_overlap_table(
        frame, x_index=np.zeros(3, int), y_index=np.zeros(3, int), z_low=low,
        z_high=high, grid_origin_z=0.0, dz=dz, nz=nz, nx=1, ny=1,
        target_values=frame['target'].to_numpy())
    agg = _aggregate_interval_voxel_overlaps(table, frame, [], [], (nz, 1, 1), dz)
    fraction = agg['mineralized_fraction'][:, 0, 0]
    positive = fraction > 0
    assert positive.tolist() == [False, True, True, False]
    assert fraction[positive].sum() * dz == pytest.approx(1.7)
    assert audit['interval_conservation_max_error_m'] == pytest.approx(0.0, abs=1e-9)


def _site_frame():
    rows = []
    # Eight sites on a line; only the east half is mineralized.
    for site in range(8):
        for top in range(0, 100, 5):
            target = int(site >= 4 and 40 <= top < 70)
            rows.append(_interval(f'H{site}', site * 100., top + 5., float(top), target))
    return pd.DataFrame(rows)


def test_site_voxel_label_estimate_unions_colocated_holes():
    frame = _site_frame()
    twin = frame[frame.hole_id == 'H5'].assign(hole_id='H5b')
    labels = estimate_site_voxel_labels(pd.concat([frame, twin]), dz=5.)
    assert labels['H5'] == (6, 14)
    assert labels['H5b'] == (0, 0)
    assert labels['H0'] == (0, 20)


def test_support_aware_split_moves_test_block_off_barren_margin():
    frame = _site_frame()
    default_test = spatial_train_validation_test(frame, .25, .15)[2]
    assert not (default_test.target > 0).any()
    gates = {'min_positive': 5, 'min_negative': 5, 'min_holes': 1, 'min_samples': 10}
    train, validation, test, audit = support_aware_spatial_split(
        frame, .25, .15, dz=5., validation_gates=gates, test_gates=gates)
    assert audit['support_feasible'] and not audit['default_blocks_kept']
    assert audit['selection_inputs'] == 'label_counts_only_no_model_outputs'
    assert audit['estimated_voxel_support']['test']['positive'] >= 5
    assert audit['estimated_voxel_support']['validation']['positive'] >= 5
    assert (train.target > 0).any()
    holes = [set(part.hole_id) for part in (train, validation, test)]
    assert not (holes[0] & holes[1] or holes[0] & holes[2] or holes[1] & holes[2])
    assert sum(map(len, (train, validation, test))) == len(frame)


def test_support_aware_split_keeps_default_blocks_when_infeasible():
    frame = _site_frame()
    impossible = {'min_positive': 10_000}
    *_, audit = support_aware_spatial_split(
        frame, .25, .15, dz=5., validation_gates=impossible, test_gates=impossible)
    assert not audit['support_feasible'] and audit['default_blocks_kept']


def _biased_scores(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .26).astype(float)
    logit = rng.normal(0, 1, n) + 1.4 * y
    # pos_weight-style upward shift: probabilities systematically too high.
    return y, 1. / (1. + np.exp(-(logit + np.log(3.1))))


def _overconfident_scores(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .26).astype(float)
    logit = 3. * (rng.normal(0, 1, n) + 1.4 * y - 1.4)
    return y, 1. / (1. + np.exp(-logit))


@pytest.mark.parametrize('method,scores', [('platt', _biased_scores),
                                           ('temperature', _overconfident_scores)])
def test_calibration_is_monotone_and_keeps_ranking(method, scores):
    y, p = scores()
    calibration = fit_probability_calibration(p, y, np.ones_like(y, bool), method=method)
    assert calibration['fitted'] and calibration['nll_after'] <= calibration['nll_before']
    q = apply_probability_calibration(p, calibration)
    order = np.argsort(p)
    assert np.all(np.diff(q[order]) >= -1e-7)
    assert roc_auc_score(y, q) == pytest.approx(roc_auc_score(y, p), abs=1e-9)
    assert average_precision_score(y, q) == pytest.approx(average_precision_score(y, p), abs=1e-9)


def test_platt_corrects_pos_weight_shift_on_held_out_voxels():
    y_fit, p_fit = _biased_scores(seed=1)
    y_eval, p_eval = _biased_scores(seed=2)
    calibration = fit_probability_calibration(p_fit, y_fit, np.ones_like(y_fit, bool))
    q_eval = apply_probability_calibration(p_eval, calibration)
    assert calibration['bias'] < 0
    assert brier_score_loss(y_eval, q_eval) < brier_score_loss(y_eval, p_eval)
    assert abs(q_eval.mean() - y_eval.mean()) < abs(p_eval.mean() - y_eval.mean())


def test_temperature_only_refuses_to_flatten_pos_weight_shift():
    y, p = _biased_scores()
    calibration = fit_probability_calibration(p, y, np.ones_like(y, bool), method='temperature')
    assert not calibration['fitted'] and calibration['reason'] == 'degenerate_scale'


def test_calibration_is_identity_without_two_classes_or_when_disabled():
    p = np.linspace(.1, .9, 50)
    for y, method in ((np.zeros(50), 'platt'), (np.r_[np.zeros(25), np.ones(25)], 'none')):
        calibration = fit_probability_calibration(p, y, np.ones(50, bool), method=method)
        assert not calibration['fitted']
        assert np.array_equal(apply_probability_calibration(p, calibration), p.astype(np.float32))
    with pytest.raises(ValueError):
        fit_probability_calibration(p, y, np.ones(50, bool), method='isotonic')


def test_probability_calibration_config_defaults_and_validation():
    config = resolve_training_config()
    assert config['aspnn_main']['probability_calibration'] == 'none'
    assert config['area_overrides'][1]['aspnn_main']['probability_calibration'] == 'none'
    with pytest.raises(ValueError):
        resolve_training_config({'aspnn_main': {'probability_calibration': 'isotonic'}})


def test_threshold_scan_honours_area_validation_gates_and_accuracy_metric():
    from ACAWLR.voxel_prediction_support import scan_threshold_validation
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(40), np.zeros(132)]
    p = np.clip(rng.normal(.45 + .25 * y, .12), 0, 1)
    _, score, _ = scan_threshold_validation(y, p, metric='f1')
    assert np.isnan(score)  # default gate min_samples=200 rejects n=172
    gates = {'min_samples': 150}
    threshold, score, _ = scan_threshold_validation(y, p, metric='f1', support_kwargs=gates)
    assert np.isfinite(score) and 0 < threshold < 1
    acc_threshold, acc, scan = scan_threshold_validation(
        y, p, metric='accuracy', support_kwargs=gates)
    assert acc == pytest.approx(max(scan.values()))
    assert acc >= 1 - y.mean() - 1e-12


def test_heldout_report_has_baseline_balanced_accuracy_and_confusion():
    from ACAWLR.visual.threshold_reporting import heldout_split_report
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], float)
    p = np.array([.9, .4, .8, .3, .2, .1, .1, .1, .1, .1])
    report = heldout_split_report(y, p, {'production': .6}, 'test')
    record = report['thresholds']['production']
    assert report['majority_baseline_accuracy'] == pytest.approx(.8)
    assert record['confusion_matrix'] == [[7, 1], [1, 1]]
    assert record['accuracy'] == pytest.approx(.8)
    assert record['balanced_accuracy'] == pytest.approx(.5 * (.5 + 7 / 8))


def test_occupancy_threshold_hits_target_fraction():
    from ACAWLR.visual.resource_summary import occupancy_threshold
    probability = np.linspace(0, 1, 1000).reshape(10, 10, 10)
    domain = np.ones_like(probability, bool)
    threshold = occupancy_threshold(probability, domain, .05)
    assert (probability >= threshold).mean() == pytest.approx(.05, abs=.002)
    with pytest.raises(ValueError):
        occupancy_threshold(probability, domain, 0.)
