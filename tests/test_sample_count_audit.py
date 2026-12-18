import numpy as np

from ACAWLR.sample_count_audit import audit_volume_population, sample_count_code_inventory


def fixture():
    observed = np.array([[[True, True, False, False]]])
    return {'probability_raw': np.array([[[.8, .2, .4, .7]]]),
            'valid_mask': np.ones_like(observed), 'classification_eval_mask': observed,
            'target_raw_any_overlap': np.array([[[1., 0., 0., 0.]]]),
            'voxel_meta': {'inference_domain_mask': np.ones_like(observed)}}


def test_population_keeps_unknown_out_of_class_balance():
    counts, checks = audit_volume_population(fixture())
    assert counts['observed_positive_cells'] == 1
    assert counts['observed_negative_cells'] == 1
    assert counts['unknown_support_cells'] == 2
    assert counts['observed_positive_rate'] == .5
    assert all(check['status'] == 'pass' for check in checks)


def test_wrong_confusion_population_is_explicit_mismatch():
    metrics = {'n_total': 4, 'n_plot': 4, 'confusion_matrix': [[3, 0], [0, 1]]}
    counts, checks = audit_volume_population(fixture(), metrics=metrics)
    assert counts['reported_confusion_samples'] == 4
    failures = {check['check'] for check in checks if check['status'] == 'mismatch'}
    assert failures == {'metrics_n_equals_observed', 'confusion_n_equals_observed'}


def test_sampling_candidates_not_labels_and_validation_not_included():
    metadata = {'classification_mask_counts': {'label_count': 2, 'observed_positive': 1,
                 'reliable_negative': 1, 'inference_support': 4, 'dilated_sampling_candidates': 100}}
    counts, checks = audit_volume_population(fixture(), metadata)
    assert counts['dilated_sampling_candidates_not_labels'] == 100
    assert counts['observed_evaluation_cells'] == 2
    assert all(check['status'] == 'pass' for check in checks)


def test_code_inventory_is_static_locations_not_runtime_population(tmp_path):
    (tmp_path / 'model.py').write_text('def fit(n_samples=200):\n    n_plot = 50\n    return n_samples\n', encoding='utf-8')
    (tmp_path / 'broken.py').write_text('def broken(\n', encoding='utf-8')
    rows, failures = sample_count_code_inventory(tmp_path)
    assert set(rows.symbol) == {'n_samples', 'n_plot'}
    assert (rows.role == 'static_count_site_not_a_measured_population').all()
    assert len(failures) == 1
