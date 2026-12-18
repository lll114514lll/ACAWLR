import copy
import json

import numpy as np
import pytest

from ACAWLR.standalone.compare_heldout_thresholds import THRESHOLDS, draw_matrices, reconcile_reference
from ACAWLR.standalone import compare_heldout_thresholds as comparison_module
from ACAWLR.standalone.recompute_production_resources import fingerprint
from ACAWLR.visual.threshold_reporting import heldout_split_report


def reports():
    truth = np.array([0, 0, 0, 1, 1, 1])
    probability = np.array([.1, .81, .84, .61, .825, .9])
    report = heldout_split_report(truth, probability, THRESHOLDS, 'test')
    reference = heldout_split_report(truth, probability, {'production': .6}, 'test')
    return report, reference


def test_thresholds_share_observations_and_preserve_frozen_matrix(tmp_path):
    report, reference = reports()
    reconcile_reference(report, reference)
    assert report['thresholds']['production_scenario_p800']['confusion_matrix'] == [[1, 2], [1, 2]]
    assert report['thresholds']['production_scenario_p820']['confusion_matrix'] == [[2, 1], [1, 2]]
    assert report['thresholds']['production_scenario_p830']['confusion_matrix'] == [[2, 1], [2, 1]]
    assert all(np.asarray(record['confusion_matrix']).sum() == 6 for record in report['thresholds'].values())
    draw_matrices(report, tmp_path / 'comparison.png')
    assert (tmp_path / 'comparison.png').is_file()
    frozen = dict(report, thresholds={'frozen_independent_p600': report['thresholds']['frozen_independent_p600']})
    draw_matrices(frozen, tmp_path / 'frozen.png')
    assert (tmp_path / 'frozen.png').is_file()


@pytest.mark.parametrize('field', ['n', 'positives', 'roc_auc', 'average_precision'])
def test_recovery_fails_closed_on_reference_mismatch(field):
    report, reference = reports()
    reference[field] += .01
    with pytest.raises(ValueError, match='archived|reproduce'):
        reconcile_reference(report, reference)


def test_recovery_cannot_replace_reference_with_production_conditioned_counts():
    report, reference = reports()
    changed = copy.deepcopy(reference)
    changed['thresholds']['production']['confusion_matrix'][0][0] += 1
    with pytest.raises(ValueError, match='confusion matrix'):
        reconcile_reference(report, changed)


@pytest.mark.parametrize('mismatch', [False, True])
def test_publication_preserves_sources_and_requires_reference_reconciliation(tmp_path, monkeypatch, mismatch):
    run = tmp_path / 'run'
    independent = run / 'independent/area1'
    checkpoint = run / 'checkpoints/model_area1'
    independent.mkdir(parents=True)
    checkpoint.mkdir(parents=True)
    workbook = tmp_path / 'original.xlsx'
    workbook.write_bytes(b'unchanged original fixture')
    (run / 'run_status.json').write_text(json.dumps({
        'status': 'complete', 'smoke_only': False, 'workbook': fingerprint(workbook)}), encoding='utf-8')
    (run / 'configuration.json').write_text('{}', encoding='utf-8')
    (checkpoint / 'best_model_voxel.pt').write_bytes(b'frozen fixture')
    (independent / 'hole_split_assignment.csv').write_text('hole_id,split\nheldout,test', encoding='utf-8')
    _, reference = reports()
    if mismatch:
        reference['n'] += 1
    (independent / 'voxel_metrics_heldout.json').write_text(
        json.dumps({'validation': reference, 'test': reference}), encoding='utf-8')
    sensitivity = tmp_path / 'sensitivity.json'
    sensitivity.write_text(json.dumps({'inputs': [fingerprint(workbook)], 'scenarios': [
        {'threshold': .8, 'contained_metal_t': 20.}, {'threshold': .82, 'contained_metal_t': 10.},
        {'threshold': .83, 'contained_metal_t': 5.}]}), encoding='utf-8')
    sample = {'truth': np.array([0, 0, 0, 1, 1, 1]), 'probability': np.array([.1, .81, .84, .61, .825, .9]),
              'indices_zyx': np.arange(18).reshape(6, 3), 'mask_source': 'observed_fixture'}
    monkeypatch.setattr(comparison_module, 'recover_samples', lambda *args: {'validation': sample, 'test': sample})
    monkeypatch.setattr(comparison_module, 'draw_matrices', lambda report, path: path.write_bytes(b'figure'))
    originals = {path: path.read_bytes() for path in run.rglob('*') if path.is_file()}
    output = tmp_path / 'comparison'
    if mismatch:
        with pytest.raises(ValueError, match='archived'):
            comparison_module.compare(run, sensitivity, output, 'cpu')
        assert not output.exists()
    else:
        result = comparison_module.compare(run, sensitivity, output, 'cpu')
        assert result['original_p060_metrics_reproduced']
        assert not result['training_performed']
        assert not result['test_threshold_selection_performed']
        assert (output / 'threshold_comparison.xlsx').is_file()
        with np.load(output / 'test_observed_predictions.npz') as saved:
            np.testing.assert_array_equal(saved['probability'], sample['probability'])
        with pytest.raises(FileExistsError):
            comparison_module.compare(run, sensitivity, output, 'cpu')
    assert all(path.read_bytes() == content for path, content in originals.items())
