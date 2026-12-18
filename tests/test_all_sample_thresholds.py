import numpy as np
import pytest

from ACAWLR.standalone.compare_all_sample_thresholds import pool_samples, train_samples


def test_train_requires_classification_evidence_and_excludes_unknowns():
    probability = np.array([[[.9, .8, .95, .7]]])
    meta = {'valid_mask': np.ones_like(probability, bool),
            'target_raw_any_overlap': np.array([[[1, 0, 0, 1]]]),
            'classification_observation_mask': np.array([[[1, 1, 0, 1]]], bool),
            'padding_mask': np.array([[[0, 0, 0, 1]]], bool)}
    sample = train_samples({'probability_raw': probability, 'voxel_meta': meta})
    np.testing.assert_array_equal(sample['truth'], [1, 0])
    np.testing.assert_array_equal(sample['indices_zyx'], [[0, 0, 0], [0, 0, 1]])
    del meta['classification_observation_mask']
    with pytest.raises(ValueError, match='Explicit classification'):
        train_samples({'probability_raw': probability, 'voxel_meta': meta})


def test_pool_counts_equal_sum_of_splits_and_discloses_shared_positions():
    samples = {name: {'truth': np.array([0, 1]), 'probability': np.array([.2, .85]),
                      'indices_zyx': np.array([[0, 0, index], [0, 0, index + 1]])}
               for index, name in enumerate(('train', 'validation', 'test'))}
    report, table = pool_samples(samples)
    assert report['evaluation_role'] == 'pooled_descriptive_including_training'
    assert report['n'] == 6 and report['positives'] == 3 and len(table) == 6
    assert report['coordinate_audit']['unique_grid_positions'] == 4
    assert report['coordinate_audit']['cross_split_repeated_position_samples'] == 2
    assert all(record['confusion_matrix'] == [[3, 0], [0, 3]] for record in report['thresholds'].values())


def test_pool_rejects_invalid_labels_or_duplicate_within_split():
    samples = {name: {'truth': np.array([0, 1]), 'probability': np.array([.2, .85]),
                      'indices_zyx': np.array([[0, 0, 0], [0, 0, 1]])}
               for name in ('train', 'validation', 'test')}
    samples['train']['indices_zyx'][1] = samples['train']['indices_zyx'][0]
    with pytest.raises(ValueError, match='unique within'):
        pool_samples(samples)
