"""Diagnostic threshold scans never select a production threshold from test/train labels."""

import numpy as np


def binary_plot_samples(y_true, y_pred):
    targets = np.asarray(y_true).reshape(-1)
    probabilities = np.asarray(y_pred).reshape(-1)
    if targets.shape != probabilities.shape or not len(targets):
        raise ValueError('Binary plots require equally sized, nonempty arrays')
    if not np.isfinite(targets).all() or not np.isfinite(probabilities).all():
        raise ValueError('Binary plots require finite observed samples, not missing labels')
    if not np.isin(targets, [0, 1]).all():
        raise ValueError('Binary plots require observed binary labels')
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError('Binary plots require probabilities between 0 and 1')
    return targets, probabilities


def threshold_metrics(y_true, y_pred, threshold):
    targets = np.asarray(y_true).reshape(-1)
    probabilities = np.asarray(y_pred).reshape(-1)
    if targets.shape != probabilities.shape or not len(targets):
        raise ValueError('Threshold evaluation requires equally sized, nonempty arrays')
    if not np.isfinite(targets).all() or not np.isfinite(probabilities).all():
        raise ValueError('Threshold evaluation requires finite samples')
    if not np.isin(targets, [0, 1]).all():
        raise ValueError('Threshold evaluation requires binary labels')
    predicted = probabilities >= threshold
    positive = targets == 1
    true_positive = int((positive & predicted).sum())
    false_positive = int((~positive & predicted).sum())
    false_negative = int((positive & ~predicted).sum())
    true_negative = int((~positive & ~predicted).sum())
    return dict(threshold=float(threshold), tp=true_positive, fp=false_positive,
                fn=false_negative, tn=true_negative,
                precision=true_positive / max(true_positive + false_positive, 1),
                recall=true_positive / max(true_positive + false_negative, 1),
                f1=2 * true_positive / max(2 * true_positive + false_positive + false_negative, 1),
                accuracy=(true_positive + true_negative) / len(targets))


def threshold_scan(y_true, y_pred):
    return [threshold_metrics(y_true, y_pred, threshold)
            for threshold in np.linspace(.01, .99, 99)]


def select_report_threshold(result, production_threshold, report_threshold=None):
    if report_threshold is not None:
        value = float(report_threshold)
        if not 0.0 < value < 1.0:
            raise ValueError('report_threshold must be between 0 and 1')
        return value, 'configured_report_frozen'
    info = result.get('threshold_info') or {}
    calibrated = info.get('validation_value')
    source = info.get('validation_source', '')
    if (info.get('calibration_allowed') is True and source.startswith('validation_')
            and calibrated is not None and np.isfinite(float(calibrated))
            and 0 < float(calibrated) < 1
            and info.get('selection_score') is not None
            and np.isfinite(float(info['selection_score']))):
        return float(calibrated), source
    return float(production_threshold), 'production_threshold'


def heldout_split_report(y_true, y_pred, thresholds, split):
    """Metrics for one held-out split at thresholds fixed beforehand.

    ``thresholds`` maps a name to a value chosen without this split's labels
    (production policy or validation scans).  Accuracy is reported beside the
    all-negative baseline and balanced accuracy, because with ~20% positives a
    high accuracy can come from predicting almost nothing as ore.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    targets, probabilities = binary_plot_samples(y_true, y_pred)
    two_classes = 0 < targets.sum() < len(targets)
    report = dict(split=split, n=int(len(targets)), positives=int(targets.sum()),
                  majority_baseline_accuracy=float(max(targets.mean(), 1 - targets.mean())),
                  roc_auc=float(roc_auc_score(targets, probabilities)) if two_classes else None,
                  average_precision=(float(average_precision_score(targets, probabilities))
                                     if two_classes else None),
                  thresholds={})
    for name, value in thresholds.items():
        record = threshold_metrics(targets, probabilities, float(value))
        tpr = record['recall']
        tnr = record['tn'] / max(record['tn'] + record['fp'], 1)
        denominator = np.sqrt(float((record['tp'] + record['fp']) * (record['tp'] + record['fn']) *
                                    (record['tn'] + record['fp']) * (record['tn'] + record['fn'])))
        record.update(balanced_accuracy=0.5 * (tpr + tnr), specificity=tnr,
                      mcc=((record['tp'] * record['tn'] - record['fp'] * record['fn']) / denominator
                           if denominator else 0.0),
                      predicted_positive=record['tp'] + record['fp'],
                      confusion_matrix=[[record['tn'], record['fp']], [record['fn'], record['tp']]])
        report['thresholds'][name] = record
    return report


def threshold_comparison(y_true, y_pred, report_threshold, split='train'):
    scan = threshold_scan(y_true, y_pred)
    best = max(scan, key=lambda record: record['f1'])
    return dict(split=split, diagnostic_only=True, changes_production_threshold=False,
                n=len(np.asarray(y_true).reshape(-1)),
                report=threshold_metrics(y_true, y_pred, report_threshold),
                sample_best_f1=best)


def voxel_sample_audit(target, probability, metadata, evaluation_mask, split='train'):
    target, probability = np.asarray(target), np.asarray(probability)
    evaluation = np.asarray(evaluation_mask, dtype=bool)
    if target.shape != probability.shape or evaluation.shape != target.shape:
        raise ValueError('Sample audit requires aligned target, probability, and mask grids')
    observed_value = metadata.get('classification_eval_mask')
    observation_source = 'classification_eval_mask'
    if observed_value is None:
        observed_value = metadata.get('classification_observation_mask')
        observation_source = 'classification_observation_mask'
    if observed_value is None:
        raise ValueError('Sample audit requires an explicit classification observation mask')
    observed = np.asarray(observed_value, dtype=bool)
    if observed.shape != target.shape or (evaluation & ~observed).any():
        raise ValueError('Evaluation samples must be a subset of the observation grid')
    support_value = metadata.get('inference_support_mask')
    if support_value is None:
        support_value = metadata.get('valid_mask', np.ones(target.shape))
    support = np.asarray(support_value, dtype=bool)
    domain_value = metadata.get('inference_domain_mask')
    padding_value = metadata.get('padding_mask')
    domain = np.ones(target.shape, dtype=bool) if domain_value is None else np.asarray(domain_value, dtype=bool)
    padding = np.zeros(target.shape, dtype=bool) if padding_value is None else np.asarray(padding_value, dtype=bool)
    if any(mask.shape != target.shape for mask in (support, domain, padding)):
        raise ValueError('Sample audit masks must match the target grid')
    finite = np.isfinite(target) & np.isfinite(probability)
    records = dict(split=split, unit='unique_observed_voxel_not_interval_or_borehole',
                   diagnostic_only=split == 'train', total_grid_voxels=int(target.size),
                   observation_mask_source=observation_source, observed_voxels=int(observed.sum()),
                   evaluation_voxels=int(evaluation.sum()),
                   evaluation_positive_voxels=int((evaluation & (target == 1)).sum()),
                   evaluation_negative_voxels=int((evaluation & (target == 0)).sum()),
                   excluded_observed_voxels=int((observed & ~evaluation).sum()),
                   observed_outside_support=int((observed & ~support).sum()),
                   observed_outside_domain=int((observed & ~domain).sum()),
                   observed_in_padding=int((observed & padding).sum()),
                   observed_nonfinite=int((observed & ~finite).sum()),
                   unobserved_voxels_not_assumed_negative=int((~observed).sum()),
                   exclusion_reason_counts_may_overlap=True)
    if records['evaluation_positive_voxels'] + records['evaluation_negative_voxels'] != records['evaluation_voxels']:
        raise ValueError('Evaluation contains nonbinary labels')
    hole_index = metadata.get('observation_hole_index')
    if hole_index is not None:
        hole_index = np.asarray(hole_index)
        if hole_index.shape != target.shape:
            raise ValueError('Observation hole indices must match the target grid')
        identifiers = np.unique(hole_index[observed & (hole_index >= 0)])
        records['observed_hole_count'] = len(identifiers)
        records['per_hole'] = [dict(hole_index=int(identifier),
            observed_voxels=int((observed & (hole_index == identifier)).sum()),
            evaluation_voxels=int((evaluation & (hole_index == identifier)).sum()),
            positive_voxels=int((evaluation & (hole_index == identifier) & (target == 1)).sum()),
            negative_voxels=int((evaluation & (hole_index == identifier) & (target == 0)).sum()))
            for identifier in identifiers]
    return records
