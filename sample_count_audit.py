"""Source-separated sample inventory; grid cells never become assay labels."""

import ast
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .visual.style import apply_acawlr_style


def audit_volume_population(volume, checkpoint_metadata=None, metrics=None, threshold_scan=None):
    probability = np.asarray(volume['probability_raw'], dtype=float)
    meta = volume['voxel_meta']
    domain = np.isfinite(probability)
    domain &= np.asarray(meta.get('inference_domain_mask', domain), dtype=bool)
    domain &= ~np.asarray(meta.get('padding_mask', np.zeros_like(domain)), dtype=bool)
    support = np.asarray(volume.get('inference_support_mask', volume['valid_mask']), dtype=bool) & domain
    observed = volume.get('classification_eval_mask', volume.get('classification_observation_mask'))
    target = volume.get('target_raw_any_overlap', volume.get('target_observed_raw'))
    if observed is None or target is None:
        raise ValueError('observed classification mask and real target required for count audit')
    target = np.asarray(target, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    if any(array.shape != probability.shape for array in (support, observed, target)):
        raise ValueError('population arrays must share DHW shape')
    evaluation = support & observed & np.isfinite(target)
    positive = evaluation & (target > .5)
    negative = evaluation & ~positive
    unknown = support & ~evaluation
    counts = {'padded_grid_cells': probability.size, 'finite_nonpadding_domain_cells': int(domain.sum()),
              'inference_support_cells': int(support.sum()), 'observed_evaluation_cells': int(evaluation.sum()),
              'observed_positive_cells': int(positive.sum()), 'observed_negative_cells': int(negative.sum()),
              'unknown_support_cells': int(unknown.sum()),
              'observed_outside_evaluation_cells': int((observed & ~evaluation).sum()),
              'observed_positive_rate': float(positive.sum() / evaluation.sum()) if evaluation.any() else None,
              'inference_support_ratio': float(support.sum() / domain.sum()) if domain.any() else None}
    checks = []

    def check(name, actual, expected, source):
        checks.append({'check': name, 'actual': int(actual), 'expected': int(expected),
                       'status': 'pass' if int(actual) == int(expected) else 'mismatch', 'source': source})

    check('positive_plus_negative_equals_observed', positive.sum() + negative.sum(), evaluation.sum(), 'Excel masks')
    check('known_plus_unknown_equals_support', evaluation.sum() + unknown.sum(), support.sum(), 'Excel masks')
    metadata = checkpoint_metadata or {}
    training = metadata.get('classification_mask_counts', {})
    for field, name in (('observed_positive', 'observed_positive_cells'), ('reliable_negative', 'observed_negative_cells'),
                        ('label_count', 'observed_evaluation_cells'), ('inference_support', 'inference_support_cells')):
        if field in training:
            check('checkpoint_' + field, counts[name], training[field], 'saved checkpoint training counts')
    if 'dilated_sampling_candidates' in training:
        counts['dilated_sampling_candidates_not_labels'] = int(training['dilated_sampling_candidates'])
    if metrics:
        counts['reported_metrics_samples'] = int(metrics['n_total'])
        counts['reported_plot_samples'] = int(metrics.get('n_plot', metrics['n_total']))
        counts['reported_confusion_samples'] = int(np.asarray(metrics['confusion_matrix']).sum())
        check('metrics_n_equals_observed', metrics['n_total'], evaluation.sum(), 'voxel_metrics.json')
        check('confusion_n_equals_observed', counts['reported_confusion_samples'], evaluation.sum(), 'voxel_metrics.json')
        checks.append({'check': 'plot_not_larger_than_metrics', 'actual': counts['reported_plot_samples'],
                       'expected': counts['reported_metrics_samples'],
                       'status': ('pass' if counts['reported_plot_samples'] <= counts['reported_metrics_samples']
                                  else 'mismatch'), 'source': 'voxel_metrics.json'})
    if threshold_scan:
        counts['threshold_scan_samples'] = int(threshold_scan['n'])
        check('threshold_n_equals_observed', threshold_scan['n'], evaluation.sum(), 'voxel_threshold_comparison.json')
    return counts, checks


def export_sample_inventory(frame, split, raw_sheet1, root, checkpoint_root):
    import torch
    from .geo_modeling.voxel_grid import load_area_volume_from_excel

    root, checkpoint_root = Path(root), Path(checkpoint_root)
    directory = root / 'sample_audit'
    directory.mkdir(parents=True, exist_ok=True)
    records, checks, checkpoint_rows, per_hole_rows, reliability_warnings = [], [], [], [], []

    def record(area, stage, name, count, unit, source, role):
        records.append(dict(area=int(area), stage=stage, name=name, count=int(count), unit=unit,
                            source=source, role=role))

    source_area = pd.to_numeric(raw_sheet1['mining_area'], errors='coerce')
    source_grade = (split.get('grade_data') or {}).get('intersections', pd.DataFrame())
    for area in (1, 2, 3):
        raw = raw_sheet1[source_area.eq(area)]
        merged = frame[frame.mining_area.eq(area)]
        record(area, 'source', 'Sheet1_rows', len(raw), 'logged_interval_row', 'source Sheet1', 'not unique voxels')
        record(area, 'source', 'truth_fused_rows', len(merged), 'atomic_interval_row', 'Sheet1/10/11 union',
               'split intervals after union, not added drillholes')
        record(area, 'source', 'source_holes', merged.hole_id.nunique(), 'unique_area_hole', 'source Excel', 'independent grouping unit')
        hole_sets = {}
        split_rows_total = 0
        for key in ('train', 'val', 'test'):
            subset = split[f'{key}_df']
            subset = subset[subset.mining_area.eq(area)]
            hole_sets[key] = set(subset.hole_id.astype(str))
            split_rows_total += len(subset)
            record(area, 'current_source_split', key + '_holes', len(hole_sets[key]), 'unique_area_hole',
                   'current deterministic spatial whole-hole split', 'not claimed as saved model split unless matched')
            record(area, 'current_source_split', key + '_rows', len(subset), 'atomic_interval_row',
                   'current deterministic spatial whole-hole split', 'source rows not patch visits')
        overlapping = len(hole_sets['train'] & hole_sets['val']) + len(hole_sets['train'] & hole_sets['test']) + len(hole_sets['val'] & hole_sets['test'])
        checks.extend([dict(area=area, check='current_split_hole_overlap', actual=overlapping, expected=0,
                            status='pass' if overlapping == 0 else 'mismatch', source='current source split'),
                       dict(area=area, check='current_split_row_partition', actual=split_rows_total, expected=len(merged),
                            status='pass' if split_rows_total == len(merged) else 'mismatch', source='current source split')])
        area_dir = root / f'area{area}'
        excel = area_dir / 'voxel_predictions.xlsx'
        if not excel.exists():
            checks.append(dict(area=area, check='prediction_Excel_available', status='unavailable', source=str(excel)))
            continue
        checkpoint = checkpoint_root / f'acawlr_voxel_area{area}' / 'best_model_voxel.pt'
        if not checkpoint.exists():
            checkpoint = checkpoint.with_name('last_model_voxel.pt')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        metadata = saved['artifact_metadata']
        print(f'[INFO] reading area{area} original prediction Excel for population audit', flush=True)
        volume = load_area_volume_from_excel(area, excel)
        metrics_path = area_dir / 'voxel_metrics.json'
        metrics = json.loads(metrics_path.read_text('utf-8')) if metrics_path.exists() else None
        threshold_path = area_dir / 'voxel_threshold_comparison.json'
        threshold = json.loads(threshold_path.read_text('utf-8')) if threshold_path.exists() else None
        counts, volume_checks = audit_volume_population(volume, metadata, metrics, threshold)
        for check in volume_checks:
            checks.append(dict(area=area, **check))
        for name, count in counts.items():
            if name.endswith('_rate') or name.endswith('_ratio'):
                continue
            record(area, 'saved_train_grid', name, count, 'unique_voxel_cell', str(excel),
                   'unknown is not negative; these are train-grid counts, not independent test performance')
        classification = volume.get('classification_eval_mask', volume.get('classification_observation_mask'))
        hole_index = volume.get('observation_hole_index')
        if hole_index is not None:
            selection = np.asarray(classification, dtype=bool) & np.asarray(volume['valid_mask'], dtype=bool)
            identifiers, sizes = np.unique(np.asarray(hole_index)[selection], return_counts=True)
            valid_ids = identifiers >= 0
            record(area, 'saved_train_grid', 'observed_holes_in_evaluation', valid_ids.sum(), 'unique_saved_hole_index',
                   str(excel), 'not necessarily all current source training holes')
            for identifier, count in zip(identifiers[valid_ids], sizes[valid_ids]):
                per_hole_rows.append(dict(area=area, saved_hole_index=int(identifier), observed_cells=int(count)))
        support = saved.get('validation_support', {})
        if support and not support.get('ok', False):
            reliability_warnings.append(dict(area=area, scope='saved_validation',
                                             status=support.get('status'), reason=support.get('reason'),
                                             n=support.get('n_valid'), holes=support.get('n_holes')))
        for name in ('n_valid', 'positive_count', 'negative_count', 'n_holes'):
            if name in support:
                record(area, 'saved_validation', name, support[name],
                       'unique_hole' if name == 'n_holes' else 'unique_voxel_cell', str(checkpoint),
                       support.get('status', 'unknown'))
        checkpoint_rows.append(dict(area=area, checkpoint=str(checkpoint), epoch=int(saved['epoch']) + 1,
                                    validation_status=support.get('status'), validation_n=support.get('n_valid'),
                                    classification_loss=metadata.get('classification_loss'),
                                    train_sampling=json.dumps(metadata.get('train_sampling'), ensure_ascii=False),
                                    validation_sampling=json.dumps(metadata.get('validation_sampling'), ensure_ascii=False)))
        if len(source_grade):
            intervals = source_grade[source_grade.area_id.eq(area)]
            good = intervals.qc_status.eq('valid')
            record(area, 'grade', 'valid_source_grade_intersections', good.sum(), 'assayed_body_intersection',
                   'Sheet10/11 source', 'multiple bodies in same hole are not independent holes')
            record(area, 'grade', 'source_grade_holes', intervals.loc[good, 'hole_id_norm'].nunique(),
                   'unique_area_hole', 'Sheet10/11 source', 'not grade prediction cells')
        grade_excel = area_dir / 'predicted_grade.xlsx'
        if grade_excel.exists():
            predicted_grade = pd.read_excel(grade_excel)
            record(area, 'grade', 'predicted_grade_cells', len(predicted_grade), 'predicted_grid_cell',
                   str(grade_excel), 'not additional measured grade samples')
        grade_checkpoint = checkpoint.parent / 'grade_refresh' / 'grade_head_model.pt'
        if grade_checkpoint.exists():
            grade_saved = torch.load(grade_checkpoint, map_location='cpu', weights_only=False)
            grade_training = grade_saved.get('grade_training', {})
            if 'observed_voxels' in grade_training:
                record(area, 'grade', 'grade_training_observed_cells', grade_training['observed_voxels'],
                       'assayed_training_voxel', str(grade_checkpoint), 'not predicted cells or whole-region grade validation')
                reliability_warnings.append(dict(area=area, scope='grade_training',
                                                 n=grade_training['observed_voxels'],
                                                 reason='sparse_training_only_grade_no_independent_validation_claim'))
            del grade_saved
        tabular_path = root.parent / f'tabular_area{area}' / 'tabular_input_audit.json'
        if tabular_path.exists():
            tabular = json.loads(tabular_path.read_text('utf-8'))
            availability = tabular.get('availability_shortcut_audit', [])
            if availability:
                row_counts = [int(item['rows']) for item in availability if 'rows' in item]
                if row_counts:
                    record(area, 'tabular', 'tabular_max_available_training_rows', max(row_counts),
                           'atomic_interval_feature_row', str(tabular_path), 'feature-specific valid rows differ; not voxels')
        uranium_path = root.parent / 'uranium' / f'uranium_compare_{area}.json'
        if uranium_path.exists():
            uranium = json.loads(uranium_path.read_text('utf-8'))
            record(area, 'projection', 'native_model_xy_comparison', uranium['full_common_domain']['n'],
                   'unique_model_xy_cell', str(uranium_path), 'spatially correlated, not independent holes')
            record(area, 'projection', 'resampled_display_comparison', uranium.get('resampled_display_domain', {}).get('n', 0),
                   'interpolated_display_pixel', str(uranium_path), 'must not be called original samples')
        print(f'[INFO] area{area} sample inventory: support={counts["inference_support_cells"]} '
              f'observed={counts["observed_evaluation_cells"]} unknown={counts["unknown_support_cells"]}', flush=True)
        del saved, volume
    long_table = pd.DataFrame(records)
    check_table = pd.DataFrame(checks)
    code_table, parse_failures = sample_count_code_inventory(Path(__file__).parent)
    with pd.ExcelWriter(directory / 'sample_count_inventory.xlsx') as writer:
        long_table.to_excel(writer, sheet_name='all_units', index=False)
        check_table.to_excel(writer, sheet_name='consistency_checks', index=False)
        pd.DataFrame(checkpoint_rows).to_excel(writer, sheet_name='saved_checkpoint_context', index=False)
        pd.DataFrame(per_hole_rows).to_excel(writer, sheet_name='observed_cells_per_hole', index=False)
        pd.DataFrame(reliability_warnings).to_excel(writer, sheet_name='reliability_warnings', index=False)
        code_table.to_excel(writer, sheet_name='sample_count_code_sites', index=False)
        pd.DataFrame(parse_failures).to_excel(writer, sheet_name='static_scan_failures', index=False)
        (split.get('grade_data') or {}).get('support_summary', pd.DataFrame()).to_excel(writer, sheet_name='body_support', index=False)
    long_table.to_csv(directory / 'sample_count_inventory.csv', index=False, encoding='utf-8-sig')
    check_table.to_csv(directory / 'sample_consistency_checks.csv', index=False, encoding='utf-8-sig')
    plot_sample_inventory(long_table, directory / 'sample_count_comparison.png')
    code_table.to_csv(directory / 'sample_count_code_inventory.csv', index=False, encoding='utf-8-sig')
    plot_sample_code_inventory(code_table, directory / 'sample_count_code_inventory.png')
    audit = {'checks': len(check_table), 'mismatches': check_table[check_table.status.eq('mismatch')].to_dict('records'),
             'source_sample_units_kept_separate': True, 'unknown_used_as_negative': False,
             'saved_voxel_metrics_split': 'train_grid_not_independent_test',
             'historical_15600_label_population': 'not_found_not_fabricated',
             'source_splits': 'current_reconstructed_spatial_splits_not_guaranteed_checkpoint_hole_identity'}
    audit.update(static_code_sites=len(code_table), static_parse_failures=parse_failures,
                 static_scan_is_not_runtime_coverage=True, reliability_warnings=reliability_warnings)
    (directory / 'sample_count_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    return long_table, check_table


def sample_count_code_inventory(root):
    pattern = re.compile(r'(^n_samples$|^num_samples$|^sample_count$|^n_total$|^n_plot$|'
                         r'samples_per_epoch|patches_per_epoch|^n_(pos|neg|valid|holes)$|'
                         r'(min|max)_samples|positive_count|negative_count|observed_voxels)')
    rows, failures = [], []
    for path in sorted(Path(root).rglob('*.py')):
        if any(part in ('tests', '__pycache__', '.venv', 'figure', '_preview') for part in path.parts):
            continue
        try:
            text = path.read_text('utf-8-sig')
            tree = ast.parse(text)
        except (SyntaxError, UnicodeError) as exc:
            failures.append(dict(path=str(path), error=str(exc)))
            continue
        lines = text.splitlines()
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.arg):
                names.append(node.arg)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names.extend(child.id for target in targets for child in ast.walk(target) if isinstance(child, ast.Name))
            elif isinstance(node, ast.keyword) and node.arg:
                names.append(node.arg)
            for name in names:
                if pattern.search(name):
                    rows.append(dict(path=str(path.relative_to(root)), line=node.lineno, symbol=name,
                                     code=lines[node.lineno - 1].strip()[:500],
                                     role='static_count_site_not_a_measured_population'))
    return pd.DataFrame(rows, columns=['path', 'line', 'symbol', 'code', 'role']), failures


def plot_sample_code_inventory(frame, output):
    apply_acawlr_style()
    counts = frame.groupby('path').size().sort_values(ascending=False).head(20).sort_values()
    figure, axis = plt.subplots(figsize=(11, 8), layout='constrained')
    bars = axis.barh(counts.index, counts.values, color='#fc8d59')
    axis.bar_label(bars, padding=3, fontsize=8)
    axis.set(xlabel='Count-related code sites (NOT data samples)',
             title='样本计数代码位置扫描（前20模块；静态定位不等于运行验证）')
    figure.savefig(output, dpi=170, bbox_inches='tight')
    plt.close(figure)


def plot_sample_inventory(frame, output):
    apply_acawlr_style()
    figure, axes = plt.subplots(2, 2, figsize=(17, 10), layout='constrained')
    panels = [
        ('源区间（不是体素）', [('Sheet1_rows', 'Sheet1 rows'), ('truth_fused_rows', 'Truth-union atomic rows')], False),
        ('当前空间分组：钻孔数（不是样本行数）', [('train_holes', 'Train holes'), ('val_holes', 'Validation holes'), ('test_holes', 'Test holes')], False),
        ('已保存训练网格：支持区不等于真实观测', [('inference_support_cells', 'Support cells'), ('observed_positive_cells', 'Known positive'),
          ('observed_negative_cells', 'Known negative'), ('unknown_support_cells', 'Unknown; not negative')], True),
        ('指标与成图计数（单位不同，不可相加）', [('reported_confusion_samples', 'CM real observed 3D cells'),
          ('native_model_xy_comparison', 'Native 2D comparison cells'), ('resampled_display_comparison', 'Resampled display pixels')], True)]
    colors = ['#fdd49e', '#fc8d59', '#d94801', '#a9a9a9']
    positions = np.arange(3)
    for axis, (title, fields, logarithmic) in zip(axes.ravel(), panels):
        width = .8 / len(fields)
        for index, (key, label) in enumerate(fields):
            values = [float(frame.loc[frame.area.eq(area) & frame.name.eq(key), 'count'].sum())
                      for area in (1, 2, 3)]
            locations = positions + (index - (len(fields) - 1) / 2) * width
            bars = axis.bar(locations, values, width, label=label, color=colors[index])
            axis.bar_label(bars, labels=[f'{int(value):,}' for value in values], padding=3, fontsize=8, rotation=45)
        axis.set(xticks=positions, xticklabels=['area1', 'area2', 'area3'], title=title, ylabel='Count')
        if logarithmic:
            axis.set_yscale('symlog', linthresh=1)
            axis.set_ylim(0, max(float(frame[frame.name.isin([name for name, _ in fields])]['count'].max()), 1) * 8)
        else:
            axis.margins(y=.28)
        axis.legend(fontsize=8, loc='upper right')
    figure.suptitle('样本数量审计：区间、钻孔、观测体素、预测格网和重采样像素分开统计', fontsize=15)
    figure.savefig(output, dpi=170, bbox_inches='tight')
    plt.close(figure)
