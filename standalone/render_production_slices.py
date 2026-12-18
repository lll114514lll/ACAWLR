import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.standalone.recompute_production_resources import aligned_masks, clean_json, fingerprint
from ACAWLR.standalone.render_production_isosurfaces import selected_domains
from ACAWLR.visual.grade_viz import _robust_nonnegative_norm, plot_orebody_grade_3d
from ACAWLR.visual.prospect_mapper import plot_depth_slices


def threshold_body(probability, meta, geometry, excluded, threshold):
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Threshold must be finite and within [0, 1]')
    domain, _ = selected_domains(probability, meta, geometry, excluded)
    body = domain & (probability >= threshold)
    return domain, body, np.where(body, probability, np.nan)


def render(run, output, thresholds=(.60,)):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory; historical figures are read-only')
    thresholds = [float(value) for value in thresholds]
    if not thresholds or any(not np.isfinite(value) or not 0 <= value <= 1 for value in thresholds):
        raise ValueError('Thresholds must be finite and within [0, 1]')
    names = ['p{:03d}'.format(round(value * 100)) for value in thresholds]
    if len(set(names)) != len(names):
        raise ValueError('Threshold directory names must be distinct')
    production = run / 'production'
    paths = [production / 'voxel_predictions.xlsx', production / 'production_interpretation_domains.npz',
             production / 'production_3d/probability_grade_3d_predicted.png',
             production / 'production_3d/production_3d_manifest.json']
    inputs = [fingerprint(path) for path in paths]
    print('Loading original formal production probabilities and grades; no training/inference', flush=True)
    volume = load_area_volume_from_excel(1, paths[0])
    probability, meta = volume['probability_raw'], volume['voxel_meta']
    saved = aligned_masks(paths[1], meta, ('geometry', 'excluded'))
    reference_domain, reference_body, _ = threshold_body(
        probability, meta, saved['geometry'], saved['excluded'], .60)
    grade = np.asarray(volume['predicted_conditional_grade_pct'], dtype=np.float32)
    grade_valid = np.asarray(volume['grade_prediction_valid_mask'])
    if grade.shape != probability.shape or grade_valid.shape != probability.shape:
        raise ValueError('Predicted grade/support shape mismatch')
    support = np.isfinite(grade_valid) & (grade_valid > .5) & np.isfinite(grade) & (grade >= 0)
    norm = _robust_nonnegative_norm(grade[reference_body & support])
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Source artifacts changed during loading')
    output.mkdir(parents=True, exist_ok=False)
    scenarios, masks = [], {'production_geometry': reference_domain}
    for threshold, name in zip(thresholds, names):
        directory = output / name
        directory.mkdir()
        domain, body, slice_probability = threshold_body(
            probability, meta, saved['geometry'], saved['excluded'], threshold)
        title = 'area1 生产域概率切片 | P ≥ {:.2f}\n与同目录三维品位图使用同一矿体掩膜；左下：最大连通区'.format(threshold)
        plot_depth_slices(meta['x_coords'], meta['y_coords'], meta['z_coords'], slice_probability,
                          input_order='DHW', threshold=threshold, voxel_meta=meta,
                          save_dir=str(directory), figure_title=title)
        slice_audit = json.loads((directory / 'depth_slices_audit.json').read_text(encoding='utf-8'))
        if slice_audit['threshold_voxel_count'] != int(body.sum()):
            raise RuntimeError('Slice body differs from grade-render body')
        grade_path = directory / 'probability_grade_3d_predicted.png'
        figure = plot_orebody_grade_3d(
            probability, meta, body_mask=body,
            grade_result={'conditional_grade_pct': grade,
                          'grade_semantics': 'model_prediction_including_unvalidated_extrapolation'},
            grade_support_mask=support, norm=norm, area_label='area1',
            title_suffix='生产域 P ≥ {:.2f}'.format(threshold), save_path=str(grade_path))
        if figure is not None:
            plt.close(figure)
        masks[name] = body
        scenarios.append({'threshold': threshold, 'body_voxels': int(body.sum()),
                          'grade_valid_body_voxels': int((body & support).sum()),
                          'outside_production_geometry_voxels': int((body & ~domain).sum()),
                          'slice_image': str(directory / 'depth_slices.png'),
                          'grade_image': str(grade_path) if figure is not None else None,
                          'selected_slices': slice_audit['selected']})
        print('{}: {} voxels'.format(name, int(body.sum())), flush=True)
    np.savez_compressed(output / 'production_body_masks.npz', **masks,
                        **{key: meta[key] for key in ('x_coords', 'y_coords', 'z_coords', 'spacing')})
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Source artifacts changed during rendering')
    report = {'status': 'complete', 'source_run': str(run), 'inputs': inputs,
              'input_hashes_unchanged': True, 'role': 'production_interpretation_not_independent_evaluation',
              'body_policy': 'saved_geometry & ~excluded & valid_inference & raw_probability>=threshold',
              'probabilities_modified': False, 'training_performed': False, 'new_inference_performed': False,
              'resources_recomputed': False, 'configured_production_threshold_changed': False,
              'slice_colors': 'raw_mineralization_probability_0_to_1',
              'grade_colors': 'predicted_conditional_grade_pct_not_probability',
              'grade_color_limits': [float(norm.vmin), float(norm.vmax)],
              'grade_color_reference_body_threshold': .60,
              'source_geometry_voxels': int(reference_domain.sum()),
              'reference_p060_body_voxels': int(reference_body.sum()), 'scenarios': scenarios,
              'cautions': ['Representative Z slices are selected separately for each threshold; see exact Z in audit.',
                           'Grade surfaces reuse existing display smoothing; saved masks and slice cells are unsmoothed.',
                           'Outside-domain high scores are not silently added; no geometry reconstruction performed.']}
    (output / 'production_slices_render_audit.json').write_text(
        json.dumps(clean_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    shutil.copy2(__file__, output / Path(__file__).name)
    print('Saved: {}'.format(output), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description='Threshold-matched production probability slices and predicted-grade surfaces')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--thresholds', type=float, nargs='+', default=[.60])
    args = parser.parse_args()
    render(args.run, args.output, args.thresholds)


if __name__ == '__main__':
    main()
