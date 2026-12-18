import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np

from ACAWLR.geo_modeling.render_excel_gempy_thresholds import LEVELS, _plot_isosurfaces
from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.standalone.recompute_production_resources import aligned_masks, clean_json, fingerprint
from ACAWLR.voxel_output_contract import output_domains


def selected_domains(probability, meta, geometry, excluded):
    probability = np.asarray(probability)
    geometry, excluded = np.asarray(geometry, bool), np.asarray(excluded, bool)
    if geometry.shape != probability.shape or excluded.shape != probability.shape:
        raise ValueError('Production geometry/exclusion shape mismatch')
    domain = geometry & ~excluded & output_domains(probability, meta)['prediction']
    masks = {'p{:03d}'.format(round(level * 1000)): domain & (probability >= level) for level in LEVELS}
    return domain, masks


def render(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory; historical figures are read-only')
    production = run / 'production'
    paths = [production / 'voxel_predictions.xlsx', production / 'production_interpretation_domains.npz',
             production / 'production_3d/probability_grade_3d_predicted.png',
             production / 'production_3d/production_3d_manifest.json', run / 'run_status.json']
    inputs = [fingerprint(path) for path in paths]
    status = json.loads(paths[-1].read_text(encoding='utf-8'))
    if status['status'] != 'complete' or status.get('smoke_only'):
        raise ValueError('Completed formal run required')
    print('Loading the referenced grade figure original production run; no training/inference', flush=True)
    volume = load_area_volume_from_excel(1, paths[0])
    probability, meta = volume['probability_raw'], volume['voxel_meta']
    saved = aligned_masks(paths[1], meta, ('geometry', 'excluded'))
    domain, masks = selected_domains(probability, meta, saved['geometry'], saved['excluded'])
    if not domain.any():
        raise ValueError('Empty saved production geometry')
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Source artifacts changed during loading')
    output.mkdir(parents=True, exist_ok=False)
    image = output / 'orebody_isosurface_geology_constrained.png'
    _plot_isosurfaces(1, probability, meta, domain, {}, image,
                      role='production main body')
    counts = [{'threshold': float(level), 'body_voxels': int(masks['p{:03d}'.format(round(level * 1000))].sum())}
              for level in LEVELS]
    np.savez_compressed(output / 'isosurface_threshold_masks.npz', production_geometry=domain, **masks,
                        **{key: meta[key] for key in ('x_coords', 'y_coords', 'z_coords', 'spacing')})
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Original source changed during rendering')
    report = {'status': 'complete', 'image': str(image), 'source_run': str(run), 'inputs': inputs,
              'input_hashes_unchanged': True, 'role': 'production_interpretation_not_independent_evaluation',
              'reference_grade_figure_body_threshold': .60,
              'figure_thresholds': list(LEVELS), 'configured_production_threshold_changed': False,
              'training_performed': False, 'new_inference_performed': False, 'resources_recomputed': False,
              'probabilities_modified': False, 'labels_modified': False, 'grade_used_for_surface': False,
              'surface_method': 'unsmoothed_raw_probability_marching_cubes_in_saved_geometry',
              'source_geometry_voxels': int(domain.sum()), 'maximum_probability_in_geometry': float(probability[domain].max()),
              'reference_grade_p060_body_voxels': int((domain & (probability >= .60)).sum()),
              'scenarios': counts,
              'cautions': ['Threshold panels differ from the original grade figure P0.60 selection.',
                           'Meshes interpolate cell-centre scores; exact masks are saved separately.',
                           'No empty high-threshold panel is populated by lowering its threshold.']}
    (output / 'isosurface_render_audit.json').write_text(
        json.dumps(clean_json(report), indent=2, allow_nan=False), encoding='utf-8')
    shutil.copy2(__file__, output / Path(__file__).name)
    print(json.dumps(counts, indent=2), flush=True)
    print('Saved: {}'.format(image), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description='Image2-style probability isosurfaces for the referenced formal production grade run')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    render(args.run, args.output)


if __name__ == '__main__':
    main()
