"""Read-only source, isolated runtime and exported-data diagnostics; never trains."""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


EXCLUDED = {'tests', '__pycache__', 'docs', 'figure', 'figures', 'results', 'checkpoints',
            'data_stats', 'figures_bottom', 'figures_thickness', 'standalone'}
CORE_APIS = {
    'ACAWLR.data_utils': ['read_drillhole_data'],
    'ACAWLR.datasets': ['AugmentedTabularDataset', 'split_frames_by_hole_key'],
    'ACAWLR.oof_spatial_support': ['fold_spatial_support', 'Sheet7SoftReference'],
    'ACAWLR.sedimentary_interface': ['SedimentaryInterface', 'geometry_loss'],
    'ACAWLR.networks': ['ASPNN'],
    'ACAWLR.models': ['GeologicalGNNWR'],
    'ACAWLR.voxel_prediction': ['VoxelPredictionPipeline', 'run_voxel_prediction'],
    'ACAWLR.geo_modeling.current_geo_mask': ['ensure_current_geo_mask'],
    'ACAWLR.geo_modeling.geology_products': ['write_geology_products'],
    'ACAWLR.geo_modeling.projection_source': ['load_geology_projection'],
    'ACAWLR.visual.uranium_viz': ['write_uranium_comparison'],
    'ACAWLR.visual.shapley_viz': ['ShapleyExplainer'],
    'ACAWLR.run_example': ['generate_deferred_viz', 'compare_with_uranium_reference'],
    'ACAWLR': ['ASPNN', 'GeologicalGNNWR', 'VoxelPredictionPipeline'],
    'ACAWLR.visual': ['ShapleyExplainer', 'plot_threshold_analysis'],
}
DATAFLOW = [
    ('Sheet1/source workbook', 'ACAWLR.data_utils', 'observed intervals; targets stay authoritative'),
    ('ACAWLR.data_utils', 'ACAWLR.datasets', 'hole-wise splits and preprocessing'),
    ('ACAWLR.datasets', 'ACAWLR.oof_spatial_support', 'fit-fold spatial/Sheet7 support; no synthetic labels'),
    ('ACAWLR.datasets', 'ACAWLR.voxel_prediction', 'voxel channels, observations, padding and inference masks'),
    ('ACAWLR.voxel_prediction', 'ACAWLR.networks', '3D ASPNN training/inference'),
    ('ACAWLR.oof_spatial_support', 'ACAWLR.models', 'dual-prior GNNWR; fold-local provenance required'),
    ('prediction Excel', 'ACAWLR.geo_modeling.geology_products', 'raw probability; not NPZ probability'),
    ('Sheet1 + Sheet10/11', 'ACAWLR.geo_modeling.current_geo_mask', 'observation-conditioned post-inference geometry'),
    ('ACAWLR.geo_modeling.current_geo_mask', 'ACAWLR.geo_modeling.geology_products', 'same main geometry for 3D/projection/volume'),
    ('projection Excel + Sheet7', 'ACAWLR.visual.uranium_viz', 'raw descriptive metrics; display-only smoothing'),
    ('GNNWR', 'ACAWLR.visual.shapley_viz', 'tabular conditional attribution, not native 3D ASPNN SHAP'),
]


def record(check, status, detail, **extra):
    return {'check': check, 'status': status, 'detail': str(detail), **extra}


def scan_sources(package_root):
    package_root = Path(package_root).resolve()
    modules, trees, checks, edges = {}, {}, [], []
    for path in sorted(package_root.rglob('*.py')):
        relative = path.relative_to(package_root)
        if any(part in EXCLUDED or part.startswith(('.', '_backup', '_preview')) for part in relative.parts):
            continue
        parts = [package_root.name, *relative.with_suffix('').parts]
        if parts[-1] == '__init__':
            parts.pop()
        module = '.'.join(parts)
        modules[module] = str(path)
        try:
            source = path.read_text(encoding='utf-8-sig')
            trees[module] = ast.parse(source, filename=str(path))
            compile(source, str(path), 'exec')
        except (SyntaxError, UnicodeError, OSError) as exc:
            checks.append(record(f'syntax:{module}', 'ERROR', exc, path=str(path)))
    external = {}
    for module, tree in trees.items():
        path = Path(modules[module])
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                try:
                    base = importlib.util.resolve_name('.' * node.level + (node.module or ''), package) if node.level else node.module
                except (ValueError, ImportError) as exc:
                    checks.append(record(f'import:{module}:{node.lineno}', 'ERROR', exc))
                    continue
                if base:
                    targets = [base]
                    targets += [base + '.' + alias.name for alias in node.names
                                if base + '.' + alias.name in modules]
            for target in targets:
                local = target == package_root.name or target.startswith(package_root.name + '.')
                edges.append({'source': module, 'target': target, 'line': node.lineno,
                              'kind': 'local' if local else 'external'})
                if local and target not in modules:
                    target_path = package_root.parent.joinpath(*target.split('.'))
                    if not target_path.is_dir():
                        checks.append(record(f'import:{module}:{node.lineno}', 'ERROR',
                                             f'missing local module {target}', path=modules[module]))
                elif not local:
                    top = target.partition('.')[0]
                    if top not in external:
                        try:
                            external[top] = importlib.util.find_spec(top) is not None
                        except (ValueError, ImportError, AttributeError):
                            external[top] = False
    for name, available in sorted(external.items()):
        checks.append(record(f'dependency:{name}', 'PASS' if available else 'WARN',
                             'top-level module discoverable; nested APIs not guaranteed' if available else
                             'not installed/discoverable; may be optional or script-mode-only'))
    checks.insert(0, record('source_inventory', 'PASS', f'{len(modules)} active Python files; excluded outputs/tests/backups'))
    return modules, edges, checks


def worker(payload):
    import importlib

    if payload['kind'] == 'import':
        module = importlib.import_module(payload['module'])
        for name in payload.get('apis', []):
            if not callable(getattr(module, name, None)):
                raise TypeError(f'{payload["module"]}.{name} missing or not callable')
        public_names = getattr(module, '__all__', []) if payload.get('public_exports') else []
        failures = []
        for name in public_names:
            try:
                getattr(module, name)
            except Exception as exc:
                failures.append(f'{name}: {type(exc).__name__}: {exc}')
        if failures:
            raise ImportError('public exports unavailable: ' + '; '.join(failures))
        return {'module': module.__name__, 'callable_apis': payload.get('apis', []),
                'public_exports_checked': len(public_names)}
    if payload['kind'] == 'contracts':
        import numpy as np
        import torch
        from ACAWLR.models import GeologicalGNNWR
        from ACAWLR.networks import ASPNN
        from ACAWLR.voxel_output_contract import interpretation_domains, masked_max_projection
        from ACAWLR.visual.probability_display import smooth_probability_display

        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = GeologicalGNNWR(3, spatial_dim=3, aniso_feat_dim=2, n_priors=2).eval()
        with torch.no_grad():
            result = model(torch.zeros(4, 3), torch.zeros(4, 3), aniso_encoding=torch.zeros(4, 2),
                           prior_probability=torch.full((4, 2), .5), prior_available=torch.ones(4, 2, dtype=torch.bool))
            backbone = ASPNN(geo_channels=2, base_channels=4, n_levels=1,
                             n_coefficients=2, use_attention_fusion=False).eval()
            volume = backbone(torch.zeros(1, 2, 6, 6, 6))
        if result.shape != (4, 1) or not torch.isfinite(result).all():
            raise ValueError('dual-prior GNNWR forward returned invalid output')
        if volume.shape != (1, 1, 6, 6, 6) or not torch.isfinite(volume).all():
            raise ValueError('ASPNN forward returned invalid output')
        probability = np.full((3, 5, 5), .7)
        geology = np.zeros_like(probability, dtype=bool)
        geology[1, 1:4, 1:4] = True
        meta = {'spacing': (25., 25., 5.)}
        projection = masked_max_projection(probability, interpretation_domains(probability, meta, geology)['geology'])
        display, audit = smooth_probability_display(projection, np.arange(5)*25., np.arange(5)*25., 37.5)
        if not np.array_equal(np.isfinite(projection), np.isfinite(display)):
            raise ValueError('display smoothing changed finite domain')
        return {'gnnwr_forward_shape': list(result.shape), 'aspnn_forward_shape': list(volume.shape),
                'projection_display_domain': audit['finite_domain_unchanged'],
                'scope': 'tiny CPU forward/data contracts only; no trained checkpoint or training loop verified'}
    if payload['kind'] == 'artifacts':
        import numpy as np
        import pandas as pd
        from ACAWLR.geo_modeling.projection_source import load_geology_projection

        directory = Path(payload['directory'])
        values, _, _, source = load_geology_projection(directory)
        raw = pd.read_excel(directory/'geology_projection_values.xlsx')
        display = pd.read_excel(directory/'geology_projection_display_values.xlsx')
        if not np.allclose(raw[['x', 'y']], display[['x', 'y']]) or not np.array_equal(
                raw.geology_max_probability.notna(), display.geology_display_probability.notna()):
            raise ValueError('raw/display projection coordinates or finite domains differ')
        audit = json.loads((directory/'geology_product_audit.json').read_text(encoding='utf-8'))
        spacing = audit['mask_policy']['spacing_m']
        quantities = pd.read_csv(directory/'orebody_volume_by_domain.csv')
        if not np.allclose(quantities.orebody_volume_m3, quantities.orebody_voxels*np.prod(spacing)):
            raise ValueError('volume/count/spacing mismatch')
        missing = [name for name in audit['figures'] if not (directory/name).is_file()]
        if missing:
            raise FileNotFoundError(f'audited figures absent: {missing}')
        details = {'projection_pixels': int(np.isfinite(values).sum()), 'probability_source': source['source_excel'],
                   'scope': 'projection/volume/figure artifacts; raw voxel threshold footprints not recomputed'}
        metrics_path = directory/'voxel_metrics.json'
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
            details.update(metrics_split=metrics.get('split'), metrics_threshold=metrics.get('threshold'),
                           metrics_threshold_source=metrics.get('threshold_source'))
        if payload.get('deep'):
            from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
            from ACAWLR.geo_modeling.stratiform_mask import load_geo_mask_for
            from ACAWLR.voxel_output_contract import interpretation_domains, masked_max_projection

            volume = load_area_volume_from_excel(payload['area'], directory/'voxel_predictions.xlsx')
            meta = volume['voxel_meta']
            mask, reason = load_geo_mask_for(directory/'gempy_stratiform_geo_mask.npz',
                volume['probability_raw'].shape, meta['x_coords'], meta['y_coords'], meta['z_coords'])
            if mask is None:
                raise ValueError(reason)
            controls = (audit.get('geometry_evidence') or {}).get('source_borehole_controls', [])
            control_columns = np.zeros(mask.shape[1:], dtype=bool)
            for control in controls:
                column = np.abs(np.asarray(meta['x_coords'])-control['x']).argmin()
                row = np.abs(np.asarray(meta['y_coords'])-control['y']).argmin()
                control_columns[row, column] = True
            domain = interpretation_domains(volume['probability_raw'], meta, mask,
                audit['boundary_band_m'], control_columns if controls else None)['geology']
            expected = masked_max_projection(volume['probability_raw'], domain)
            if not np.allclose(expected, values, equal_nan=True, atol=1e-8):
                raise ValueError('projection Excel not synchronized with raw voxel Excel/current mask')
            for threshold in (.6, .7, .8):
                if not np.array_equal(raw[f'geology_footprint_{threshold:.2f}'], (expected >= threshold).ravel()):
                    raise ValueError(f'raw threshold footprint mismatch at {threshold}')
            details['scope'] = 'raw voxel Excel/current mask/projection/thresholds/volume/figures verified; no NPZ probabilities read'
        return details
    raise ValueError(f'unknown worker kind {payload["kind"]}')


def isolated_check(check, payload, root, timeout):
    environment = dict(os.environ, MPLBACKEND='Agg', PYTHONIOENCODING='utf-8',
                       PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1')
    command = [sys.executable, '-m', 'ACAWLR.project_probe', '--worker', json.dumps(payload)]
    started = time.monotonic()
    try:
        process = subprocess.run(command, cwd=root, env=environment, capture_output=True,
                                 text=True, encoding='utf-8', errors='replace', timeout=timeout)
        marker = '__ACAWLR_PROBE_RESULT__'
        lines = [line[len(marker):] for line in process.stdout.splitlines() if line.startswith(marker)]
        if not lines:
            return record(check, 'ERROR', 'worker produced no diagnostic result',
                          returncode=process.returncode, stderr=process.stderr[-4000:])
        result = json.loads(lines[-1])
        result.update(check=check, seconds=round(time.monotonic()-started, 3),
                      returncode=process.returncode, stderr=process.stderr[-4000:])
        return result
    except subprocess.TimeoutExpired:
        return record(check, 'ERROR', f'isolated check timed out after {timeout}s')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'results'/'project_probe')
    parser.add_argument('--static-only', action='store_true')
    parser.add_argument('--import-all', action='store_true', help='Opt-in import every active module; imports may have module-defined side effects')
    parser.add_argument('--deep-artifacts', action='store_true', help='Also recompute raw voxel Excel projection and threshold contracts')
    parser.add_argument('--timeout', type=float, default=90.)
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        try:
            details = worker(json.loads(args.worker))
            result = record('worker', 'PASS', 'verified in isolated process', evidence=details)
        except Exception as exc:
            result = record('worker', 'ERROR', f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        print('__ACAWLR_PROBE_RESULT__'+json.dumps(result, ensure_ascii=False))
        return int(result['status'] == 'ERROR')
    if not args.timeout > 0:
        parser.error('--timeout must be positive')
    root = args.root.resolve()
    modules, edges, checks = scan_sources(root/'ACAWLR')
    if not args.static_only:
        targets = sorted(modules) if args.import_all else sorted(CORE_APIS)
        for module in targets:
            entry = isolated_check(f'runtime:{module}', {'kind': 'import', 'module': module,
                'apis': CORE_APIS.get(module, []), 'public_exports': module in {'ACAWLR', 'ACAWLR.visual'}}, root, args.timeout)
            checks.append(entry)
            print(f'[{entry["status"]}] {entry["check"]}: {entry["detail"]}', flush=True)
        checks.append(isolated_check('runtime:small_forward_and_domain_contracts', {'kind': 'contracts'}, root, args.timeout))
        for area in (1, 2):
            directory = root/'ACAWLR'/'figure'/'voxel'/f'area{area}'
            if not directory.exists():
                checks.append(record(f'artifacts:area{area}', 'WARN', 'no current output directory'))
                continue
            checks.append(isolated_check(f'artifacts:area{area}', {'kind': 'artifacts', 'directory': str(directory),
                'area': area, 'deep': args.deep_artifacts}, root, args.timeout))
    checks.append(record('capability:native_3d_ASPNN_Shapley', 'WARN',
        'no native 3D ASPNN Shapley branch; optional high-voxel GNNWR attribution explains GNNWR, not ASPNN'))
    capability_path = root/'ACAWLR'/'figure'/'capability_report.json'
    if capability_path.exists():
        try:
            capability = json.loads(capability_path.read_text(encoding='utf-8'))
            for component in capability.get('components', []):
                supported = bool(component.get('formal_predictable'))
                checks.append(record('saved_capability:'+str(component.get('component')),
                    'PASS' if supported else 'WARN',
                    f'{component.get("status")}: {component.get("reason")}',
                    evidence=component, source=str(capability_path),
                    scope='saved capability report, not independently retrained/reverified'))
        except (ValueError, OSError) as exc:
            checks.append(record('saved_capability', 'ERROR', exc))
    counts = {status: sum(entry['status'] == status for entry in checks) for status in ('PASS', 'WARN', 'ERROR')}
    report = {'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'python': sys.executable,
        'root': str(root), 'summary': counts, 'checks': checks, 'modules': modules,
        'import_edges': edges, 'declared_dataflow': DATAFLOW,
        'limitations': ['AST graph is import dependency, not proof that every branch is executed',
            'declared_dataflow is documented architecture, not a dynamic trace of real training',
            'callable API and tiny CPU forwards do not verify full training, checkpoint quality, CUDA or OOF leakage',
            'static-only skips runtime/data checks; default runtime checks core APIs, not every module',
            'missing external dependencies may be optional; inspect WARN and actual runtime failure',
            '--import-all executes module initialization; cannot guarantee third-party/project imports have no side effects']}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    with (args.output/'checks.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['check', 'status', 'detail'], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(checks)
    with (args.output/'import_edges.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['source', 'target', 'line', 'kind'])
        writer.writeheader()
        writer.writerows(edges)
    print(f'Probe: {counts}; report -> {args.output.resolve()}')
    return int(counts['ERROR'] > 0)


if __name__ == '__main__':
    raise SystemExit(main())
