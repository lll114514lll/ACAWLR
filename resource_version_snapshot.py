"""Freeze supported quantity evidence without forcing requested target values."""

import argparse
from datetime import datetime
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd


REQUESTS = {1: {'value': 756.50, 'decimals': 2, 'unit': 't'},
            2: {'value': 171.63, 'decimals': 2, 'unit': 't'}}
RESULT_COLUMNS = ('volume_m3', 'ore_tonnage_t', 'source_mean_grade_pct',
                  'source_contained_metal_t')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def compare_results(actual, expected):
    actual = actual.set_index('orebody_key').sort_index()
    expected = expected.set_index('orebody_key').sort_index()
    if not actual.index.equals(expected.index):
        raise ValueError('orebody identities changed')
    for column in RESULT_COLUMNS:
        if not np.allclose(actual[column], expected[column], rtol=1e-10,
                           atol=1e-8, equal_nan=True):
            raise ValueError(f'calculation mismatch: {column}')


def recompute_tables(vertices, triangles, intersections, density_t_m3):
    if not np.isfinite(density_t_m3) or density_t_m3 <= 0:
        raise ValueError('positive finite density required')
    results = []
    for key, body in vertices.groupby('orebody_key', sort=True):
        area, orebody = (int(value) for value in key.replace('A', '').replace('O', '').split(':'))
        source = intersections[
            intersections.area_id.eq(area) & intersections.orebody_id.eq(orebody) &
            intersections.qc_status.eq('valid')].dropna(
                subset=['x', 'y', 'top_z_m', 'bottom_z_m', 'grade_pct'])
        holes = source.groupby('hole_id_norm', sort=True).agg(
            x=('x', 'median'), y=('y', 'median'), grade_pct=('grade_pct', 'mean'))
        if holes.empty:
            raise ValueError(f'{key}: own-body grade controls missing')
        volume, integral = 0., 0.
        for part_id, part in body.groupby('part', sort=True):
            part = part.sort_values('vertex').set_index('vertex')
            distances = np.linalg.norm(
                part[['x', 'y']].to_numpy()[:, None, :] -
                holes[['x', 'y']].to_numpy()[None, :, :], axis=2)
            weights = 1. / np.maximum(distances, 1e-9) ** 2
            grades = (weights * holes.grade_pct.to_numpy()).sum(axis=1) / weights.sum(axis=1)
            exact = distances <= 1e-9
            matched = exact.any(axis=1)
            grades[matched] = holes.grade_pct.to_numpy()[exact.argmax(axis=1)[matched]]
            if not np.allclose(grades, part.source_grade_pct, rtol=1e-10, atol=1e-12):
                raise ValueError(f'{key}: frozen vertex grade differs from own source IDW')
            faces = triangles[triangles.orebody_key.eq(key) & triangles.part.eq(part_id)]
            if faces.empty or faces.triangle.duplicated().any():
                raise ValueError(f'{key}: missing or duplicate triangles')
            face_indices = faces[['vertex0', 'vertex1', 'vertex2']].to_numpy(dtype=int)
            if not np.isin(face_indices, part.index).all():
                raise ValueError(f'{key}: triangle references missing vertex')
            coordinates = part[['x', 'y']].to_numpy()
            if {'x_offset_m', 'y_offset_m', 'x_origin_m', 'y_origin_m'} <= set(part):
                coordinates = part[['x_offset_m', 'y_offset_m']].to_numpy()
                reconstructed = coordinates + part[['x_origin_m', 'y_origin_m']].to_numpy()
                if not np.allclose(reconstructed, part[['x', 'y']], rtol=0, atol=1e-8):
                    raise ValueError(f'{key}: local coordinate reconstruction mismatch')
            points = pd.DataFrame(coordinates, index=part.index).loc[
                face_indices.ravel()].to_numpy().reshape(-1, 3, 2)
            heights = (part.top_z_m - part.bottom_z_m).loc[face_indices.ravel()].to_numpy().reshape(-1, 3)
            selected = pd.Series(grades, index=part.index).loc[face_indices.ravel()].to_numpy().reshape(-1, 3)
            if not np.isfinite(points).all() or not np.isfinite(heights).all() or (heights < 0).any():
                raise ValueError(f'{key}: invalid surface geometry')
            edge_first, edge_second = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
            areas = np.abs(edge_first[:, 0] * edge_second[:, 1] -
                           edge_first[:, 1] * edge_second[:, 0]) / 2.
            volumes = areas * heights.mean(axis=1)
            integrals = areas * (selected.sum(axis=1) * heights.sum(axis=1) +
                                (selected * heights).sum(axis=1)) / 12.
            for column, values in (('area_m2', areas), ('volume_m3', volumes),
                                   ('grade_volume_pct_m3', integrals),
                                   ('contained_metal_t', integrals * density_t_m3 / 100.)):
                if not np.allclose(values, faces[column], rtol=1e-10, atol=1e-8):
                    raise ValueError(f'{key}: triangle term mismatch: {column}')
            volume += float(volumes.sum())
            integral += float(integrals.sum())
        results.append({'orebody_key': key, 'area': area, 'volume_m3': volume,
                        'ore_tonnage_t': volume * density_t_m3,
                        'source_mean_grade_pct': integral / volume,
                        'source_contained_metal_t': integral * density_t_m3 / 100.})
    return pd.DataFrame(results)


def requested_status(rows, requests=None):
    results = []
    for area, requested in (REQUESTS if requests is None else requests).items():
        supported = rows[rows.area.eq(area) & rows.source_contained_metal_t.notna()]
        total = float(supported.source_contained_metal_t.sum()) if len(supported) else None
        matches = total is not None and round(total, requested['decimals']) == requested['value']
        results.append({'area': area, 'requested_value': requested['value'],
                        'requested_unit': requested['unit'],
                        'requested_decimals': requested['decimals'],
                        'status': 'verified' if matches else 'requested_version_not_found',
                        'verified_source_metal_t': total, 'supported_bodies': len(supported),
                        'reported_source_metal_t': (f'{total:.{requested["decimals"]}f}'
                                                    if total is not None else None),
                        'requested_value_used_in_calculation': False})
    return results


def snapshot_requests(manifest):
    if 'requested_targets' in manifest:
        return {int(area): requested for area, requested in manifest['requested_targets'].items()}
    return {int(item['area']): {
        'value': item['requested_value'], 'unit': item['requested_unit'],
        'decimals': item.get('requested_decimals', len(str(item['requested_value']).partition('.')[2])),
    } for item in manifest['selected_results']}


def verify_snapshot(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    for relative, expected in manifest['sha256'].items():
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file() or sha256(path) != expected:
            raise ValueError(f'file integrity check failed: {relative}')
    book = pd.read_excel(root / 'calculation_chain.xlsx', sheet_name=None)
    actual = recompute_tables(book['vertices'], book['triangles'],
                              book['source_intersections'], manifest['density_t_m3'])
    expected = book['per_body'][book['per_body'].source_contained_metal_t.notna()]
    compare_results(actual, expected)
    status = requested_status(actual, snapshot_requests(manifest))
    if status != manifest['selected_results']:
        for new, frozen in zip(status, manifest['selected_results']):
            if (new['status'] != frozen['status'] or not np.isclose(
                    new['verified_source_metal_t'], frozen['verified_source_metal_t'],
                    rtol=1e-10, atol=1e-8)):
                raise ValueError('selected result status changed')
    return {'file_hashes_verified': len(manifest['sha256']),
            'calculation_verified': True, 'selected_results': status,
            'all_requested_versions_located': all(item['status'] == 'verified' for item in status)}


def rebuild_snapshot(root):
    root = Path(root).resolve()
    verify_snapshot(root)
    sys.path.insert(0, str(root / 'code'))
    from ACAWLR.geo_modeling.sources_observed import load_drillhole_frames
    from ACAWLR.orebody_resources import calculate_surface_resources
    _, grade_data = load_drillhole_frames(root / 'inputs' / 'drillhole.xlsx')
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    rows, _ = calculate_surface_resources(grade_data, density_t_m3=manifest['density_t_m3'])
    expected = pd.read_excel(root / 'calculation_chain.xlsx', sheet_name='per_body')
    compare_results(rows, expected)
    return {'source_workbook_rebuilt': True,
            'selected_results': requested_status(rows, snapshot_requests(manifest))}


def create_snapshot(output, workbook, figure_root, density_t_m3=2.1):
    from .geo_modeling.sources_observed import load_drillhole_frames
    from .orebody_resources import calculate_surface_resources
    output, workbook, figure_root = Path(output).resolve(), Path(workbook).resolve(), Path(figure_root).resolve()
    if output.exists():
        raise FileExistsError(f'will not overwrite retained version: {output}')
    _, grade_data = load_drillhole_frames(workbook)
    rows, meshes = calculate_surface_resources(grade_data, density_t_m3=density_t_m3)
    original = pd.read_excel(figure_root / 'orebody_surface_resources.xlsx', sheet_name='per_body')
    compare_results(rows, original)
    vertices, triangles, boundaries = [], [], []
    for key, parts in meshes.items():
        for part_id, part in enumerate(parts):
            count = int(part['top_vertex_count'])
            points = np.asarray(part['vertices'])
            grades = np.asarray(part['source_grade_pct'])
            for index in range(count):
                vertices.append({'orebody_key': key, 'part': part_id, 'vertex': index,
                                 'x': points[index, 0], 'y': points[index, 1],
                                 'x_origin_m': points[0, 0], 'y_origin_m': points[0, 1],
                                 'x_offset_m': points[index, 0] - points[0, 0],
                                 'y_offset_m': points[index, 1] - points[0, 1],
                                 'top_z_m': points[index, 2], 'bottom_z_m': points[index + count, 2],
                                 'source_grade_pct': grades[index]})
            for index, point in enumerate(part['polygon_ring']):
                boundaries.append({'orebody_key': key, 'part': part_id, 'vertex': index,
                                   'x': point[0], 'y': point[1]})
            for index, face in enumerate(part['top_faces']):
                triangle = points[face, :2]
                edge_first, edge_second = triangle[1] - triangle[0], triangle[2] - triangle[0]
                area = abs(edge_first[0] * edge_second[1] - edge_first[1] * edge_second[0]) / 2.
                heights = points[face, 2] - points[face + count, 2]
                selected = grades[face]
                integral = area * (selected.sum() * heights.sum() + np.dot(selected, heights)) / 12.
                triangles.append({'orebody_key': key, 'part': part_id, 'triangle': index,
                                  'vertex0': int(face[0]), 'vertex1': int(face[1]), 'vertex2': int(face[2]),
                                  'area_m2': area, 'volume_m3': area * heights.mean(),
                                  'grade_volume_pct_m3': integral,
                                  'contained_metal_t': integral * density_t_m3 / 100.})
    output.mkdir(parents=True, exist_ok=False)
    (output / 'inputs').mkdir()
    shutil.copy2(workbook, output / 'inputs' / 'drillhole.xlsx')
    names = ('orebody_surface_resources.xlsx', 'orebody_surface_resources.csv',
             'orebody_surface_resources.png', 'orebody_surface_resource_manifest.json',
             'orebody_quantity_method_comparison.xlsx', 'orebody_quantity_method_comparison.png',
             'orebody_resource_summary.xlsx', 'orebody_resource_summary.csv', 'orebody_resource_summary.png')
    for name in names:
        source = figure_root / name
        if source.is_file():
            shutil.copy2(source, output / 'inputs' / name)
    package = Path(__file__).resolve().parent
    for source in package.rglob('*.py'):
        relative = source.relative_to(package)
        if {'tests', '__pycache__', 'figure', 'docs', 'results', 'checkpoints', '.venv'}.intersection(relative.parts):
            continue
        destination = output / 'code' / 'ACAWLR' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    shutil.copy2(__file__, output / 'recompute.py')
    with pd.ExcelWriter(output / 'calculation_chain.xlsx') as writer:
        tables = {'selected_results': pd.DataFrame(requested_status(rows)), 'per_body': rows,
                  'vertices': pd.DataFrame(vertices), 'triangles': pd.DataFrame(triangles),
                  'boundary_rings': pd.DataFrame(boundaries),
                  'source_intersections': grade_data['intersections'],
                  'source_boundary_qc': grade_data.get('polygon_qc', pd.DataFrame())}
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=package.parent,
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    versions = {}
    for name in ('numpy', 'pandas', 'scipy', 'openpyxl', 'matplotlib', 'torch'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    manifest = {'created_local': datetime.now().astimezone().isoformat(),
                'requested_targets': REQUESTS,
                'selected_results': requested_status(rows), 'density_t_m3': density_t_m3,
                'source_workbook_original_path': str(workbook), 'git_head': commit,
                'code_basis': 'frozen_working_tree_not_git_HEAD',
                'python_version': platform.python_version(), 'packages': versions,
                'quantity': 'source_grade_contained_metal_t_not_ore_tonnage_or_economic_reserves',
                'grade_unit': 'percent_as_reported_no_U_U3O8_conversion',
                'probability_threshold_used': False, 'voxel_volume_used': False,
                'unsupported_bodies': 'excluded_and_reported_as_unavailable_not_zero',
                'excel_precision': 'triangle XY uses local offsets to preserve large-coordinate precision',
                'chain': ['Sheet1 collars + Sheet2/3 own boundaries + Sheet10/11 own intervals/grade',
                          'source QC and own-body supported top/bottom surface mesh',
                          'own-body hole grade: XY inverse-distance-squared interpolation at vertices',
                          'triangle V=A*(h0+h1+h2)/3',
                          'triangle grade integral=A*((g0+g1+g2)*(h0+h1+h2)+sum(gi*hi))/12',
                          'body contained metal=sum(triangle grade integral)*2.1/100',
                          'area=sum(supported own-body contained metal)'],
                'sha256': {str(path.relative_to(output)).replace('\\', '/'): sha256(path)
                           for path in sorted(output.rglob('*')) if path.is_file()}}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    report = verify_snapshot(output)
    (output / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('create', 'verify', 'rebuild'))
    parser.add_argument('--snapshot', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--workbook', type=Path)
    parser.add_argument('--figure-root', type=Path)
    args = parser.parse_args()
    if args.command == 'create':
        if args.workbook is None or args.figure_root is None:
            parser.error('create requires --workbook and --figure-root')
        result = create_snapshot(args.snapshot, args.workbook, args.figure_root)
    elif args.command == 'rebuild':
        result = rebuild_snapshot(args.snapshot)
    else:
        result = verify_snapshot(args.snapshot)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
