"""Excel-only sensitivity scenarios; never overwrites accepted resources.

Requires Shapely >= 2.1. This standalone experiment is not a reserve estimator.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiPoint, Point, Polygon, box
from shapely.ops import unary_union

from .grade_data import load_grade_data
from .orebody_grade import _interpolate_surface
from .resource_version_snapshot import sha256, verify_snapshot
from .visual.style import CMAP_ORE_PROB, apply_acawlr_style


DENSITY_T_M3 = 2.1
AREA1_O4_CORRECTIONS = {46665792.15: 4665792.15, 466038.80: 4666038.80}


def polygon_parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry]
    if geometry.geom_type in ('MultiPolygon', 'GeometryCollection'):
        return [part for item in geometry.geoms for part in polygon_parts(item)]
    return []


def corrected_boundary(workbook, area):
    raw = pd.read_excel(workbook, sheet_name='Sheet2' if area == 1 else 'Sheet3')
    raw['source_row'] = np.arange(len(raw)) + 2
    raw = raw[raw['mine'].eq(4 if area == 1 else 1)].copy()
    raw['original_y'] = raw.position_y
    if area == 1:
        raw['position_y'] = raw.position_y.replace(AREA1_O4_CORRECTIONS)
    raw['scenario_repair'] = raw.position_y.ne(raw.original_y)
    polygons = []
    for _, group in raw.groupby(['block', 'grade'], sort=False):
        polygon = Polygon(group[['position_x', 'position_y']].to_numpy(float))
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError('invalid scenario ring; no automatic repair')
        polygons.append(polygon)
    geometry = unary_union(polygons)
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError('invalid scenario union')
    return geometry, raw


def body_controls(intersections, area, orebody):
    rows = intersections[intersections.area_id.eq(area) & intersections.orebody_id.eq(orebody)
                         & intersections.qc_status.eq('valid')].copy()
    columns = ['x', 'y', 'top_z_m', 'bottom_z_m', 'grade_pct', 'thickness_m']
    if rows.empty or not np.isfinite(rows[columns].to_numpy(float)).all():
        raise ValueError('finite own-body controls required')
    for _, group in rows.groupby('hole_id_norm'):
        if len(group[columns].drop_duplicates()) != 1:
            raise ValueError('ambiguous repeated hole controls')
    return rows.drop_duplicates('hole_id_norm').reset_index(drop=True)


def make_field(controls, reference=None):
    xy = controls[['x', 'y']].to_numpy(float)
    values = controls[['top_z_m', 'bottom_z_m', 'grade_pct']].to_numpy(float)
    if reference is None:
        def evaluate(points):
            return np.column_stack([_interpolate_surface(xy, values[:, column], points)[0]
                                    for column in range(3)])
        return evaluate, {'method': 'own_body_XY_IDW_power_2', 'n_holes': len(controls)}
    origin = reference[['x', 'y']].mean().to_numpy(float)
    design = np.column_stack([np.ones(len(reference)), reference[['x', 'y']].to_numpy() - origin])
    if np.linalg.matrix_rank(design) != 3:
        raise ValueError('insufficient neighbor XY rank')
    coefficients = np.linalg.lstsq(design, reference.top_z_m, rcond=None)[0]
    anchor, anchor_z = xy.mean(axis=0), float(controls.top_z_m.mean())
    residual = values[:, 0] - (anchor_z + (xy - anchor) @ coefficients[1:])
    thickness = float(controls.thickness_m.mean())

    def evaluate(points):
        points = np.asarray(points, dtype=float)
        top = anchor_z + (points - anchor) @ coefficients[1:]
        top += _interpolate_surface(xy, residual, points)[0]
        grades = _interpolate_surface(xy, values[:, 2], points)[0]
        return np.column_stack([top, top - thickness, grades])

    return evaluate, dict(method='neighbor_O2_slope_plus_O1_top_residual_IDW',
        reference_holes=len(reference), reference_origin_m=origin.tolist(),
        reference_coefficients=coefficients.tolist(), anchor_xy_m=anchor.tolist(),
        anchor_z_m=anchor_z, residuals_m=residual.tolist(), constant_thickness_m=thickness,
        reference_rmse_m=float(np.sqrt(np.mean((design @ coefficients - reference.top_z_m) ** 2))))


def load_layer_predictions(path, field, margin_m=5.):
    frame = pd.read_excel(path, usecols=['x', 'y', 'z', 'probability_raw',
                                       'inference_domain_mask', 'padding_mask'])
    if frame.duplicated(['x', 'y', 'z']).any():
        raise ValueError('duplicate prediction coordinates')
    if not np.isfinite(frame[['x', 'y', 'z', 'probability_raw']]).all().all():
        raise ValueError('nonfinite predictions')
    if not frame.probability_raw.between(0, 1).all():
        raise ValueError('probability outside [0,1]')
    spacing = {}
    for axis in 'xyz':
        differences = np.diff(np.sort(frame[axis].unique()))
        if not len(differences) or not np.allclose(differences, np.median(differences), atol=1e-7):
            raise ValueError('nonregular prediction grid')
        spacing[axis] = float(np.median(differences))
    frame = frame[frame.inference_domain_mask.astype(bool) & ~frame.padding_mask.astype(bool)].copy()
    xy, inverse = np.unique(frame[['x', 'y']].to_numpy(float), axis=0, return_inverse=True)
    surfaces = field(xy)[inverse]
    frame = frame[(frame.z + spacing['z'] / 2 >= surfaces[:, 1] - margin_m) &
                  (frame.z - spacing['z'] / 2 <= surfaces[:, 0] + margin_m)]
    result = frame.groupby(['x', 'y'], as_index=False).probability_raw.max()
    return result.rename(columns={'probability_raw': 'layer_probability'}), spacing


def extend_boundary(seed, samples, spacing, extension_m, threshold=.5):
    if extension_m < 0:
        raise ValueError('negative lateral extension')
    if extension_m == 0:
        return seed
    cap = seed.buffer(extension_m)
    patches = []
    for row in samples[samples.layer_probability.ge(threshold)].itertuples():
        cell = box(row.x - spacing['x'] / 2, row.y - spacing['y'] / 2,
                   row.x + spacing['x'] / 2, row.y + spacing['y'] / 2)
        if cell.intersects(cap):
            patches.append(cell.intersection(cap))
    expanded = unary_union([seed, *patches])
    retained = [part for part in polygon_parts(expanded) if part.intersection(seed).area > 1e-8]
    result = unary_union(retained)
    if result.is_empty or not result.is_valid or result.difference(cap).area > 1e-6:
        raise ValueError('invalid lateral interpretation')
    return result


def prediction_upper_bound(samples, spacing, threshold=.5):
    if not 0 <= threshold <= 1:
        raise ValueError('prediction threshold must be within [0, 1]')
    patches = []
    for row in samples[samples.layer_probability.ge(threshold)].itertuples():
        patches.append(box(row.x - spacing['x'] / 2, row.y - spacing['y'] / 2,
                           row.x + spacing['x'] / 2, row.y + spacing['y'] / 2))
    if not patches:
        raise ValueError('prediction upper-bound geometry is empty')
    result = unary_union(patches)
    if result.is_empty or not result.is_valid:
        raise ValueError('invalid prediction upper-bound geometry')
    return result


def run(workbook, prediction_dir, output, baseline_snapshot):
    workbook, prediction_dir = Path(workbook).resolve(), Path(prediction_dir).resolve()
    output, baseline_snapshot = Path(output).resolve(), Path(baseline_snapshot).resolve()
    if output.exists():
        raise FileExistsError('will not overwrite existing scenario bundle')
    verified = verify_snapshot(baseline_snapshot)
    if not verified['all_requested_versions_located']:
        raise ValueError('unverified accepted baseline')
    inputs = [workbook, baseline_snapshot / 'calculation_chain.xlsx',
              prediction_dir / 'area1_voxel_predictions.xlsx', prediction_dir / 'area2_voxel_predictions.xlsx']
    hashes = {str(path): sha256(path) for path in inputs}
    output.mkdir(parents=True)
    (output / 'inputs').mkdir()
    for path in inputs:
        target = 'accepted_calculation_chain.xlsx' if path.name == 'calculation_chain.xlsx' else path.name
        shutil.copy2(path, output / 'inputs' / target)
    raw = pd.read_excel(workbook, sheet_name='Sheet1')
    intersections = load_grade_data(workbook, raw)['intersections']
    baseline = pd.read_excel(baseline_snapshot / 'calculation_chain.xlsx', sheet_name='per_body')
    rows, all_vertices, all_triangles, boundaries, convergence = [], [], [], [], []
    geometries, bases, controls, fields, samples, parameters = {}, {}, {}, {}, {}, {}
    corrections, source_controls = [], []
    for area, orebody in ((1, 4), (2, 1)):
        controls[area] = body_controls(intersections, area, orebody)
        reference = body_controls(intersections, 2, 2) if area == 2 else None
        fields[area], parameters[area] = make_field(controls[area], reference)
        bases[area], source_boundary = corrected_boundary(workbook, area)
        corrections.append(source_boundary.assign(area=area))
        source_controls.append(controls[area].assign(role='own_body'))
        if reference is not None:
            source_controls.append(reference.assign(role='neighbor_trend_only'))
        source_xy = controls[area][['x', 'y']].to_numpy(float)
        seed = bases[area] if area == 1 else unary_union([bases[area], MultiPoint(source_xy)]).convex_hull
        samples[area], spacing = load_layer_predictions(
            prediction_dir / f'area{area}_voxel_predictions.xlsx', fields[area])
        parameters[area].update(spacing_m=spacing, seed_area_m2=seed.area,
            source_boundary_area_m2=bases[area].area,
            holes_outside_source_boundary=[row.hole_id_norm for row in controls[area].itertuples()
                                          if not bases[area].covers(Point(row.x, row.y))])
        cases = [('source_boundary_only', bases[area], np.nan, 'source_boundary')] if area == 2 else []
        for extension in (0., 50., 100., 150.):
            cases.append((f'extension_{int(extension)}m',
                          extend_boundary(seed, samples[area], spacing, extension), extension,
                          'lateral_extension'))
        if area == 1:
            cases.append(('full_prediction_upper_bound_p50',
                          prediction_upper_bound(samples[area], spacing, threshold=.5), np.nan,
                          'prediction_upper_bound'))
        hull = MultiPoint(source_xy).convex_hull
        for suffix, geometry, extension, scenario_kind in cases:
            name = f'A{area}_O{orebody}_{suffix}'
            result, vertices, triangles = integrate_geometry(geometry, fields[area], 25.)
            result.update(scenario=name, area=area, orebody=orebody, extension_m=extension,
                scenario_kind=scenario_kind,
                source_boundary_area_m2=bases[area].area,
                added_area_fraction=max(0., 1 - bases[area].area / geometry.area),
                outside_control_hull_fraction=geometry.difference(hull).area / geometry.area,
                own_control_holes=len(controls[area]),
                all_own_holes_covered=all(geometry.covers(Point(point)) for point in source_xy),
                quantity_role='interpretive_scenario_not_economic_reserves')
            rows.append(result)
            all_vertices.append(vertices.assign(scenario=name))
            all_triangles.append(triangles.assign(scenario=name))
            geometries[name] = geometry
            boundaries.extend(boundary_rows(geometry, name))
            if extension == 100:
                fine, _, _ = integrate_geometry(geometry, fields[area], 12.5)
                convergence.append(dict(scenario=name, coarse_edge_m=25., fine_edge_m=12.5,
                    coarse_metal_t=result['contained_metal_t'], fine_metal_t=fine['contained_metal_t'],
                    relative_change=abs(fine['contained_metal_t'] / result['contained_metal_t'] - 1)))
    rows = pd.DataFrame(rows)
    totals = []
    for area in (1, 2):
        supported = baseline[baseline.area.eq(area) & baseline.source_contained_metal_t.notna()]
        own = rows[rows.area.eq(area) & rows.extension_m.eq(100)].iloc[0]
        upper = rows[(rows.area.eq(area)) & rows.scenario_kind.eq('prediction_upper_bound')]
        base_metal = float(supported.source_contained_metal_t.sum())
        totals.append(dict(area=area, baseline_metal_t=base_metal, supplemental_metal_t=own.contained_metal_t,
            combined_scenario_metal_t=base_metal + own.contained_metal_t,
            baseline_volume_m3=float(supported.volume_m3.sum()), supplemental_volume_m3=own.volume_m3,
            prediction_upper_bound_metal_t=float(upper.contained_metal_t.sum()) if not upper.empty else np.nan,
            prediction_upper_bound_volume_m3=float(upper.volume_m3.sum()) if not upper.empty else np.nan))
    totals = pd.DataFrame(totals)
    tables = dict(scenarios=rows, area_totals=totals, vertices=pd.concat(all_vertices, ignore_index=True),
        triangles=pd.concat(all_triangles, ignore_index=True), boundaries=pd.DataFrame(boundaries),
        source_controls=pd.concat(source_controls, ignore_index=True),
        source_boundary_qc=pd.concat(corrections, ignore_index=True), convergence=pd.DataFrame(convergence),
        layer_predictions=pd.concat([table.assign(area=area) for area, table in samples.items()], ignore_index=True))
    with pd.ExcelWriter(output / 'calculation_chain.xlsx') as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
    rows.to_csv(output / 'supplemental_resource_scenarios.csv', index=False, encoding='utf-8-sig')
    verification = verify_calculation(output / 'calculation_chain.xlsx')
    from .supplemental_resource_report import plot_outputs, write_word
    plot_outputs(output, rows, geometries, bases, controls, fields, samples)
    write_word(output, rows, totals)
    shutil.copy2(__file__, output / 'scenario_estimator.py')
    shutil.copy2(Path(__file__).with_name('supplemental_resource_report.py'), output / 'scenario_report.py')
    shutil.copy2(Path(__file__).with_name('supplemental_resource_recompute.py'), output / 'recompute.py')
    if any(sha256(path) != hashes[str(path)] for path in inputs):
        raise ValueError('original input changed')
    verification.update(original_inputs_unchanged=True,
        max_quadrature_relative_change=max(item['relative_change'] for item in convergence))
    (output / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    assumptions = dict(created_local=datetime.now().astimezone().isoformat(),
        quantity_role='interpretive_scenario_not_reserves', density_t_m3=DENSITY_T_M3,
        grade_unit='source_percent_no_U_U3O8_conversion', prediction_source='Excel_only',
        production_threshold_unchanged=.6, scenario_lateral_threshold=.5, vertical_margin_m=5.,
        lateral_sensitivity_m=[0, 50, 100, 150], display_extension_m=100,
        extension_policy='exact clipped cells; own layer; component overlaps seed; no closing',
        scenario_repairs={str(key): value for key, value in AREA1_O4_CORRECTIONS.items()},
        repairs_status='unconfirmed_hypotheses_source_unchanged', area_parameters=parameters,
        baseline_verification=verified, input_sha256=hashes,
        full_rebuild='python -m ACAWLR.supplemental_resource_scenarios --workbook inputs/drillhole.xlsx '
        '--prediction-dir inputs --baseline-snapshot <accepted snapshot> --output <new directory>',
        shapely_version=shapely.__version__,
        dependency_note='standalone experiment requires shapely>=2.1 and python-docx; not imported in production training',
        support_hull_note='two-hole convex hull has zero area; outside fraction 1 is geometric, not confidence',
        extension_selection='100m is an illustrative unvalidated assumption; 50/150m are sensitivity, not confidence intervals',
        prediction_upper_bound=dict(area=1, threshold=.5, scenario='A1_O4_full_prediction_upper_bound_p50',
            geometry_policy='all own-layer prediction cells at or above threshold; disconnected components retained',
            combines_with_baseline=False),
        grade_policy='own-body XY inverse-distance-squared percent; no neighbor grades or probability multiplication')
    assumptions['sha256'] = {str(path.relative_to(output)).replace('\\', '/'): sha256(path)
                             for path in sorted(output.rglob('*')) if path.is_file()}
    (output / 'manifest.json').write_text(json.dumps(assumptions, ensure_ascii=False, indent=2), encoding='utf-8')
    return rows, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workbook', type=Path, required=True)
    parser.add_argument('--prediction-dir', type=Path, required=True)
    parser.add_argument('--baseline-snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows, totals = run(args.workbook, args.prediction_dir, args.output, args.baseline_snapshot)
    print(rows[['scenario', 'volume_m3', 'mean_grade_pct', 'contained_metal_t']].to_string(index=False))
    print(totals.to_string(index=False))


def surface_triangles(geometry, max_edge_m):
    if not np.isfinite(max_edge_m) or max_edge_m <= 0:
        raise ValueError('positive triangle edge limit required')
    triangles = []
    for polygon in polygon_parts(geometry):
        mesh = shapely.constrained_delaunay_triangles(polygon)
        triangles.extend(np.asarray(part.exterior.coords)[:3] for part in mesh.geoms)
    mesh = np.asarray(triangles, dtype=float)
    for _ in range(20):
        lengths = np.linalg.norm(np.roll(mesh, -1, axis=1) - mesh, axis=2)
        refine = lengths.max(axis=1) > max_edge_m
        if not refine.any():
            break
        coarse, selected = mesh[~refine], mesh[refine]
        first, second, third = selected[:, 0], selected[:, 1], selected[:, 2]
        mid_first, mid_second, mid_third = (first + second) / 2, (second + third) / 2, (third + first) / 2
        mesh = np.concatenate([coarse, np.stack([first, mid_first, mid_third], axis=1),
                               np.stack([mid_first, second, mid_second], axis=1),
                               np.stack([mid_third, mid_second, third], axis=1),
                               np.stack([mid_first, mid_second, mid_third], axis=1)])
    else:
        raise ValueError('surface refinement failed')
    local = mesh - mesh[:, :1]
    areas = np.abs(local[:, 1, 0] * local[:, 2, 1] - local[:, 1, 1] * local[:, 2, 0]) / 2
    if not np.isclose(areas.sum(), geometry.area, rtol=1e-9, atol=1e-6):
        raise ValueError('surface triangle area mismatch')
    return mesh, areas


def integrate_geometry(geometry, field, max_edge_m=25.):
    points, areas = surface_triangles(geometry, max_edge_m)
    values = field(points.reshape(-1, 2)).reshape(-1, 3, 3)
    thickness = values[:, :, 0] - values[:, :, 1]
    grades = values[:, :, 2]
    if not np.isfinite(values).all() or (thickness <= 0).any() or (grades < 0).any():
        raise ValueError('invalid own-body thickness or grade')
    volumes = areas * thickness.mean(axis=1)
    integral = areas * (grades.sum(axis=1) * thickness.sum(axis=1) +
                       (grades * thickness).sum(axis=1)) / 12
    volume = float(volumes.sum())
    summary = dict(footprint_area_m2=float(areas.sum()), volume_m3=volume,
                   mean_thickness_m=volume / float(areas.sum()), ore_tonnage_t=volume * DENSITY_T_M3,
                   mean_grade_pct=float(integral.sum()) / volume,
                   contained_metal_t=float(integral.sum()) * DENSITY_T_M3 / 100)
    for index, axis in enumerate('xy'):
        summary[f'{axis}_min_m'] = float(points[:, :, index].min())
        summary[f'{axis}_max_m'] = float(points[:, :, index].max())
    summary.update(z_min_m=float(values[:, :, 1].min()), z_max_m=float(values[:, :, 0].max()))
    for axis in 'xyz':
        summary[f'{axis}_span_m'] = summary[f'{axis}_max_m'] - summary[f'{axis}_min_m']
    unique, inverse = np.unique(points.reshape(-1, 2), axis=0, return_inverse=True)
    vertices = pd.DataFrame(unique, columns=['x', 'y'])
    vertices['x_origin_m'], vertices['y_origin_m'] = unique[0]
    vertices[['x_offset_m', 'y_offset_m']] = unique - unique[0]
    vertices[['top_z_m', 'bottom_z_m', 'grade_pct']] = field(unique)
    vertices['vertex'] = np.arange(len(vertices))
    triangles = pd.DataFrame(inverse.reshape(-1, 3), columns=['vertex0', 'vertex1', 'vertex2'])
    triangles['area_m2'], triangles['volume_m3'] = areas, volumes
    triangles['grade_volume_pct_m3'] = integral
    triangles['contained_metal_t'] = integral * DENSITY_T_M3 / 100
    triangles['triangle'] = np.arange(len(triangles))
    return summary, vertices, triangles


def boundary_rows(geometry, name):
    rows = []
    for part_index, polygon in enumerate(polygon_parts(geometry)):
        for ring_index, ring in enumerate([polygon.exterior, *polygon.interiors]):
            for vertex_index, (coord_x, coord_y) in enumerate(ring.coords):
                rows.append(dict(scenario=name, part=part_index, ring=ring_index,
                                  vertex=vertex_index, x=coord_x, y=coord_y))
    return rows


def verify_calculation(book):
    tables = pd.read_excel(book, sheet_name=None)
    for row in tables['scenarios'].itertuples():
        vertices = tables['vertices'][tables['vertices'].scenario.eq(row.scenario)].sort_values('vertex')
        triangles = tables['triangles'][tables['triangles'].scenario.eq(row.scenario)]
        indices = triangles[['vertex0', 'vertex1', 'vertex2']].to_numpy(int)
        xy = vertices[['x_offset_m', 'y_offset_m']].to_numpy(float)[indices]
        edge_first, edge_second = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
        areas = np.abs(edge_first[:, 0] * edge_second[:, 1] - edge_first[:, 1] * edge_second[:, 0]) / 2
        thickness = (vertices.top_z_m - vertices.bottom_z_m).to_numpy(float)[indices]
        grades = vertices.grade_pct.to_numpy(float)[indices]
        volumes = areas * thickness.mean(axis=1)
        metal = areas * (grades.sum(axis=1) * thickness.sum(axis=1) +
                         (grades * thickness).sum(axis=1)) / 12 * DENSITY_T_M3 / 100
        if not np.allclose([areas.sum(), volumes.sum(), metal.sum()],
                           [row.footprint_area_m2, row.volume_m3, row.contained_metal_t],
                           rtol=1e-9, atol=1e-6):
            raise ValueError(f'Excel recomputation mismatch: {row.scenario}')
    return dict(excel_surface_recomputed=True, scenarios=len(tables['scenarios']))


if __name__ == '__main__':
    main()
