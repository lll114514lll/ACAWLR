"""Read-only archive reconciliation and Area1 O4 domain/coordinate diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from ACAWLR.grade_data import load_grade_data
from ACAWLR.orebody_grade import _interpolate_surface
from ACAWLR.supplemental_resource_scenarios import corrected_boundary, body_controls
from ACAWLR.voxel_output_contract import interpretation_domains
from ACAWLR.geo_modeling.display_support import expand_source_display_support, export_source_display_support


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(archive, workbook, output):
    archive, workbook, output = map(Path, (archive, workbook, output))
    output.mkdir(parents=True, exist_ok=True)
    collars = pd.read_excel(workbook, sheet_name=0)
    data = load_grade_data(workbook, collars)
    vertices = data['vertices'].query('area_id == 1 and orebody_id == 4').copy()
    intervals = data['intersections'].query('area_id == 1 and orebody_id == 4').copy()
    reports = {}
    hashes = {str(workbook.resolve()): digest(workbook)}
    for area in (1, 2):
        directory = archive / 'voxel' / f'area{area}'
        raw_path = directory / 'asppn_probability_inference_raw.npz'
        mask_path = directory / 'gempy_stratiform_geo_mask.npz'
        hashes.update({str(p.resolve()): digest(p) for p in (raw_path, mask_path)})
        with np.load(raw_path, allow_pickle=False) as raw, np.load(mask_path, allow_pickle=False) as mask:
            p = raw['probability_raw']
            spacing = raw['spacing']
            coordinates = [raw[f'{a}_coords'] for a in 'xyz']
            for a, c in zip('xyz', coordinates):
                np.testing.assert_array_equal(c, mask[f'{a}_coords'])
            meta = {f'{a}_coords': c for a, c in zip('xyz', coordinates)}
            meta.update(spacing=spacing, valid_mask=raw['valid_mask'],
                        inference_domain_mask=raw['inference_domain_mask'])
            geo = mask['geo_mask']
            holes = collars[collars.mining_area.eq(area)].drop_duplicates('hole_id')
            controls = np.zeros(p.shape[1:], bool)
            for row in holes.itertuples():
                ix, iy = (int(np.abs(c-value).argmin()) for c, value in zip(coordinates, (row.x, row.y)))
                if abs(coordinates[0][ix]-row.x) <= spacing[0]/2 and abs(coordinates[1][iy]-row.y) <= spacing[1]/2:
                    controls[iy, ix] = True
            audit = json.loads((directory / 'geology_product_audit.json').read_text(encoding='utf-8'))
            domains = interpretation_domains(p, meta, geo, audit['boundary_band_m'], controls)
            bounds = {}
            counts = {}
            for name in ('prediction', 'support', 'geology_before_boundary', 'geology', 'support_geology'):
                indices = np.where(domains[name])
                bounds[name] = [[float(c[indices[2-i]].min()-spacing[i]/2),
                                 float(c[indices[2-i]].max()+spacing[i]/2)] for i, c in enumerate(coordinates)]
                counts[name] = {'voxels': int(domains[name].sum()),
                                'p60_voxels': int((domains[name] & (p >= .6)).sum())}
            reports[str(area)] = {'spacing_m': spacing.tolist(), 'bounds_xyz': bounds,
                                  'counts': counts, 'mask_axes_match': True,
                                  'boundary_band_m': audit['boundary_band_m']}
            if area != 1:
                continue
            for a, (low, high) in zip('xy', bounds['prediction']):
                vertices[f'{a}_inside_grid'] = vertices[f'{a}_raw'].between(low, high)
            vertices['inside_prediction_xy'] = vertices.x_inside_grid & vertices.y_inside_grid
            checks = []
            for row in intervals.itertuples():
                ix, iy = (int(np.abs(c-value).argmin()) for c, value in zip(coordinates, (row.x, row.y)))
                z = coordinates[2]
                iz = np.flatnonzero((z+spacing[2]/2 > row.bottom_z_m) & (z-spacing[2]/2 < row.top_z_m))
                item = dict(hole_id=row.hole_id, x=row.x, y=row.y, top_z_m=row.top_z_m,
                            bottom_z_m=row.bottom_z_m, intersecting_z_cells=len(iz))
                for name in ('prediction', 'support', 'geology_before_boundary', 'geology'):
                    item[name+'_cells'] = int(domains[name][iz, iy, ix].sum())
                item['probability_min'] = float(p[iz, iy, ix].min())
                item['probability_max'] = float(p[iz, iy, ix].max())
                checks.append(item)
            checks = pd.DataFrame(checks)
            expanded, expansion_audit = expand_source_display_support(
                domains['support'], meta, data, area=1, orebody=4)
            reports['1']['display_support_expansion'] = expansion_audit
            export_source_display_support(p, meta, data, output/'voxel'/'area1')
            np.savez_compressed(output/'area1_display_support_expanded.npz',
                display_valid_mask=expanded, original_support_mask=domains['support'],
                added_display_mask=expanded & ~domains['support'],
                inference_domain_mask=domains['prediction'],
                x_coords=coordinates[0], y_coords=coordinates[1], z_coords=coordinates[2],
                spacing=spacing, metadata_json=json.dumps(expansion_audit))
            domains['expanded_display_support'] = expanded
            # Previously documented coordinate hypotheses, drawn only as a diagnostic.
            scenario, repair_rows = corrected_boundary(workbook, 1)
            xmin, ymin, xmax, ymax = scenario.bounds
            reports['1']['O4_hypothetical_repaired_xy_bounds'] = [xmin, xmax, ymin, ymax]
            reports['1']['O4_repaired_boundary_inside_prediction_bbox'] = bool(
                xmin >= bounds['prediction'][0][0] and xmax <= bounds['prediction'][0][1]
                and ymin >= bounds['prediction'][1][0] and ymax <= bounds['prediction'][1][1])
            reports['1']['coordinate_repairs_confirmed'] = False
            reports['1']['grid_expansion_required_for_existing_O4_controls'] = False
            xy = np.column_stack([a.ravel() for a in np.meshgrid(*coordinates[:2])])
            control = body_controls(data['intersections'], 1, 4)
            top, _ = _interpolate_surface(control[['x', 'y']].to_numpy(), control.top_z_m.to_numpy(), xy)
            bottom, _ = _interpolate_surface(control[['x', 'y']].to_numpy(), control.bottom_z_m.to_numpy(), xy)
            layer = ((coordinates[2][:, None, None]+spacing[2]/2 > bottom.reshape(p.shape[1:])) &
                     (coordinates[2][:, None, None]-spacing[2]/2 < top.reshape(p.shape[1:])))
            fig, axes = plt.subplots(1, 4, figsize=(22, 6), layout='constrained')
            extent = (*bounds['prediction'][0], *bounds['prediction'][1])
            # Full raster extent includes padding; match the actual pixel coordinates.
            extent = (coordinates[0][0]-spacing[0]/2, coordinates[0][-1]+spacing[0]/2,
                      coordinates[1][0]-spacing[1]/2, coordinates[1][-1]+spacing[1]/2)
            for ax, name in zip(axes, ('prediction', 'support', 'geology', 'expanded_display_support')):
                field = np.where((domains[name] & layer).any(0), 1., np.nan)
                ax.imshow(field, extent=extent, origin='lower', cmap='Blues', vmin=0, vmax=1, alpha=.4)
                for ring in getattr(scenario, 'geoms', [scenario]):
                    x, y = ring.exterior.xy
                    ax.plot(x, y, '--', color='#bb3333', lw=2)
                ax.scatter(intervals.x, intervals.y, c='black', s=28, zorder=4)
                for row in intervals.itertuples():
                    ax.annotate(row.hole_id, (row.x, row.y), xytext=(5, 5), textcoords='offset points', fontsize=8)
                valid = vertices.qc_status.eq('valid')
                ax.scatter(vertices.loc[valid, 'x_raw'], vertices.loc[valid, 'y_raw'], s=15, c='#bb3333')
                ax.set(xlim=(xmin-150, xmax+150), ylim=(ymin-150, ymax+150),
                       title=f'O4 layer: {name}', xlabel='X (m)', ylabel='Y (m)')
                ax.set_aspect('equal')
                ax.ticklabel_format(style='plain', useOffset=False)
                ax.tick_params(labelsize=8)
            fig.suptitle('Area 1 / O4: grid coverage versus support and geological masks')
            fig.supxlabel('Red dashed boundary uses UNCONFIRMED historical coordinate repairs for diagnosis only.\n'
                          'Blue = cells intersecting the source-interpolated O4 vertical interval; no probability threshold.', fontsize=10)
            fig.savefig(output/'area1_orebody4_domain_comparison.png', dpi=170)
            plt.close(fig)
            with pd.ExcelWriter(output/'area1_orebody4_coordinates.xlsx') as writer:
                vertices.to_excel(writer, sheet_name='original_boundary_QC', index=False)
                checks.to_excel(writer, sheet_name='observed_interval_coverage', index=False)
                repair_rows.to_excel(writer, sheet_name='UNCONFIRMED_repairs', index=False)
            reports['1']['O4_control_coverage'] = checks.to_dict('records')
    full = pd.read_csv(archive/'voxel/orebody_resource_summary.csv')
    surface = pd.read_csv(archive/'voxel/orebody_surface_resources.csv')
    for area in (1, 2):
        old = full[full.area.eq(area)].iloc[0]
        source = surface[surface.area.eq(area)]
        reports[str(area)]['archived_resource'] = {
            'full_cell_body_voxels': int(old.body_voxels), 'full_cell_metal_t': float(old.contained_metal_t),
            'source_surface_metal_t': float(source.source_contained_metal_t.sum()),
            'density_t_m3': float(old.density_t_m3),
            'current_archive_geo_p60_minus_stored_cells': reports[str(area)]['counts']['geology']['p60_voxels']-int(old.body_voxels)}
    report = {'source_hashes': hashes, 'areas': reports,
              'density_basis': 'user_confirmed_official_2100_kg_m3_equals_2.1_t_m3',
              'source_files_modified': False}
    (output/'archive_geometry_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--workbook', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    print(json.dumps(run(a.archive, a.workbook, a.out), ensure_ascii=False, indent=2))
