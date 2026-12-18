"""Rebuild current observation masks on frozen prediction grids, without training."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ACAWLR.geo_modeling.current_geo_mask import ensure_current_geo_mask
from ACAWLR.geo_modeling.sources_observed import load_drillhole_frames
from ACAWLR.geo_modeling.sheet1_evidence import rasterize_sheet1_mineralization
from ACAWLR.geo_modeling.stratiform_mask import load_geo_mask_for
from ACAWLR.voxel_output_contract import output_domains


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_grid(path):
    with np.load(path, allow_pickle=False) as data:
        p = data['probability_raw'].copy()
        meta = {key: data[key].copy() for key in ('x_coords', 'y_coords', 'z_coords', 'origin', 'spacing', 'valid_mask', 'inference_domain_mask')}
    meta.update(shape=p.shape, padding_mask=~meta['inference_domain_mask'])
    return p, meta


def source_support(intervals, meta, area, xy_buffer=100., z_buffer=25.):
    """All-source buffered support, never a replacement for a historical train mask.

    Uses positive interval/cell overlap then the model's ceil(buffer/spacing)
    Cartesian cell dilation. All holes are explicitly included for postprocessing.
    """
    shape = tuple(len(meta[a + '_coords']) for a in 'zyx')
    mask = np.zeros(shape, bool)
    dx, dy, dz = np.asarray(meta['spacing'], float)
    x, y, z = [np.asarray(meta[a + '_coords']) for a in 'xyz']
    ox, oy = x[0] - dx / 2, y[0] - dy / 2
    bx, by, bz = [max(1, int(np.ceil(b / d))) for b, d in ((xy_buffer, dx), (xy_buffer, dy), (z_buffer, dz))]
    for row in intervals[intervals.mining_area.eq(area)].itertuples():
        ix, iy = int(np.floor((row.x - ox) / dx)), int(np.floor((row.y - oy) / dy))
        if not (0 <= ix < len(x) and 0 <= iy < len(y)):
            continue
        top, bottom = row.elevation - row.depth_from, row.elevation - row.depth_to
        selected = np.flatnonzero((np.minimum(z + dz/2, top) - np.maximum(z - dz/2, bottom)) > 1e-9)
        if not len(selected):
            continue
        mask[max(0, selected[0]-bz):min(len(z), selected[-1]+bz+1),
             max(0, iy-by):min(len(y), iy+by+1), max(0, ix-bx):min(len(x), ix+bx+1)] = True
    return mask & meta['inference_domain_mask'] & ~meta['padding_mask']


def delta(before, after):
    return dict(before=int(before.sum()), after=int(after.sum()),
                added=int((after & ~before).sum()), removed=int((before & ~after).sum()))


def freeze_inputs(archive, source, prior_source, output):
    inputs = output / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    manifest = inputs / 'input_manifest.json'
    if manifest.exists():
        record = json.loads(manifest.read_text(encoding='utf-8'))
        for path, value in record['frozen_hashes'].items():
            assert digest(path) == value, f'Frozen input changed: {path}'
        assert digest(source) == record['source_sha256'], 'Source changed; use a new output directory'
        return record
    shutil.copy2(source, inputs / 'drillhole.xlsx')
    shutil.copy2(prior_source, inputs / 'prior_geometry_source.xlsx')
    original_hashes = {str(source): digest(source)}
    for area in (1, 2):
        dest = inputs / f'area{area}'
        dest.mkdir(exist_ok=True)
        for name in ('asppn_probability_inference_raw.npz', 'gempy_stratiform_geo_mask.npz',
                     'geo_mask_build_audit.json', 'predicted_grade.xlsx'):
            path = archive / 'voxel' / f'area{area}' / name
            original_hashes[str(path)] = digest(path)
            shutil.copy2(path, dest / name)
    record = dict(source=str(source), source_sha256=digest(source), prior_source_sha256=digest(prior_source),
                  original_hashes=original_hashes,
                  frozen_hashes={str(p): digest(p) for p in inputs.rglob('*') if p.is_file()},
                  no_training=True, saved_z_semantics='Sheet10/11_z_is_top_elevation',
                  ignored_audit_sheets=['Sheet5', 'Sheet8'], deprecated_sheets=['Sheet12'])
    manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    return record


def coverage(grade_data, meta, mask, area):
    rows = []
    z, y, x = [np.asarray(meta[a + '_coords']) for a in 'zyx']
    dx, dy, dz = meta['spacing']
    for r in grade_data['intersections'].query('area_id == @area and qc_status == "valid"').itertuples():
        ix, iy = np.abs(x-r.x).argmin(), np.abs(y-r.y).argmin()
        inside = abs(x[ix]-r.x) <= dx/2+1e-6 and abs(y[iy]-r.y) <= dy/2+1e-6
        sel = (np.minimum(z+dz/2, r.top_z_m)-np.maximum(z-dz/2, r.bottom_z_m)) > 1e-9
        rows.append(dict(area=area, orebody=r.orebody_id, hole=r.hole_id_norm,
                         sheet=r.source_sheet, source_row=r.source_row, x=r.x, y=r.y,
                         top_z=r.top_z_m, bottom_z=r.bottom_z_m, inside_xy=bool(inside),
                         interval_cells=int(sel.sum()), covered_cells=int(mask[sel, iy, ix].sum()) if inside else 0))
    return pd.DataFrame(rows)


def compare_figure(area, meta, old, new, controls, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from ACAWLR.visual.style import apply_acawlr_style
    apply_acawlr_style()
    dx, dy, dz = meta['spacing']
    x, y = meta['x_coords'], meta['y_coords']
    extent = (x[0]-dx/2, x[-1]+dx/2, y[0]-dy/2, y[-1]+dy/2)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout='constrained')
    vmax = max(old.sum(axis=0).max(), new.sum(axis=0).max()) * dz
    for ax, field, label in zip(axes[:2], (old, new), ('重建前', '当前源数据重建')):
        im = ax.imshow(np.where(field.any(axis=0), field.sum(axis=0)*dz, np.nan), origin='lower', extent=extent,
                       cmap='Blues', vmin=0, vmax=vmax)
        ax.set_title(f'{label}：{field.sum():,}格')
    fig.colorbar(im, ax=axes[:2], shrink=.7, label='掩膜内垂向累计厚度（m）')
    added, removed = (new & ~old).any(axis=0), (old & ~new).any(axis=0)
    code = added.astype(int)+removed.astype(int)*2
    cmap = ListedColormap(['#ffffff', '#16a34a', '#dc2626', '#9333ea'])
    axes[2].imshow(code, origin='lower', extent=extent, cmap=cmap, norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5], 4))
    axes[2].set_title('变化：绿=新增，红=移除，紫=同列增减')
    for ax in axes:
        ax.scatter(controls.x, controls.y, marker='^', c='#111827', s=14)
        ax.ticklabel_format(style='plain', useOffset=False)
        ax.set(xlabel='X (m)', ylabel='Y (m)')
    fig.suptitle(f'研究区{area}地质掩膜更新（采用当前观测；旧模型概率未重训）')
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(archive, source, prior_source, output, masks_only=False):
    archive, source, prior_source, output = [Path(p).resolve() for p in (archive, source, prior_source, output)]
    provenance = freeze_inputs(archive, source, prior_source, output)
    workbook = output / 'inputs/drillhole.xlsx'
    intervals, gd = load_drillhole_frames(workbook)
    old_intervals, _ = load_drillhole_frames(output / 'inputs/prior_geometry_source.xlsx')
    summaries, resources = [], []
    for area in (1, 2):
        directory = output / 'voxel' / f'area{area}'
        directory.mkdir(parents=True, exist_ok=True)
        inputs = output / 'inputs' / f'area{area}'
        probability, meta = load_grid(inputs / 'asppn_probability_inference_raw.npz')
        old, old_details = load_geo_mask_for(inputs / 'gempy_stratiform_geo_mask.npz', probability.shape,
                                            meta['x_coords'], meta['y_coords'], meta['z_coords'])
        assert old is not None
        mask, details = ensure_current_geo_mask(area, meta, directory, workbook)
        if mask is None or not isinstance(details, dict) or details.get('gempy_failure'):
            raise RuntimeError(f'Incomplete source geometry: {details}')
        # Raw geometric support historically includes extrapolation into padded
        # cells. The shared output contract excludes these from all products.
        effective = output_domains(probability, meta, mask)['geology']
        old_effective = output_domains(probability, meta, old)['geology']
        assert not (effective & ~meta['inference_domain_mask']).any()
        before_support = source_support(old_intervals, meta, area)
        current_support = source_support(intervals, meta, area)
        support_info = dict(role='all_source_postprocessing_support_not_historical_training_mask',
                            xy_buffer_m=100., z_buffer_m=25., source_sha256=provenance['source_sha256'],
                            old_all_source_comparison=delta(before_support, current_support),
                            archived_training_support_cells=int(meta['valid_mask'].sum()),
                            historical_model_arrays_unchanged=True)
        np.savez_compressed(directory / 'current_source_valid_mask.npz', valid_mask=current_support,
                            old_source_valid_mask=before_support, archived_training_valid_mask=meta['valid_mask'],
                            added_mask=current_support & ~before_support, removed_mask=before_support & ~current_support,
                            **{k: meta[k] for k in ('x_coords', 'y_coords', 'z_coords', 'origin', 'spacing', 'inference_domain_mask')},
                            metadata_json=json.dumps(support_info))
        observed = rasterize_sheet1_mineralization(intervals, meta, area)
        missing_observed = int((observed['mask'] & meta['inference_domain_mask'] & ~mask).sum())
        assert missing_observed == 0, 'Current positive Sheet1 observations lost'
        control_coverage = coverage(gd, meta, effective, area)
        control_coverage.to_excel(directory / 'current_interval_mask_coverage.xlsx', index=False)
        np.savez_compressed(directory / 'geo_mask_change.npz', old_geo_mask=old, geo_mask=mask,
                            effective_geo_mask=effective, old_effective_geo_mask=old_effective,
                            added_mask=mask & ~old, removed_mask=old & ~mask,
                            current_sheet1_positive_mask=observed['mask'],
                            **{k: meta[k] for k in ('x_coords', 'y_coords', 'z_coords', 'spacing')})
        controls = intervals[intervals.mining_area.eq(area)][['hole_id', 'x', 'y']].drop_duplicates()
        compare_figure(area, meta, old, mask, controls, directory / 'geo_mask_before_after.png')
        summary = dict(area=area, geo_mask=delta(old, mask), source_support=delta(before_support, current_support),
                       effective_geo_mask_before_boundary=delta(old_effective, effective),
                       raw_cells_outside_prediction_domain=int((mask & ~effective).sum()),
                       old_raw_cells_outside_prediction_domain=int((old & ~old_effective).sum()),
                       positive_sheet1_cells=int(observed['mask'].sum()), positive_sheet1_cells_missing=missing_observed,
                       grade_interval_cells=int(control_coverage.interval_cells.sum()),
                       grade_interval_cells_covered=int(control_coverage.covered_cells.sum()),
                       gempy_outcomes=details['gempy_outcomes'], source_sha256=provenance['source_sha256'],
                       old_mask_policy=old_details.get('mask_policy'), current_mask_policy=details.get('mask_policy'))
        summaries.append(summary)
        (output / 'mask_rebuild_summary.json').write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding='utf-8')
        print('MASK_RESULT', json.dumps(summary, ensure_ascii=True), flush=True)
        if masks_only:
            continue
        from ACAWLR.geo_modeling.geology_products import write_geology_products
        from ACAWLR.geo_modeling.display_support import export_source_display_support
        from ACAWLR.hole_classification import load_sheet9_hole_classification, attach_hole_classes
        from ACAWLR.standalone.rebuild_geomask_resources import align_grade_table, flat_row
        from ACAWLR.visual.resource_summary import calculate_resource_summary, plot_resource_summary
        from ACAWLR.geo_modeling.projection_source import load_geology_projection
        from ACAWLR.sheet7_reference import load_sheet7_reference
        from ACAWLR.visual.uranium_viz import write_uranium_comparison
        import matplotlib.pyplot as plt
        from ACAWLR.visual.grade_viz import plot_orebody_grade_3d
        # Support shown in current products is all current observations. The old
        # NPZ train support stays frozen with its original probability provenance.
        current_meta = dict(meta, support_mask=current_support, valid_mask=current_support)
        classes = load_sheet9_hole_classification(workbook, area_ids=(area,))
        controls = attach_hole_classes(controls, classes, area=area)
        products = write_geology_products(area, probability, current_meta, mask, directory,
            inputs / 'asppn_probability_inference_raw.npz', 'probability_raw', borehole_points=controls,
            geometry_evidence=dict(details, probability_model_source_stale=True,
                                   current_support_role=support_info['role']))
        if area == 1:
            export_source_display_support(probability, current_meta, gd, directory, area=area)
        old_summary = pd.read_excel(archive / 'voxel/orebody_resource_summary.xlsx')
        old_row = old_summary[old_summary.area.eq(area)].iloc[0]
        grade = align_grade_table(pd.read_excel(inputs / 'predicted_grade.xlsx'), meta)
        resource, body = calculate_resource_summary(probability, current_meta, products['domains']['geology'],
                                                     grade, area, float(old_row.threshold), float(old_row.density_t_m3))
        resource.update(probability_model_status='historical_model_current_observation_mask_not_retrained',
                        grade_policy='historical_predictions_no_filling', source_sha256=provenance['source_sha256'],
                        missing_grade_body_voxels=int((body & ~np.isfinite(grade)).sum()),
                        contained_metal_scope='covered_grade_cells_only' if (~np.isfinite(grade[body])).any() else 'full_model_body')
        resources.append(resource)
        indices = np.argwhere(body)
        cells = pd.DataFrame({axis: meta[axis + '_coords'][indices[:, i]] for axis, i in zip('xyz', (2, 1, 0))})
        cells['probability_raw'] = probability[body]
        cells['grade_pct'] = grade[body]
        cells['grade_available'] = np.isfinite(grade[body])
        cells['cell_volume_m3'] = np.prod(meta['spacing'])
        cells['ore_tonnage_t'] = cells.cell_volume_m3 * float(old_row.density_t_m3)
        cells['contained_metal_t'] = cells.ore_tonnage_t * cells.grade_pct / 100
        np.testing.assert_allclose(cells.contained_metal_t.sum(), resource['contained_metal_t'])
        with pd.ExcelWriter(directory / 'resource_calculation_chain.xlsx') as writer:
            pd.DataFrame([flat_row(resource)]).to_excel(writer, sheet_name='summary', index=False)
            cells.to_excel(writer, sheet_name='selected_cells', index=False)
        pd.DataFrame([flat_row(resource)]).to_excel(directory / 'orebody_resource_summary.xlsx', index=False)
        plot_resource_summary([resource], directory / 'orebody_resource_summary.png')
        figure = plot_orebody_grade_3d(probability, current_meta, body_mask=body,
            grade_result=dict(conditional_grade_pct=grade, grade_valid_mask=np.isfinite(grade),
                              grade_semantics='model_prediction_including_unvalidated_extrapolation'),
            area_label=f'area{area}', title_suffix='当前掩膜 / 历史模型品位；未知区域不补值',
            save_path=directory / 'probability_grade_3d_predicted.png')
        if figure is not None:
            plt.close(figure)
        values, x, y, info = load_geology_projection(directory)
        old_u = json.loads((archive / f'uranium/uranium_compare_{area}.json').read_text(encoding='utf-8'))
        info['comparison_constraints'] = {k: old_u['constraint'][k] for k in ('distance_scale_m', 'max_distance_m')}
        info['probability_model_status'] = resource['probability_model_status']
        write_uranium_comparison(area, values, x, y, load_sheet7_reference(workbook), output / 'uranium',
                                 info, borehole_table=classes, constraint_borehole_table=classes)
        print('DERIVED_RESULT', json.dumps(flat_row(resource), ensure_ascii=True), flush=True)
    if resources:
        result = pd.DataFrame([flat_row(r) for r in resources])
        result.to_excel(output / 'voxel/orebody_resource_summary.xlsx', index=False)
        result.to_csv(output / 'voxel/orebody_resource_summary.csv', index=False, encoding='utf-8-sig')
        plot_resource_summary(resources, output / 'voxel/orebody_resource_summary.png')
    for path, value in provenance['original_hashes'].items():
        assert digest(path) == value, f'Original input changed during rebuild: {path}'
    (output / 'rebuild_manifest.json').write_text(json.dumps(dict(inputs=provenance, masks=summaries,
        resource_diagnostics=resources, no_training=True, source_unchanged=True,
        probabilities_unchanged=True, historical_training_masks_unchanged=True), ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--prior-source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--masks-only', action='store_true')
    a = p.parse_args()
    run(a.archive, a.source, a.prior_source, a.output, a.masks_only)
