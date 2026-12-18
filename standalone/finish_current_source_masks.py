"""Validate rebuilt masks and refresh source geometry products without training."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ACAWLR.standalone.rebuild_current_source_masks import digest, load_grid, coverage
from ACAWLR.standalone.rebuild_geomask_resources import align_grade_table
from ACAWLR.geo_modeling.current_geo_mask import rasterize_grade_intersections
from ACAWLR.geo_modeling.sources_observed import load_drillhole_frames
from ACAWLR.geo_modeling.sheet1_evidence import rasterize_sheet1_mineralization
from ACAWLR.voxel_output_contract import interpretation_domains, masked_max_projection
from ACAWLR.visual.grade_viz import plot_orebody_grade_3d
from ACAWLR.orebody_resources import export_surface_resources
from ACAWLR.standalone.source_voxel_comparison import render_area


def finish(output):
    output = Path(output).resolve()
    manifest = json.loads((output/'rebuild_manifest.json').read_text(encoding='utf-8'))
    workbook = output/'inputs/drillhole.xlsx'
    intervals, gd = load_drillhole_frames(workbook)
    validations = []
    for area in (1, 2):
        directory = output/f'voxel/area{area}'
        inputs = output/f'inputs/area{area}'
        p, meta = load_grid(inputs/'asppn_probability_inference_raw.npz')
        with np.load(directory/'current_source_valid_mask.npz') as data:
            meta['valid_mask'] = meta['support_mask'] = data['valid_mask'].copy()
        with np.load(directory/'gempy_stratiform_geo_mask.npz') as data:
            mask = data['geo_mask'].copy()
        audit = json.loads((directory/'geo_mask_build_audit.json').read_text(encoding='utf-8'))
        cols = np.zeros(p.shape[1:], bool)
        for r in intervals[intervals.mining_area.eq(area)].itertuples():
            ix, iy = np.abs(meta['x_coords']-r.x).argmin(), np.abs(meta['y_coords']-r.y).argmin()
            if abs(meta['x_coords'][ix]-r.x)<=meta['spacing'][0]/2+1e-6 and abs(meta['y_coords'][iy]-r.y)<=meta['spacing'][1]/2+1e-6:
                cols[iy, ix] = True
        domains = interpretation_domains(p, meta, mask, audit['mask_details']['mask_policy']['boundary_m'], cols)
        effective = domains['geology']
        assert not (effective & ~meta['inference_domain_mask']).any()
        observed = rasterize_sheet1_mineralization(intervals, meta, area)['mask'] & domains['prediction']
        grade_observed = rasterize_grade_intersections(gd, meta, area)['mask']
        assert not (observed & ~effective).any()
        assert not (grade_observed & ~effective).any()
        cov = coverage(gd, meta, effective, area)
        assert cov.interval_cells.eq(cov.covered_cells).all()
        cov.to_excel(directory/'current_interval_mask_coverage.xlsx', index=False)
        exported = pd.read_excel(directory/'geology_projection_values.xlsx')
        np.testing.assert_allclose(masked_max_projection(p, effective).ravel(), exported.geology_max_probability, equal_nan=True)
        resource = next(r for r in manifest['resource_diagnostics'] if r['area']==area)
        body = effective & (p>=resource['threshold'])
        cells = pd.read_excel(directory/'resource_calculation_chain.xlsx', sheet_name='selected_cells')
        assert len(cells)==body.sum()==resource['body_voxels']
        assert cells.cell_volume_m3.sum()==resource['orebody_volume_m3']
        np.testing.assert_allclose(cells.contained_metal_t.sum(), resource['contained_metal_t'])
        assert cells.grade_available.sum()/len(cells)==resource['grade_coverage_fraction']
        np.savez_compressed(directory/'current_interpretation_masks.npz',
            geo_mask=mask, effective_geo_mask=effective, body_mask=body,
            current_source_valid_mask=meta['support_mask'],
            **{k:meta[k] for k in ('x_coords','y_coords','z_coords','spacing','inference_domain_mask')},
            metadata_json=json.dumps(dict(source_sha256=manifest['inputs']['source_sha256'],
                body_threshold=resource['threshold'], probability_model_status=resource['probability_model_status'])))
        grade = align_grade_table(pd.read_excel(inputs/'predicted_grade.xlsx'), meta)
        fig = plot_orebody_grade_3d(p, meta, body_mask=body,
            grade_result=dict(conditional_grade_pct=grade, grade_valid_mask=np.isfinite(grade),
                grade_semantics='model_prediction_including_unvalidated_extrapolation'),
            area_label=f'area{area}', title_suffix='当前掩膜 / 历史模型品位；未知区域不补值',
            save_path=directory/'probability_grade_3d_predicted.png')
        if fig is not None:
            plt.close(fig)
        # Frozen grades are copied only for source surface sampling. Publication
        # deliberately excludes these historical prediction input files.
        shutil.copy2(inputs/'predicted_grade.xlsx', directory/'predicted_grade.xlsx')
        render_area(gd, area, output/'voxel', workbook)
        validations.append(dict(area=area, raw_geo_cells=int(mask.sum()), effective_geo_cells=int(effective.sum()),
            positive_sheet1_cells=int(observed.sum()), grade_observed_unique_cells=int(grade_observed.sum()),
            grade_interval_overlap_cells=int(cov.interval_cells.sum()), all_observations_covered=True,
            raw_projection_matches=True, independent_cell_volume_metal_sums_passed=True))

    surface = export_surface_resources(gd, output/'voxel', density_t_m3=2.1)
    totals = []
    for area, group in surface.groupby('area'):
        valid = group[group.volume_m3.notna()]
        volume, metal = float(valid.volume_m3.sum()), float(valid.source_contained_metal_t.sum())
        totals.append(dict(area=int(area), volume_m3=volume, density_t_m3=2.1,
            ore_tonnage_t=volume*2.1, source_mean_grade_pct=metal/(volume*2.1)*100 if volume else None,
            source_contained_metal_t=metal, supported_bodies=len(valid), complete_bodies=int(group.status.eq('ok').sum()),
            source_sha256=manifest['inputs']['source_sha256'],
            quantity_role='supported_source_surface_not_economic_reserve',
            overlapping_xy_without_layer_identity='single_ring_reconstruction_limitation_not_source_3d_error'))
    pd.DataFrame(totals).to_excel(output/'voxel/source_resource_area_totals.xlsx', index=False)
    surface_manifest_path = output/'voxel/orebody_surface_resource_manifest.json'
    sm = json.loads(surface_manifest_path.read_text(encoding='utf-8'))
    sm.update(source_sha256=manifest['inputs']['source_sha256'],
        predicted_grade_status='historical_predictions_not_retrained',
        projected_crossing_policy='not_proof_of_3d_error; explicit_layer_grouping_needed_for_single_ring_mesh')
    surface_manifest_path.write_text(json.dumps(sm, ensure_ascii=False, indent=2), encoding='utf-8')

    # Check the actual archived split evidence at the changed source holes.
    original_npz = Path(next(k for k in manifest['inputs']['original_hashes'] if 'area1' in k and k.endswith('asppn_probability_inference_raw.npz')))
    old = pd.read_excel(output/'inputs/prior_geometry_source.xlsx', sheet_name='Sheet1')
    records = []
    for split in ('train', 'validation', 'test'):
        path = original_npz.parent/f'asppn_redox_classification_{split}.npz'
        with np.load(path) as d:
            for hole in ('ZKSB1-0','ZKSB1-4','ZKX0-0-1'):
                r = old[old.hole_id.astype(str).str.upper().eq(hole)].iloc[0]
                ix, iy = np.abs(d['x_coords']-r.x).argmin(), np.abs(d['y_coords']-r.y).argmin()
                observed = d['observed_mask'][:,iy,ix].astype(bool)
                codes = np.unique(d['hole_code_grid'][:,iy,ix][observed]).tolist()
                records.append(dict(hole=hole, split=split, old_x=r.x, old_y=r.y,
                    observed_cells=int(observed.sum()), hole_codes_json=json.dumps(codes),
                    scope='archived_split_column_evidence_shared_XY_may_contain_multiple_holes',
                    file=str(path), sha256=digest(path)))
    pd.DataFrame(records).to_excel(output/'training_input_change_evidence.xlsx', index=False)
    for path, expected in manifest['inputs']['original_hashes'].items():
        assert digest(path)==expected
    result = dict(areas=validations, source_totals=totals, source_unchanged=True,
        historical_probabilities_and_training_masks_unchanged=True, no_training=True,
        training_requirement='Area1 main and grade inputs changed; rebuild split-aware training features and retrain for source-consistent prediction',
        tests='See the accompanying tests.log for this run')
    (output/'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    finish(parser.parse_args().output)
