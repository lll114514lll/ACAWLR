"""Build observation-conditioned geometry on the current Excel prediction grid."""

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..data_utils import DRILLHOLE_PATH
from .mask_policy import resolve_interpretation_mask_policy, stratiform_mask_kwargs
from .run_gempy_modeling import _model_family
from .sheet1_evidence import rasterize_sheet1_mineralization, rasterize_sheet1_nonmineralized
from .sources_observed import load_drillhole_frames, load_observed_orebody_pairs
from .stratiform_mask import (
    GEO_MASK_ARTIFACT, GEO_MASK_SCHEMA_VERSION, build_stratiform_geo_mask,
    load_geo_mask_for, save_geo_mask,
)


def workbook_fingerprint(workbook):
    path = Path(workbook).resolve()
    stat = path.stat()
    return {'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def geometry_grid_fingerprint(voxel_meta):
    digest = hashlib.sha256()
    for name in ('x_coords', 'y_coords', 'z_coords', 'spacing'):
        digest.update(name.encode())
        digest.update(np.asarray(voxel_meta[name], dtype=np.float64).tobytes())
    for name in ('inference_domain_mask', 'padding_mask'):
        digest.update(name.encode())
        value = voxel_meta.get(name)
        if value is not None:
            digest.update(np.asarray(value, dtype=bool).tobytes())
    return digest.hexdigest()


def geometry_implementation_fingerprint():
    digest = hashlib.sha256()
    for filename in ('current_geo_mask.py', 'production_evidence.py', 'sheet1_lateral.py', 'stratiform_mask.py',
                     'sheet1_evidence.py', 'run_gempy_modeling.py', 'mask_policy.py', 'xy_extension.py',
                     'source_surface_mask.py', '../orebody_grade.py', '../surface_triangulation.py'):
        digest.update((Path(__file__).parent / filename).read_bytes())
    return digest.hexdigest()


def rasterize_grade_intersections(grade_data, voxel_meta, area):
    """Retain valid Sheet10/11 intervals at their actual hole columns.

    GemPy samples cell centres and can miss a thin or steep observed interval.
    Exact positive interval overlap is evidence even when interpolation misses
    it; this adds no inferred lateral support or invented grade values.
    """
    source = grade_data.get('intersections', pd.DataFrame())
    frame = pd.DataFrame()
    if len(source):
        selected = source[source.area_id.eq(area) & source.qc_status.eq('valid')]
        frame = pd.DataFrame(dict(hole_id=selected.hole_id_norm, mining_area=selected.area_id,
            x=selected.x, y=selected.y, mineralized=1.,
            z_top_absolute=selected.top_z_m, z_bottom_absolute=selected.bottom_z_m))
    evidence = rasterize_sheet1_mineralization(frame, voxel_meta, area)
    for key, invert in (('inference_domain_mask', False), ('padding_mask', True)):
        domain = voxel_meta.get(key)
        if domain is not None:
            evidence['mask'] &= ~np.asarray(domain, bool) if invert else np.asarray(domain, bool)
    evidence['details'].update(source='valid_Sheet10_11_own_body_intersections',
        coordinate_contract='saved_top_elevation_and_thickness',
        interval_semantics='own_body_intersection_not_interpolated_layer',
        observed_voxels=int(evidence['mask'].sum()))
    return evidence


def build_current_geo_mask(area, voxel_meta, directory, workbook=None):
    voxel_meta = dict(voxel_meta)
    voxel_meta['shape'] = tuple(len(voxel_meta[name]) for name in ('z_coords', 'y_coords', 'x_coords'))
    workbook = Path(workbook or DRILLHOLE_PATH).resolve()
    fingerprint = workbook_fingerprint(workbook)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    intervals, grade_data = load_drillhole_frames(workbook)
    controls = intervals.copy()
    if 'mining_area' in controls:
        controls = controls[pd.to_numeric(controls['mining_area'], errors='coerce').eq(int(area))]
    controls = controls[['hole_id', 'x', 'y']].dropna().drop_duplicates().to_dict('records')
    sheet1 = rasterize_sheet1_mineralization(intervals, voxel_meta, area)
    grade_observations = rasterize_grade_intersections(grade_data, voxel_meta, area)
    sheet1['intervals'].to_csv(directory / 'sheet1_mineralization_evidence.csv',
                               index=False, encoding='utf-8-sig')
    pairs, support = load_observed_orebody_pairs(
        grade_data=grade_data, area_ids=[area], include_unsupported=True)
    support.to_csv(directory / 'gempy_true_support.csv', index=False, encoding='utf-8-sig')
    for pair in pairs:
        pair.provenance['_voxel_meta'] = voxel_meta
    gempy_failure = None
    try:
        labels, outcomes, _, _ = _model_family(pairs)
    except Exception as exc:
        labels, outcomes = None, []
        gempy_failure = f'{type(exc).__name__}: {exc}'
        print(f'[WARN] [area{area}] Sheet10/11 GemPy unavailable: {gempy_failure}')
    outcome_records = [outcome.to_dict() for outcome in outcomes]
    for outcome in outcome_records:
        if outcome['status'] != 'computed':
            print(f'[WARN] [area{area}] GemPy object {outcome["object_key"]}: '
                  f'{outcome["status"]} {outcome["reason"]}')
    shape = tuple(len(voxel_meta[name]) for name in ('z_coords', 'y_coords', 'x_coords'))
    has_layers = labels is not None and np.any(labels)
    audit = {'area': area, 'source_workbook_fingerprint': fingerprint,
             'sheet1_evidence': sheet1['details'], 'gempy_outcomes': outcome_records,
             'gempy_failure': gempy_failure, 'grid_shape': list(shape),
             'role': 'post_inference_observation_conditioned_not_independent_evaluation',
             'uses_probability_or_prior_as_label': False}
    if not has_layers and not sheet1['mask'].any() and not grade_observations['mask'].any():
        audit['status'] = 'unavailable_no_source_mineralization_or_supported_gempy'
        (directory / 'geo_mask_build_audit.json').write_text(
            json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
        return None, audit['status']
    policy = resolve_interpretation_mask_policy(area, voxel_meta)
    control_columns = np.zeros(shape[1:], dtype=bool)
    x_coords = np.asarray(voxel_meta['x_coords'], dtype=float)
    y_coords = np.asarray(voxel_meta['y_coords'], dtype=float)
    for control in controls:
        ix = int(np.abs(x_coords - float(control['x'])).argmin())
        iy = int(np.abs(y_coords - float(control['y'])).argmin())
        if (abs(x_coords[ix] - float(control['x'])) <= voxel_meta['spacing'][0] / 2 + 1e-6 and
                abs(y_coords[iy] - float(control['y'])) <= voxel_meta['spacing'][1] / 2 + 1e-6):
            control_columns[iy, ix] = True
    voxel_meta['interpretation_control_columns'] = control_columns
    result = build_stratiform_geo_mask(
        labels if has_layers else np.zeros(shape, dtype=np.int32),
        sheet1['mask'] if sheet1['mask'].any() else None, voxel_meta,
        observed_negative_mask=rasterize_sheet1_nonmineralized(intervals, voxel_meta, area),
        **stratiform_mask_kwargs(policy))
    from .source_surface_mask import complete_source_fallback
    source_mask, source_band, source_records = complete_source_fallback(
        grade_data, area, outcome_records, voxel_meta, policy,
        rasterize_sheet1_nonmineralized(intervals, voxel_meta, area))
    added_source = source_band & ~result['mask']
    if source_band.any():
        result['mask'] |= source_band
        footprint = result['mask'].any(axis=0)
        result['band_thickness_m'] = np.where(footprint, result['mask'].sum(axis=0)*voxel_meta['spacing'][2], np.nan).astype(np.float32)
        result['centre_z_m'] = np.divide(
            (result['mask']*np.asarray(voxel_meta['z_coords'])[:, None, None]).sum(axis=0),
            result['mask'].sum(axis=0), out=np.full(footprint.shape, np.nan), where=footprint).astype(np.float32)
        result['details']['mask_voxels'] = int(result['mask'].sum())
        result['details']['footprint_columns'] = int(footprint.sum())
        result['details']['source'] += ' + complete_source_closed_surfaces_for_insufficient_point_objects'
        np.savez_compressed(directory/'source_surface_fallback_mask.npz',
            source_mask=source_mask, buffered_mask=source_band, added_mask=added_source,
            **{name: voxel_meta[name] for name in ('x_coords', 'y_coords', 'z_coords', 'spacing')},
            metadata_json=json.dumps(source_records, ensure_ascii=False))
    result['details']['source_surface_fallback'] = source_records
    result['details']['source_surface_added_cells'] = int(added_source.sum())
    exact_added = grade_observations['mask'] & ~result['mask']
    result['mask'] |= grade_observations['mask']
    negative = rasterize_sheet1_nonmineralized(intervals, voxel_meta, area)
    from .production_evidence import production_evidence, constrain_production_geometry
    evidence = production_evidence(intervals, voxel_meta, area)
    result['mask'], evidence_audit = constrain_production_geometry(
        result['mask'], evidence, grade_observations['mask'])
    exact_added &= result['mask']
    result['details']['production_evidence'] = evidence_audit
    result['details']['grade_intersection_evidence'] = dict(grade_observations['details'],
        added_cells=int(exact_added.sum()),
        overlaps_sheet1_nonmineralized_cells=int((grade_observations['mask'] & negative).sum()),
        conflict_policy='retain_source_records_Sheet1_negative_veto_for_interpreted_geometry')
    footprint = result['mask'].any(axis=0)
    counts = result['mask'].sum(axis=0)
    result['band_thickness_m'] = np.where(footprint, counts*voxel_meta['spacing'][2], np.nan).astype(np.float32)
    result['centre_z_m'] = np.divide(
        (result['mask']*np.asarray(voxel_meta['z_coords'])[:, None, None]).sum(axis=0),
        counts, out=np.full(footprint.shape, np.nan), where=footprint).astype(np.float32)
    result['details'].update(mask_voxels=int(result['mask'].sum()), footprint_columns=int(footprint.sum()))
    result['details']['source'] += ' + source_evidence_conflict_checked_intervals'
    np.savez_compressed(directory / 'grade_intersection_observation_mask.npz',
        observed_mask=grade_observations['mask'], added_mask=exact_added,
        sheet1_nonmineralized_overlap=grade_observations['mask'] & negative,
        **{name: voxel_meta[name] for name in ('x_coords', 'y_coords', 'z_coords', 'spacing')})
    result['details'].update(
        mask_policy=policy, sheet1_evidence=sheet1['details'],
        sheet1_source_excel=str(workbook), source_workbook_fingerprint=fingerprint,
        source_borehole_controls=controls,
        geometry_grid_fingerprint=geometry_grid_fingerprint(voxel_meta),
        geometry_implementation_fingerprint=geometry_implementation_fingerprint(),
        gempy_outcomes=outcome_records, gempy_failure=gempy_failure,
        truth_figure_domain='Sheet10_11_only_not_fused_mask')
    if not has_layers:
        print(f'[WARN] [area{area}] No supported Sheet10/11 GemPy body; '
              'retaining source Sheet1 observations only, not a full-domain fallback')
    gap_count = result['details'].get('observed_voxels_in_protected_gap', 0)
    if gap_count:
        print(f'[WARN] [area{area}] Sheet1 observations in protected vertical gaps: '
              f'{gap_count} voxels; exact observations retained')
    path = save_geo_mask(directory / GEO_MASK_ARTIFACT, result, voxel_meta)
    details = dict(result['details'], path=str(path))
    audit.update(status='available', artifact=str(path), mask_details=details)
    (directory / 'geo_mask_build_audit.json').write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[INFO] [area{area}] Current-grid geology mask: '
          f'{int(result["mask"].sum())} voxels -> {path}')
    return result['mask'], details


def ensure_current_geo_mask(area, voxel_meta, directory, workbook=None, external_root=None):
    workbook = workbook or DRILLHOLE_PATH
    fingerprint = workbook_fingerprint(workbook)
    policy = resolve_interpretation_mask_policy(area, voxel_meta)
    paths = [Path(directory) / GEO_MASK_ARTIFACT]
    if external_root is not None:
        external = Path(external_root) / f'area{area}' / GEO_MASK_ARTIFACT
        if external.resolve() != paths[0].resolve():
            paths.append(external)
    shape = tuple(len(voxel_meta[name]) for name in ('z_coords', 'y_coords', 'x_coords'))
    for path in paths:
        try:
            mask, details = load_geo_mask_for(path, shape, voxel_meta['x_coords'],
                                               voxel_meta['y_coords'], voxel_meta['z_coords'])
        except Exception as exc:
            print(f'[WARN] [area{area}] Invalid geo_mask cache {path}: {exc}; rebuilding')
            continue
        if mask is None:
            continue
        if (details.get('schema_version', 1) >= GEO_MASK_SCHEMA_VERSION and
                details.get('source_workbook_fingerprint') == fingerprint and
                details.get('mask_policy') == policy and
                details.get('geometry_grid_fingerprint') == geometry_grid_fingerprint(voxel_meta) and
                details.get('geometry_implementation_fingerprint') == geometry_implementation_fingerprint() and
                not details.get('gempy_failure')):
            return mask, details
    return build_current_geo_mask(area, voxel_meta, directory, workbook)
