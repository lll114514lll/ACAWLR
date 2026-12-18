"""Atomic, auditable union of observed Sheet1/10/11 mineralization."""

import numpy as np
import pandas as pd

from .hole_ids import normalize_hole_id


TRUTH_COLUMNS = (
    'truth_source_mask', 'truth_positive_source_mask', 'truth_negative_source_mask',
    'truth_conflict', 'truth_sheet1_mineralized',
)


def fuse_interval_truth(intervals, intersections):
    frame = intervals.copy()
    assays = intersections.copy() if intersections is not None else pd.DataFrame()
    records = []
    audit = {'policy': 'observed_positive_union_conflicts_retained',
             'uses_sheet7': False, 'unmapped_assays': [], 'invalid_assays': [],
             'source_bits': {'Sheet1': 1, 'Sheet10': 2, 'Sheet11': 4}}
    grouped_assays = {}
    for index, assay in assays.iterrows():
        source = str(assay.get('source_sheet', ''))
        if source not in ('Sheet10', 'Sheet11'):
            continue
        values = pd.to_numeric(pd.Series([
            assay.get('area_id'), assay.get('top_z_m'),
            assay.get('bottom_z_m')]), errors='coerce').to_numpy(float)
        if (not np.isfinite(values).all() or values[1] <= values[2]
                or not normalize_hole_id(assay.get('hole_id_norm', ''))):
            audit['invalid_assays'].append(str(index))
            continue
        key = (int(values[0]), normalize_hole_id(assay['hole_id_norm']))
        grouped_assays.setdefault(key, []).append((index, assay))
    mapped = set()
    for _, row in frame.iterrows():
        key = (int(row['mining_area']), normalize_hole_id(row['hole_id']))
        start, stop = float(row['depth_from']), float(row['depth_to'])
        elevation = float(row['elevation'])
        evidence = []
        cuts = {start, stop}
        for assay_index, assay in grouped_assays.get(key, []):
            low = elevation - float(assay['top_z_m'])
            high = elevation - float(assay['bottom_z_m'])
            if min(stop, high) - max(start, low) > 1e-8:
                cuts.update((max(start, low), min(stop, high)))
                evidence.append((low, high, assay))
                mapped.add(assay_index)
        original_value = pd.to_numeric(row.get('mineralized'), errors='coerce')
        sheet1_observed = np.isfinite(original_value)
        sheet1_positive = sheet1_observed and original_value > 0
        boundaries = sorted(cuts)
        for low, high in zip(boundaries[:-1], boundaries[1:]):
            if high - low <= 1e-8:
                continue
            positive = 1 if sheet1_positive else 0
            negative = 1 if sheet1_observed and not sheet1_positive else 0
            for assay_low, assay_high, assay in evidence:
                if min(high, assay_high) - max(low, assay_low) > 1e-8:
                    bit = 2 if assay['source_sheet'] == 'Sheet10' else 4
                    positive |= bit
            result = row.to_dict()
            result.update(depth_from=low, depth_to=high,
                          truth_source_mask=positive | negative,
                          truth_positive_source_mask=positive,
                          truth_negative_source_mask=negative,
                          truth_conflict=bool(positive and negative),
                          truth_sheet1_mineralized=original_value,
                          target=float(bool(positive)))
            result['mineralized'] = (
                float(original_value) * (high - low) / (stop - start)
                if sheet1_positive else (high - low if positive else 0.))
            result['source_interval_id'] = (
                f"{row.get('source_interval_id', key)}:{low:.9f}:{high:.9f}")
            if 'z_top_absolute' in frame.columns:
                result['z_top_absolute'] = elevation - low
            if 'z_bottom_absolute' in frame.columns:
                result['z_bottom_absolute'] = elevation - high
            if 'z_center_absolute' in frame.columns:
                result['z_center_absolute'] = elevation - (low + high) / 2.0
            if 'z_absolute' in frame.columns:
                result['z_absolute'] = elevation - (low + high) / 2.0
            records.append(result)
    for entries in grouped_assays.values():
        audit['unmapped_assays'].extend(str(index) for index, _ in entries if index not in mapped)
    for assay_index, assay in (
            pair for entries in grouped_assays.values() for pair in entries
            if pair[0] not in mapped):
        area = int(float(assay['area_id']))
        hole = normalize_hole_id(assay['hole_id_norm'])
        elevation = float(assay.get('collar_elevation_m', np.nan))
        if not np.isfinite(elevation):
            audit['invalid_assays'].append(str(assay_index))
            continue
        depth_start = elevation - float(assay['top_z_m'])
        depth_stop = elevation - float(assay['bottom_z_m'])
        result = {column: np.nan for column in frame.columns}
        result.update(mining_area=area, hole_id=hole, x=float(assay['x']),
                      y=float(assay['y']), elevation=elevation,
                      depth_from=depth_start, depth_to=depth_stop, target=1.,
                      mineralized=depth_stop-depth_start,
                      target_observed=True, truth_source_mask=(2 if assay['source_sheet'] == 'Sheet10' else 4),
                      truth_positive_source_mask=(2 if assay['source_sheet'] == 'Sheet10' else 4),
                      truth_negative_source_mask=0, truth_conflict=False,
                      truth_sheet1_mineralized=np.nan,
                      source_interval_id=f"real:{assay['source_sheet']}:{assay['source_row']}")
        if 'z_top_absolute' in frame.columns:
            result['z_top_absolute'] = float(assay['top_z_m'])
        if 'z_bottom_absolute' in frame.columns:
            result['z_bottom_absolute'] = float(assay['bottom_z_m'])
        if 'z_center_absolute' in frame.columns:
            result['z_center_absolute'] = elevation - (depth_start + depth_stop) / 2.0
        if 'z_absolute' in frame.columns:
            result['z_absolute'] = elevation - (depth_start + depth_stop) / 2.0
        records.append(result)
    output = pd.DataFrame(records)
    audit.update(input_intervals=len(frame), atomic_intervals=len(output),
                 conflicting_intervals=int(output['truth_conflict'].sum()),
                 thickness_before_m=float((frame.depth_to - frame.depth_from).sum()),
                 thickness_after_m=float((output.depth_to - output.depth_from).sum()))
    return output, audit
