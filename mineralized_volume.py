import numpy as np


def thin_body_segments(intervals, z_coords, dz, allowed):
    z_coords = np.asarray(z_coords, float)
    allowed = np.asarray(allowed, bool)
    if (z_coords.ndim != 1 or not len(z_coords) or allowed.shape != z_coords.shape or
            not np.isfinite(z_coords).all() or (np.diff(z_coords) <= 0).any() or not np.isfinite(dz) or dz <= 0):
        raise ValueError('Matching finite Z coordinates and positive cell height required')
    clean = []
    for body_id, bottom, top in intervals:
        if int(body_id) <= 0 or not np.isfinite([bottom, top]).all() or top <= bottom:
            raise ValueError('Positive body ID and ordered finite mineralized interval required')
        clean.append((int(body_id), float(bottom), float(top)))
    if not clean:
        return []
    edges = np.unique(np.r_[z_coords - dz / 2, z_coords + dz / 2,
                            [bound for _, bottom, top in clean for bound in (bottom, top)]])
    segments = []
    for bottom, top in zip(edges[:-1], edges[1:]):
        if top - bottom <= 1e-9:
            continue
        midpoint = (bottom + top) / 2
        layer = int(np.abs(z_coords - midpoint).argmin())
        if not allowed[layer] or abs(z_coords[layer] - midpoint) > dz / 2 + 1e-8:
            continue
        owners = [body_id for body_id, low, high in clean if low < midpoint < high]
        if owners:
            segments.append({'bottom': float(bottom), 'top': float(top), 'layer': layer,
                             'orebody_id': owners[0] if len(set(owners)) == 1 else 0,
                             'candidate_orebody_ids': ';'.join(str(owner) for owner in sorted(set(owners))),
                             'fill': 1., 'evidence': 'modeled_between_hole_thin_body'})
    return segments


def constrain_logged_segments(segments, records):
    if not segments:
        return [], []
    records = [dict(record) for record in records]
    boundaries = [bound for record in records for bound in (record['bottom'], record['top'])
                  if np.isfinite(bound)]
    split = []
    for segment in segments:
        edges = np.unique([segment['bottom'], segment['top']] +
                          [bound for bound in boundaries if segment['bottom'] < bound < segment['top']])
        for bottom, top in zip(edges[:-1], edges[1:]):
            midpoint = (bottom + top) / 2
            covering = [index for index, record in enumerate(records)
                        if record['bottom'] < midpoint < record['top']]
            valid = [index for index in covering if records[index]['status'] == 'valid']
            positives = [index for index in valid if records[index]['mineralized'] > 0]
            veto = any(records[index]['status'] != 'valid' or records[index]['mineralized'] == 0
                       for index in covering)
            piece = dict(segment, bottom=float(bottom), top=float(top))
            piece['record_ids'] = positives
            if veto:
                piece.update(fill=0., evidence='logged_nonmineralized_or_quarantined_conflict')
            elif positives:
                piece['evidence'] = 'logged_positive_container_thickness_capped'
            else:
                piece.update(fill=0., evidence='unlogged_or_unknown_at_hole_column_not_counted')
            split.append(piece)
    audits = []
    for index, record in enumerate(records):
        if record['status'] != 'valid' or record['mineralized'] <= 0:
            continue
        capacity = float(record['mineralized'])
        eligible = [piece for piece in split if index in piece['record_ids'] and piece['fill'] > 0]
        before = sum((piece['top'] - piece['bottom']) * piece['fill'] for piece in eligible)
        factor = min(1., capacity / before) if before else 1.
        for piece in eligible:
            piece['fill'] *= factor
        audits.append({'record_index': index, 'capacity_m': capacity,
                       'modeled_thickness_before_cap_m': before, 'cap_factor': factor})
    for audit in audits:
        audit['accounted_thickness_m'] = sum((piece['top'] - piece['bottom']) * piece['fill']
                                           for piece in split if audit['record_index'] in piece['record_ids'])
        if audit['accounted_thickness_m'] > audit['capacity_m'] + 1e-8:
            raise ValueError('Logged mineralized thickness capacity exceeded')
    for piece in split:
        piece.pop('record_ids')
    return split, audits


def integrate_segments(segments, probability, grade, thresholds, xy_area, density=2.1):
    probability, grade = np.asarray(probability, float), np.asarray(grade, float)
    if (probability.ndim != 1 or probability.shape != grade.shape or
            not np.isfinite([xy_area, density]).all() or xy_area <= 0 or density <= 0):
        raise ValueError('Matching probability/grade and positive area/density required')
    rows = []
    for threshold in thresholds:
        if not 0 <= threshold <= 1:
            raise ValueError('Probability threshold must lie in [0,1]')
        for segment in segments:
            layer = segment['layer']
            if segment['fill'] <= 0 or not np.isfinite(probability[layer]) or probability[layer] < threshold:
                continue
            if not np.isfinite(grade[layer]) or grade[layer] < 0:
                raise ValueError('Selected mineralized volume has missing or invalid grade')
            volume = (segment['top'] - segment['bottom']) * segment['fill'] * xy_area
            rows.append({**segment, 'threshold': float(threshold), 'probability': float(probability[layer]),
                         'grade_pct': float(grade[layer]), 'volume_m3': float(volume),
                         'metal_t': float(volume * density * grade[layer] / 100)})
    return rows
