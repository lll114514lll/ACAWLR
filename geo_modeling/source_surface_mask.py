"""Rasterize complete source surfaces when an implicit model lacks support.

This preserves the existing GemPy support threshold. The fallback is explicitly
a boundary-constrained source interpretation, not a fitted implicit model.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d

from ..orebody_grade import build_closed_orebody_mesh
from .xy_extension import extend_column_profiles


def _clip(polygon, axis, level, sign):
    result = []
    for first, second in zip(polygon, np.roll(polygon, -1, axis=0)):
        a, b = sign*(first[axis]-level), sign*(second[axis]-level)
        if a >= 0:
            result.append(first)
        if (a > 0 > b) or (a < 0 < b):
            result.append(first+a/(a-b)*(second-first))
    return np.asarray(result)


def rasterize_closed_source_parts(parts, meta):
    """Mark cells with positive-volume overlap with paired triangular surfaces."""
    x, y, z = (np.asarray(meta[name+'_coords']) for name in 'xyz')
    dx, dy, dz = np.asarray(meta['spacing'], float)
    mask = np.zeros((len(z), len(y), len(x)), bool)
    for part in parts:
        if part.get('status') != 'ok':
            continue
        vertices = np.asarray(part['vertices'], float)
        count = part['top_vertex_count']
        for face in np.asarray(part['top_faces'], int):
            prism = np.column_stack([vertices[face], vertices[face+count, 2]])
            xs = np.flatnonzero((x+dx/2 > prism[:, 0].min()) & (x-dx/2 < prism[:, 0].max()))
            ys = np.flatnonzero((y+dy/2 > prism[:, 1].min()) & (y-dy/2 < prism[:, 1].max()))
            for iy in ys:
                for ix in xs:
                    clipped = prism
                    for axis, low, high in ((0, x[ix]-dx/2, x[ix]+dx/2), (1, y[iy]-dy/2, y[iy]+dy/2)):
                        for level, sign in ((low, 1.), (high, -1.)):
                            if len(clipped) >= 3:
                                clipped = _clip(clipped, axis, level, sign)
                    if len(clipped) < 3:
                        continue
                    # Clip in Z too, using paired linear top/bottom values. A
                    # bounding Z interval alone can include empty prism corners.
                    zs = np.flatnonzero((z+dz/2 > clipped[:, 3].min()+1e-9) &
                                        (z-dz/2 < clipped[:, 2].max()-1e-9))
                    for iz in zs:
                        section = _clip(clipped, 2, z[iz]-dz/2, 1.)
                        if len(section) >= 3:
                            section = _clip(section, 3, z[iz]+dz/2, -1.)
                        if len(section) < 3:
                            continue
                        xy = section[:, :2]-section[0, :2]
                        area = abs(np.sum(xy[:, 0]*np.roll(xy[:, 1], -1)-xy[:, 1]*np.roll(xy[:, 0], -1)))/2
                        if area > 1e-8:
                            mask[iz, iy, ix] = True
    return mask


def complete_source_fallback(grade_data, area, outcomes, meta, policy, negative_mask=None):
    shape = tuple(len(meta[a+'_coords']) for a in 'zyx')
    exact = np.zeros(shape, bool)
    supported = np.zeros(shape, bool)
    records = []
    for outcome in outcomes:
        if outcome['status'] != 'skipped' or outcome.get('reason') != 'insufficient_points':
            continue
        body = int(outcome['object_key'].split(':O')[1])
        mesh = build_closed_orebody_mesh(grade_data, area, body)
        if mesh.get('status') != 'ok' or mesh.get('boundary_status') != 'complete':
            records.append(dict(orebody=body, status='not_used_incomplete_source', mesh_status=mesh.get('status')))
            continue
        body_mask = rasterize_closed_source_parts(mesh['parts'], meta)
        radius = int(np.ceil(policy['z_buffer_m']/float(meta['spacing'][2])))
        band = maximum_filter1d(body_mask, size=2*radius+1, axis=0, mode='constant', cval=0).astype(bool)
        extension, extension_audit = extend_column_profiles(band, meta, policy['xy_extension_m'],
                                                           negative_mask=negative_mask)
        band |= extension
        domain = np.asarray(meta.get('inference_domain_mask', np.ones(shape, bool)), bool)
        padding = np.asarray(meta.get('padding_mask', np.zeros(shape, bool)), bool)
        body_mask &= domain & ~padding
        band &= domain & ~padding
        exact |= body_mask
        supported |= band
        records.append(dict(orebody=body, status='complete_source_surface', n_holes=mesh['n_holes'],
            source_cells=int(body_mask.sum()), buffered_cells=int(band.sum()),
            extension=extension_audit, method='positive_volume_cell_overlap_with_closed_source_triangular_prisms',
            source='Sheet2_3_boundary_and_Sheet10_11_own_body_top_bottom',
            xy_extension_m=policy['xy_extension_m'], z_buffer_m=policy['z_buffer_m']))
    return exact, supported, records
