"""Source-based expansion for display/refinement; never training support."""
import numpy as np
from scipy.spatial import ConvexHull

from ..orebody_grade import _interpolate_surface


def expand_source_display_support(base_mask, voxel_meta, grade_data, area=1,
                                  orebody=4, xy_margin_m=100., z_margin_m=5.):
    """Cover complete source polygons, or a provisional valid-point envelope.

    The buffered domain is inferred support, NOT an observed ore boundary.
    Invalid source coordinates are excluded, never repaired.
    """
    base = np.asarray(base_mask, dtype=bool)
    spacing = np.asarray(voxel_meta['spacing'], float)
    axes = [np.asarray(voxel_meta[f'{a}_coords'], float) for a in 'xyz']
    if base.shape != tuple(len(c) for c in axes[::-1]):
        raise ValueError('display mask/grid shape mismatch')
    if not np.isfinite([xy_margin_m, z_margin_m]).all() or min(xy_margin_m, z_margin_m) < 0:
        raise ValueError('finite nonnegative display margins required')
    intervals = grade_data['intersections']
    intervals = intervals[intervals.area_id.eq(area) & intervals.orebody_id.eq(orebody)
                          & intervals.qc_status.eq('valid')]
    if intervals.hole_id_norm.nunique() < 3:
        raise ValueError('at least three own-body source holes required')
    vertices = grade_data['vertices']
    vertices = vertices[vertices.area_id.eq(area) & vertices.orebody_id.eq(orebody)]
    valid = vertices[vertices.qc_status.eq('valid')]
    points = np.unique(np.vstack([valid[['x_clean', 'y_clean']].to_numpy(float),
                                 intervals[['x', 'y']].to_numpy(float)]), axis=0)
    hull = ConvexHull(points)
    ring = points[hull.vertices]
    xx, yy = np.meshgrid(*axes[:2])
    query = np.column_stack([xx.ravel(), yy.ravel()])
    # Once source coordinates are valid, use the actual complete polygons,
    # preserving concavities instead of filling them with a convex envelope.
    source_polygons = [p for p in grade_data.get('polygons', [])
                       if p['area_id'] == area and p['orebody_id'] == orebody]
    complete = bool(source_polygons) and bool(vertices.qc_status.eq('valid').all())
    rings = [np.asarray(p['vertices'], float) for p in source_polygons] if complete else [ring]
    from matplotlib.path import Path as PolygonPath
    inside = np.zeros(len(query), bool)
    distance = np.full(len(query), np.inf)
    for boundary in rings:
        inside |= PolygonPath(np.vstack([boundary, boundary[:1]])).contains_points(query)
        for a, b in zip(boundary, np.roll(boundary, -1, axis=0)):
            edge = b-a
            if edge @ edge <= 1e-14:
                continue
            t = np.clip((query-a) @ edge / (edge @ edge), 0, 1)
            distance = np.minimum(distance, np.linalg.norm(query-a-t[:, None]*edge, axis=1))
    footprint = (inside | (distance <= xy_margin_m)).reshape(xx.shape)
    sample_xy = intervals[['x', 'y']].to_numpy(float)
    top, _ = _interpolate_surface(sample_xy, intervals.top_z_m.to_numpy(float), query)
    bottom, _ = _interpolate_surface(sample_xy, intervals.bottom_z_m.to_numpy(float), query)
    z = axes[2][:, None, None]
    extension = footprint[None] & (z+spacing[2]/2 > bottom.reshape(xx.shape)-z_margin_m) & (
        z-spacing[2]/2 < top.reshape(xx.shape)+z_margin_m)
    # Preserve exact observed intervals at the containing collar cell.
    for row in intervals.itertuples():
        ix, iy = (int(np.abs(c-value).argmin()) for c, value in zip(axes[:2], (row.x, row.y)))
        if abs(axes[0][ix]-row.x) <= spacing[0]/2 and abs(axes[1][iy]-row.y) <= spacing[1]/2:
            extension[:, iy, ix] |= ((axes[2]+spacing[2]/2 > row.bottom_z_m-z_margin_m) &
                                    (axes[2]-spacing[2]/2 < row.top_z_m+z_margin_m))
    domain = np.ones(base.shape, bool)
    for key, invert in (('inference_domain_mask', False), ('padding_mask', True)):
        if voxel_meta.get(key) is not None:
            mask = np.asarray(voxel_meta[key], bool)
            if mask.shape != base.shape:
                raise ValueError(f'{key} shape mismatch')
            domain &= ~mask if invert else mask
    extension &= domain
    output = (base | extension) & domain
    audit = {'area': area, 'orebody': orebody, 'xy_margin_m': float(xy_margin_m),
             'z_margin_m': float(z_margin_m), 'source_hull_xy': ring.tolist(),
             'source_boundary_rings_xy': [r.tolist() for r in rings],
             'uses_complete_source_boundary': complete,
             'ignored_invalid_vertices': int((~vertices.qc_status.eq('valid')).sum()),
             'original_cells': int((base & domain).sum()), 'expanded_cells': int(output.sum()),
             'added_cells': int((output & ~base).sum()),
             'role': 'inferred_display_refinement_domain_not_training_or_resource_volume',
             'changes_labels_or_probabilities': False,
             'boundary_method': ('complete_source_polygon_union_plus_margin' if complete else
                                 'convex_hull_of_valid_source_vertices_and_own_holes_plus_margin')}
    return output, audit


def export_source_display_support(probability, voxel_meta, grade_data, output, area=1, **policy):
    """Export an explicit expanded candidate map, keeping main geology separate."""
    import json
    from pathlib import Path
    import matplotlib.pyplot as plt
    import pandas as pd
    from ..voxel_output_contract import output_domains, masked_max_projection
    probability = np.asarray(probability)
    base = output_domains(probability, voxel_meta)['support']
    mask, audit = expand_source_display_support(base, voxel_meta, grade_data, area=area, **policy)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    axes = [np.asarray(voxel_meta[f'{a}_coords']) for a in 'xyz']
    spacing = np.asarray(voxel_meta['spacing'])
    np.savez_compressed(output/'source_expanded_display_support.npz', display_valid_mask=mask,
        original_support_mask=base, added_display_mask=mask & ~base,
        x_coords=axes[0], y_coords=axes[1], z_coords=axes[2], spacing=spacing,
        metadata_json=json.dumps(audit))
    before, after = (masked_max_projection(probability, m) for m in (base, mask))
    xx, yy = np.meshgrid(*axes[:2])
    pd.DataFrame(dict(x=xx.ravel(), y=yy.ravel(), original_support_max=before.ravel(),
                     expanded_display_max=after.ravel())).to_excel(
        output/'source_expanded_display_projection.xlsx', index=False)
    extent = (axes[0][0]-spacing[0]/2, axes[0][-1]+spacing[0]/2,
              axes[1][0]-spacing[1]/2, axes[1][-1]+spacing[1]/2)
    fig, panels = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    ring = np.asarray(audit['source_hull_xy'])
    margin = audit['xy_margin_m']+100
    for ax, field, label in zip(panels, (before, after), ('Original support', 'Expanded display support')):
        im = ax.imshow(field, origin='lower', extent=extent, vmin=0, vmax=1, cmap='YlOrRd')
        for boundary in audit['source_boundary_rings_xy']:
            closed = np.vstack([boundary, boundary[:1]])
            ax.plot(closed[:, 0], closed[:, 1], '--', color='#222222', linewidth=1)
        ax.set(title=label, xlabel='X (m)', ylabel='Y (m)',
               xlim=(ring[:, 0].min()-margin, ring[:, 0].max()+margin),
               ylim=(ring[:, 1].min()-margin, ring[:, 1].max()+margin))
        ax.ticklabel_format(style='plain', useOffset=False)
        ax.tick_params(labelsize=8)
    fig.colorbar(im, ax=list(panels), label='Raw probability, Z maximum', shrink=.75)
    boundary_label = 'source boundary' if audit['uses_complete_source_boundary'] else 'inferred source envelope'
    fig.suptitle(f'Area {area} / O{audit["orebody"]} | {boundary_label} + {audit["xy_margin_m"]:g} m')
    fig.supxlabel(f'Dashed line: {boundary_label}. Added area is extrapolation, not observed ore.\n'
                  'Probability values and training support unchanged; this display is not a reserve calculation.', fontsize=9)
    fig.savefig(output/'source_expanded_display_projection.png', dpi=180)
    plt.close(fig)
    (output/'source_expanded_display_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return audit
