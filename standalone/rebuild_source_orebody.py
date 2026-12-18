"""Rebuild a source orebody without repairing coordinates or fitting predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from ACAWLR.grade_data import load_grade_data
from ACAWLR.orebody_resources import calculate_surface_resources
from ACAWLR.standalone.source_voxel_comparison import render_area


def run(workbook, output, area=1, body=4):
    workbook, output = Path(workbook).resolve(), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(workbook.read_bytes()).hexdigest()
    data = load_grade_data(workbook, pd.read_excel(workbook, sheet_name=0))
    rows, meshes = calculate_surface_resources(data, density_t_m3=2.1)
    selected = rows[rows.area.eq(area) & rows.orebody_id.eq(body)]
    parts = meshes.get(f'A{area}:O{body}', [])
    if not parts:
        raise ValueError(selected[['status', 'rejected_geometry_json']].to_dict('records'))
    controls = data['intersections'].query('area_id == @area and orebody_id == @body')
    boundary = data['vertices'].query('area_id == @area and orebody_id == @body')
    qc = data['polygon_qc']
    qc = qc.query('area_id == @area and orebody_id == @body') if len(qc) else qc
    vertices, faces, triangles, topology = [], [], [], []
    for part_id, part in enumerate(parts):
        v, f = np.asarray(part['vertices']), np.asarray(part['faces'])
        n = part['top_vertex_count']
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        if not np.all(counts == 2):
            raise ValueError('source mesh is not a closed two-manifold shell')
        topology.append(dict(part=part_id, vertices=len(v), faces=len(f), closed=True))
        for i, xyz in enumerate(v):
            vertices.append(dict(part=part_id, vertex=i, x=xyz[0], y=xyz[1], z=xyz[2],
                                 source_grade_pct=part['source_grade_pct'][i % n], surface='top' if i < n else 'bottom'))
        for i, face in enumerate(f):
            faces.append(dict(part=part_id, face=i, a=int(face[0]), b=int(face[1]), c=int(face[2])))
        for i, tri in enumerate(part['top_faces']):
            xy = v[tri, :2]
            delta = xy[1:]-xy[0]
            a = abs(np.linalg.det(delta))/2
            h = v[tri, 2]-v[tri+n, 2]
            g = part['source_grade_pct'][tri]
            volume = a*h.sum()/3
            metal = 2.1/100*a*(h.sum()*g.sum()+h@g)/12
            triangles.append(dict(part=part_id, triangle=i, a=int(tri[0]), b=int(tri[1]), c=int(tri[2]),
                                  area_m2=a, volume_m3=volume, contained_metal_t=metal))
    triangle_table = pd.DataFrame(triangles)
    result = selected.iloc[0]
    np.testing.assert_allclose(triangle_table.volume_m3.sum(), result.volume_m3, rtol=1e-10)
    np.testing.assert_allclose(triangle_table.contained_metal_t.sum(), result.source_contained_metal_t, rtol=1e-10)
    with pd.ExcelWriter(output/'source_orebody_rebuild.xlsx') as writer:
        selected.to_excel(writer, sheet_name='selected_body', index=False)
        rows.to_excel(writer, sheet_name='all_source_bodies', index=False)
        boundary.to_excel(writer, sheet_name='source_boundary', index=False)
        qc.to_excel(writer, sheet_name='boundary_QC', index=False)
        controls.to_excel(writer, sheet_name='source_intersections', index=False)
        pd.DataFrame(vertices).to_excel(writer, sheet_name='mesh_vertices', index=False)
        pd.DataFrame(faces).to_excel(writer, sheet_name='mesh_faces', index=False)
        triangle_table.to_excel(writer, sheet_name='triangle_integrals', index=False)
    # Portable OBJ in physical XYZ metres; no renderer-specific dependencies.
    obj, offset = [], 0
    for part in parts:
        obj.extend('v '+' '.join(f'{x:.10f}' for x in xyz) for xyz in part['vertices'])
        obj.extend('f '+' '.join(str(int(i)+offset+1) for i in face) for face in part['faces'])
        offset += len(part['vertices'])
    (output/f'area{area}_orebody{body}.obj').write_text('\n'.join(obj)+'\n', encoding='ascii')
    fig = plt.figure(figsize=(15, 7), layout='constrained')
    fig.get_layout_engine().set(wspace=.18)
    ax = fig.add_subplot(121, projection='3d')
    plan = fig.add_subplot(122)
    for i, part in enumerate(parts):
        color = ['#ae72b5', '#3c9caa'][i % 2]
        ax.add_collection3d(Poly3DCollection(part['vertices'][part['faces']], facecolor=color,
                                           edgecolor='#333333', linewidth=.35, alpha=.8))
        ring = np.vstack([part['polygon_ring'], part['polygon_ring'][:1]])
        plan.fill(ring[:, 0], ring[:, 1], color=color, alpha=.5)
        plan.plot(ring[:, 0], ring[:, 1], color=color)
    valid_controls = controls[controls.qc_status.eq('valid')]
    for r in valid_controls.itertuples():
        ax.plot([r.x, r.x], [r.y, r.y], [r.bottom_z_m, r.top_z_m], color='black', linewidth=3)
        ax.text(r.x, r.y, r.top_z_m, r.hole_id, fontsize=8)
        plan.scatter(r.x, r.y, color='black', s=22)
        plan.annotate(r.hole_id, (r.x, r.y), xytext=(5, 5), textcoords='offset points', fontsize=9)
    cloud = np.vstack([p['vertices'] for p in parts] + [valid_controls[['x', 'y', 'top_z_m']].to_numpy(),
                                                     valid_controls[['x', 'y', 'bottom_z_m']].to_numpy()])
    low, high = cloud.min(0), cloud.max(0)
    span = np.maximum(high-low, 1.)
    for i, name in enumerate('xyz'):
        getattr(ax, f'set_{name}lim')(low[i]-.1*span[i], high[i]+.1*span[i])
        getattr(ax, f'set_{name}label')(name.upper()+' (m)')
    ax.set_box_aspect([span[0], span[1], span[2]*2])
    ax.view_init(25, -65)
    plan.set(xlabel='X (m)', ylabel='Y (m)', title='Supported source boundary and own-body controls')
    plan.set_aspect('equal')
    for axis in (ax, plan):
        axis.ticklabel_format(style='plain', useOffset=False)
        axis.tick_params(labelsize=8)
    status = str(result.status)
    fig.suptitle(f'Area {area} / O{body} | Source surface rebuild | {status}\n'
                 f'Volume {result.volume_m3:,.2f} m3 | Contained metal {result.source_contained_metal_t:,.2f} t')
    support_note = ('All source boundary subblocks reconstructed.' if status == 'ok'
                    else 'Partial status excludes invalid subblocks.')
    fig.supxlabel('Sheet2 boundary + Sheet10 own-body interfaces; density 2.1 t/m3; no prediction threshold.\n'
                  f'{support_note} Source IDW interpretation, not economic reserves. Z display: 2x.', fontsize=9)
    fig.savefig(output/f'area{area}_orebody{body}_rebuilt.png', dpi=180)
    plt.close(fig)
    comparison = render_area(data, area, output/'voxel', workbook)
    from ACAWLR.geo_modeling.display_support import export_source_display_support
    archive = workbook.parent/'归档中'/'figure'/'voxel'/f'area{area}'/'asppn_probability_inference_raw.npz'
    expansion = None
    if archive.exists():
        with np.load(archive) as source:
            meta = {k:source[k] for k in ('x_coords','y_coords','z_coords','spacing','valid_mask','inference_domain_mask')}
            expansion = export_source_display_support(source['probability_raw'], meta, data,
                                                       output/'voxel'/f'area{area}', area=area, orebody=body)
    assert hashlib.sha256(workbook.read_bytes()).hexdigest() == source_hash, 'workbook changed during rebuild; rerun'
    report = dict(source_workbook=str(workbook), source_sha256=source_hash, area=area, orebody=body,
                  status=status, boundary_status=result.boundary_status, mesh_parts=topology,
                  source_volume_m3=float(result.volume_m3), source_metal_t=float(result.source_contained_metal_t),
                  area_supported_source_total_t=float(rows.loc[rows.area.eq(area), 'source_contained_metal_t'].sum()),
                  invalid_boundary_rows=boundary.loc[boundary.qc_status.ne('valid'), ['source_row','x_raw','y_raw']].to_dict('records'),
                  independent_triangle_recompute_passed=True, display_expansion=expansion,
                  comparison=comparison, source_workbook_modified=False)
    (output/'rebuild_manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workbook', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.workbook, args.out), ensure_ascii=False, indent=2))
