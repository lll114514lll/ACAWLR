"""Per-orebody surface integration, separate from buffered display voxels."""

from pathlib import Path

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from .orebody_grade import build_closed_orebody_mesh, _interpolate_surface, _valid_intersections
from .visual.style import apply_acawlr_style


def integrate_layer_part(part, grade_pct=None):
    vertices = np.asarray(part['vertices'], dtype=float)
    faces = np.asarray(part['top_faces'], dtype=int)
    count = int(part['top_vertex_count'])
    if count < 3 or vertices.shape != (2 * count, 3) or not np.isfinite(vertices).all():
        raise ValueError('finite paired top/bottom vertices required')
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError('top triangles required')
    if faces.min() < 0 or faces.max() >= count:
        raise ValueError('top triangle index outside top surface')
    if not np.allclose(vertices[:count, :2], vertices[count:, :2], rtol=0, atol=1e-7):
        raise ValueError('top/bottom XY vertices must match')
    thickness = vertices[:count, 2] - vertices[count:, 2]
    if (thickness < 0).any():
        raise ValueError('crossed top/bottom surfaces')
    triangles = vertices[faces, :2]
    edge_first = triangles[:, 1] - triangles[:, 0]
    edge_second = triangles[:, 2] - triangles[:, 0]
    areas = np.abs(edge_first[:, 0] * edge_second[:, 1] -
                   edge_first[:, 1] * edge_second[:, 0]) / 2.
    heights = thickness[faces]
    volumes = areas * heights.mean(axis=1)
    volume = float(volumes.sum())
    if volume <= 0:
        raise ValueError('positive surface volume required')
    if part.get('polygon_ring') is not None:
        ring = np.asarray(part['polygon_ring'], dtype=float)
        ring = ring - ring[0]
        polygon_area = abs(float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) -
                                        ring[:, 1] * np.roll(ring[:, 0], -1)))) / 2.
        if not np.isclose(areas.sum(), polygon_area, rtol=1e-7, atol=1e-5):
            raise ValueError('triangles overlap or do not partition authoritative polygon')
    result = {'volume_m3': volume, 'footprint_area_m2': float(areas.sum()),
              'mean_thickness_m': volume / float(areas.sum()),
              'grade_covered_volume_m3': 0., 'grade_volume_pct_m3': np.nan,
              'mean_grade_pct': np.nan}
    if grade_pct is not None:
        grades = np.asarray(grade_pct, dtype=float)
        if grades.shape != (count,):
            raise ValueError('one grade per paired surface vertex required')
        selected = grades[faces]
        valid = (np.isfinite(selected) & (selected >= 0)).all(axis=1)
        covered = float(volumes[valid].sum())
        integral = float(np.sum(areas[valid] * (
            selected[valid].sum(axis=1) * heights[valid].sum(axis=1) +
            (selected[valid] * heights[valid]).sum(axis=1)) / 12.))
        result.update(grade_covered_volume_m3=covered,
                      grade_volume_pct_m3=integral if covered else np.nan,
                      mean_grade_pct=integral / covered if covered else np.nan)
    return result


def grade_excel_sampler(frame):
    required = ['x', 'y', 'z', 'predicted_conditional_grade_pct']
    if frame.empty or not set(required) <= set(frame):
        raise ValueError('predicted grade Excel requires XYZ and grade')
    frame = frame[required].copy()
    if frame.duplicated(['x', 'y', 'z']).any():
        raise ValueError('duplicate predicted-grade coordinates')
    axes = [np.sort(frame[axis].unique()) for axis in 'zyx']
    indices = tuple(np.searchsorted(axis, frame[name]) for axis, name in zip(axes, 'zyx'))
    values = np.full(tuple(len(axis) for axis in axes), np.nan)
    values[indices] = frame['predicted_conditional_grade_pct']
    finite = np.isfinite(values) & (values >= 0)
    numerator = RegularGridInterpolator(axes, np.where(finite, values, 0.),
                                        bounds_error=False, fill_value=0.)
    weights = RegularGridInterpolator(axes, finite.astype(float),
                                      bounds_error=False, fill_value=0.)
    domain = RegularGridInterpolator(axes, finite.astype(float), method='nearest',
                                     bounds_error=False, fill_value=0.)

    def sample(points_xyz):
        points = np.asarray(points_xyz, dtype=float)[:, ::-1]
        support = weights(points)
        allowed = (support > 0) & (domain(points) > .5)
        result = np.full(len(points), np.nan)
        np.divide(numerator(points), support, out=result, where=allowed)
        return result

    return sample


def calculate_surface_resources(grade_data, grade_tables=None, density_t_m3=2.1):
    if not np.isfinite(density_t_m3) or density_t_m3 <= 0:
        raise ValueError('positive finite density in t/m3 required')
    rows, meshes = [], {}
    samplers = {int(area): grade_excel_sampler(table)
                for area, table in (grade_tables or {}).items() if not table.empty}
    for item in grade_data['support_summary'].itertuples():
        area, body = int(item.area_id), int(item.orebody_id)
        mesh = build_closed_orebody_mesh(grade_data, area, body)
        key = mesh['observed_orebody_key']
        row = {'area': area, 'orebody_id': body, 'orebody_key': key,
               'status': mesh['status'], 'n_holes': mesh['n_holes'],
               'density_t_m3': float(density_t_m3),
               'volume_method': 'triangle_area_integral_of_own_top_minus_bottom',
               'quantity_role': 'supported_surface_interpretation_not_economic_reserve',
               'geometry_source': 'Sheet2/3_boundary_and_Sheet10/11_own_body_vertical_intervals',
               'source_grade_basis': 'own_body_Sheet10/11_percent_IDW_then_volume_weighted',
               'predicted_grade_basis': 'existing_predicted_grade_Excel_sampled_at_own_body_mid_surface',
               'uses_probability_as_fill_fraction': False,
               'uses_buffered_geo_mask_as_physical_volume': False}
        rejected = [part for part in mesh.get('parts', []) + mesh.get('rejected_parts', [])
                    if part.get('status') != 'ok']
        row['rejected_geometry_json'] = json.dumps([
            {name: part.get(name) for name in ('polygon_index', 'status', 'error')}
            for part in rejected], ensure_ascii=False)
        row['boundary_status'] = mesh.get('boundary_status', mesh['status'])
        for name in ('volume_m3', 'footprint_area_m2', 'mean_thickness_m', 'ore_tonnage_t',
                     'source_mean_grade_pct', 'source_contained_metal_t',
                     'predicted_mean_grade_pct', 'predicted_grade_coverage_fraction',
                     'predicted_supported_metal_t', 'predicted_contained_metal_t'):
            row[name] = np.nan
        if mesh['status'] not in ('ok', 'partial'):
            rows.append(row)
            continue
        intersections = _valid_intersections(grade_data, area, body)
        own_holes = intersections.groupby('hole_id_norm', sort=True).agg(
            x=('x', 'median'), y=('y', 'median'), grade_pct=('grade_pct', 'mean'))
        totals = np.zeros(6, dtype=float)
        valid_parts = []
        try:
            for part in mesh['parts']:
                if part.get('status') != 'ok':
                    continue
                part = dict(part)
                count = part['top_vertex_count']
                vertices = np.asarray(part['vertices'], dtype=float)
                source_grade, _ = _interpolate_surface(
                    own_holes[['x', 'y']].to_numpy(), own_holes.grade_pct.to_numpy(), vertices[:count, :2])
                source = integrate_layer_part(part, source_grade)
                midpoints = (vertices[:count] + vertices[count:]) / 2.
                predicted_grade = (samplers[area](midpoints) if area in samplers else np.full(count, np.nan))
                predicted = integrate_layer_part(part, predicted_grade)
                totals += [source['volume_m3'], source['footprint_area_m2'],
                           source['grade_volume_pct_m3'], predicted['grade_covered_volume_m3'],
                           np.nan_to_num(predicted['grade_volume_pct_m3']), 1.]
                part['source_grade_pct'] = source_grade
                part['predicted_grade_pct'] = predicted_grade
                valid_parts.append(part)
        except ValueError as exc:
            row.update(status='unsupported_surface_integration', error=str(exc))
            rows.append(row)
            continue
        volume, area_xy, source_integral, predicted_volume, predicted_integral, part_count = totals
        if volume <= 0:
            row['status'] = 'unsupported_no_positive_surface_volume'
            rows.append(row)
            continue
        points = np.vstack([part['vertices'] for part in valid_parts])
        for index, axis in enumerate('xyz'):
            low, high = float(points[:, index].min()), float(points[:, index].max())
            row.update({f'{axis}_min': low, f'{axis}_max': high, f'{axis}_span_m': high - low})
        row.update(volume_m3=volume, footprint_area_m2=area_xy,
                   mean_thickness_m=volume / area_xy, n_mesh_parts=int(part_count),
                   ore_tonnage_t=volume * density_t_m3,
                   source_mean_grade_pct=source_integral / volume,
                   source_contained_metal_t=source_integral * density_t_m3 / 100.,
                   predicted_mean_grade_pct=predicted_integral / predicted_volume if predicted_volume else np.nan,
                   predicted_grade_coverage_fraction=predicted_volume / volume,
                   predicted_supported_metal_t=predicted_integral * density_t_m3 / 100. if predicted_volume else np.nan,
                   predicted_contained_metal_t=(predicted_integral * density_t_m3 / 100.
                                                if np.isclose(predicted_volume, volume, rtol=1e-8) else np.nan))
        meshes[key] = valid_parts
        rows.append(row)
    return pd.DataFrame(rows), meshes


def export_surface_resources(grade_data, root, density_t_m3=2.1):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    grade_tables = {}
    for area in (1, 2, 3):
        path = root / f'area{area}' / 'predicted_grade.xlsx'
        if path.exists():
            grade_tables[area] = pd.read_excel(path)
    rows, meshes = calculate_surface_resources(grade_data, grade_tables, density_t_m3)
    vertices_rows, faces_rows = [], []
    for key, parts in meshes.items():
        for part_index, part in enumerate(parts):
            for index, point in enumerate(part['vertices']):
                vertices_rows.append(dict(orebody_key=key, part=part_index, vertex=index,
                                          x=point[0], y=point[1], z=point[2]))
            for index, face in enumerate(part['faces']):
                faces_rows.append(dict(orebody_key=key, part=part_index, face=index,
                                       first=int(face[0]), second=int(face[1]), third=int(face[2])))
    with pd.ExcelWriter(root / 'orebody_surface_resources.xlsx') as writer:
        rows.to_excel(writer, sheet_name='per_body', index=False)
        pd.DataFrame(vertices_rows).to_excel(writer, sheet_name='mesh_vertices', index=False)
        pd.DataFrame(faces_rows).to_excel(writer, sheet_name='mesh_faces', index=False)
        grade_data['intersections'].to_excel(writer, sheet_name='source_intersections', index=False)
        grade_data.get('polygon_qc', pd.DataFrame()).to_excel(writer, sheet_name='source_boundary_qc', index=False)
    rows.to_csv(root / 'orebody_surface_resources.csv', index=False, encoding='utf-8-sig')
    plot_surface_resources(rows, root / 'orebody_surface_resources.png')
    old_path = root / 'orebody_resource_summary.xlsx'
    comparison = []
    if old_path.exists():
        old = pd.read_excel(old_path)
        for item in old.itertuples():
            selection = rows.area.eq(item.area)
            rows.loc[selection, 'space_fraction'] = rows.loc[selection, 'volume_m3'] / item.study_volume_m3
            rows.loc[selection, 'xy_fraction'] = rows.loc[selection, 'footprint_area_m2'] / item.study_xy_area_m2
        rows.to_csv(root / 'orebody_surface_resources.csv', index=False, encoding='utf-8-sig')
        with pd.ExcelWriter(root / 'orebody_surface_resources.xlsx', mode='a', engine='openpyxl', if_sheet_exists='replace') as writer:
            rows.to_excel(writer, sheet_name='per_body', index=False)
        for item in old.itertuples():
            subset = rows[rows.area.eq(item.area) & rows.volume_m3.notna()]
            volume = float(subset.volume_m3.sum()) if len(subset) else np.nan
            comparison.append({'area': item.area, 'buffered_full_cell_volume_m3': item.orebody_volume_m3,
                               'supported_surface_volume_m3': volume,
                               'old_to_surface_ratio': item.orebody_volume_m3 / volume if volume > 0 else np.nan,
                               'supported_body_count': len(subset),
                               'unsupported_body_count': int((rows.area.eq(item.area) & rows.volume_m3.isna()).sum()),
                               'same_body_coverage': False,
                               'interpretation': 'different_geometric_domains_not_a_calibrated_correction_factor'})
        pd.DataFrame(comparison).to_excel(root / 'orebody_quantity_method_comparison.xlsx', index=False)
        plot_quantity_comparison(pd.DataFrame(comparison), root / 'orebody_quantity_method_comparison.png')
        from .visual.resource_summary import plot_resource_summary
        plot_resource_summary(old.to_dict('records'), root / 'orebody_resource_summary.png')
    manifest = {'density_t_m3': density_t_m3, 'volume_method': 'own_body_surface_integral_not_full_voxel',
                'geometry_source': 'Sheet2/3 boundaries plus Sheet10/11 top/bottom intervals',
                'grade_source': 'own_body_source_grade_separate_from_existing_predicted_grade_Excel',
                'source_and_predicted_grade_never_substituted_for_each_other': True,
                'not_economic_reserves': True,
                'body_count': len(rows), 'supported_body_count': int(rows.volume_m3.notna().sum()),
                'figures': ['orebody_surface_resources.png', 'orebody_quantity_method_comparison.png'],
                'tables': ['orebody_surface_resources.xlsx', 'orebody_quantity_method_comparison.xlsx']}
    (root / 'orebody_surface_resource_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return rows


def plot_surface_resources(rows, output):
    apply_acawlr_style()
    figure, axes = plt.subplots(2, 1, figsize=(15, 8), layout='constrained',
                                gridspec_kw={'height_ratios': [1.1, 1.]})
    valid = rows[rows.volume_m3.notna()]
    positions = np.arange(len(valid))
    axes[0].bar(positions, valid.volume_m3 / 1e6, color='#fdbb84', label='Surface volume')
    axes[0].set(xticks=positions, xticklabels=valid.orebody_key, ylabel='Volume (million m$^3$)',
                title='逐矿体算量：自身边界 + 上下界面厚度积分（不是 XYZ 外包框，也不是满体素）')
    second = axes[0].twinx()
    second.plot(positions, valid.source_mean_grade_pct, 'o-', color='#d94801', label='Own source grade')
    second.set_ylabel('Own-body volume-weighted source grade (%)')
    axes[0].legend(loc='upper left')
    second.legend(loc='upper right')
    axes[1].axis('off')
    columns = ['Body / support', 'X/Y/Z spans (m)', 'Mean thickness (m)', 'Ore (t)',
               'Source metal (t)', 'Predicted grade coverage']
    cells = []
    for item in rows.itertuples():
        supported = np.isfinite(item.volume_m3)
        cells.append([f'{item.orebody_key} / {item.status}',
                      (f'{item.x_span_m:.0f}/{item.y_span_m:.0f}/{item.z_span_m:.1f}' if supported else 'unavailable'),
                      f'{item.mean_thickness_m:.2f}' if supported else '-',
                      f'{item.ore_tonnage_t:,.0f}' if supported else '-',
                      f'{item.source_contained_metal_t:,.1f}' if supported else '-',
                      f'{item.predicted_grade_coverage_fraction:.1%}' if supported else '-'])
    table = axes[1].table(cellText=cells, colLabels=columns, loc='center', cellLoc='center',
                          colWidths=[.28, .20, .13, .13, .13, .13])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    density = float(rows.density_t_m3.iloc[0])
    figure.suptitle(f'矿体自身范围 × 自身品位 × 密度 {density:g} t/m$^3$；仅有可靠闭合边界的部分，不是可采储量', fontsize=13)
    figure.savefig(output, dpi=170, bbox_inches='tight')
    plt.close(figure)


def plot_quantity_comparison(frame, output):
    apply_acawlr_style()
    figure, axis = plt.subplots(figsize=(10, 6), layout='constrained')
    positions = np.arange(len(frame))
    axis.bar(positions - .18, frame.buffered_full_cell_volume_m3 / 1e6, .36,
             color='#fdd49e', label='旧：绘图缓冲带满体素（诊断量）')
    axis.bar(positions + .18, frame.supported_surface_volume_m3 / 1e6, .36,
             color='#d94801', label='新：已有边界支持的逐矿体界面积分')
    for position, item in zip(positions, frame.itertuples()):
        text = (f'旧/新 = {item.old_to_surface_ratio:.2f}\n覆盖范围不同，不是校正系数'
                if np.isfinite(item.old_to_surface_ratio) else '无可靠闭合边界，不报 0 储量')
        axis.annotate(text, (position, item.buffered_full_cell_volume_m3 / 1e6),
                      xytext=(0, 8), textcoords='offset points', ha='center', fontsize=9)
    axis.set(xticks=positions, xticklabels=[f'area{int(area)}' for area in frame.area],
             ylabel='Volume (million m$^3$)', title='算量口径对比：几何缓冲不能视作实矿厚度')
    axis.set_ylim(0, frame.buffered_full_cell_volume_m3.max() / 1e6 * 1.25)
    axis.legend()
    figure.savefig(output, dpi=170, bbox_inches='tight')
    plt.close(figure)
