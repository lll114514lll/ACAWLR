import math
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import apply_acawlr_style


def occupancy_threshold(probability, domain_mask, target_fraction):
    """Probability threshold whose body fills ``target_fraction`` of the domain."""
    if not 0 < target_fraction < 1:
        raise ValueError('target_fraction must be in (0, 1)')
    probability = np.asarray(probability, dtype=float)
    domain = np.asarray(domain_mask, dtype=bool) & np.isfinite(probability)
    if not domain.any():
        raise ValueError('empty resource domain')
    return float(np.quantile(probability[domain], 1.0 - float(target_fraction)))


def observed_thickness_fill(body, voxel_meta, intersections, area, neighbours=8):
    """Per-column fill fraction so each XY column holds the IDW observed ore thickness."""
    from scipy.spatial import cKDTree
    rows = intersections[(intersections['area_id'] == int(area)) &
                         (intersections['qc_status'].astype(str) == 'valid')]
    holes = rows.groupby('hole_id_norm').agg(x=('x', 'median'), y=('y', 'median'),
                                              t=('thickness_m', 'sum'))
    if holes.empty:
        raise ValueError('no observed ore intersections for thickness fill')
    xc, yc = np.asarray(voxel_meta['x_coords']), np.asarray(voxel_meta['y_coords'])
    yy, xx = np.meshgrid(yc[:body.shape[1]], xc[:body.shape[2]], indexing='ij')
    k = min(int(neighbours), len(holes))
    distance, index = cKDTree(holes[['x', 'y']].to_numpy(float)).query(
        np.column_stack([xx.ravel(), yy.ravel()]), k=k)
    distance = np.asarray(distance, dtype=float).reshape(-1, k)
    index = np.asarray(index).reshape(-1, k)
    weight = 1. / np.maximum(distance, 1.) ** 2
    thickness = ((weight * holes['t'].to_numpy()[index]).sum(1) / weight.sum(1)).reshape(xx.shape)
    body_height = body.sum(axis=0) * float(np.asarray(voxel_meta['spacing'])[2])
    return np.where(body_height > 0, np.minimum(1., thickness / np.maximum(body_height, 1e-9)), 0.)


def calculate_resource_summary(probability, voxel_meta, geology_mask, grade=None,
                               area=1, threshold=.6, density_t_m3=None, fill_fraction=None):
    probability = np.asarray(probability, dtype=float)
    geology = np.asarray(geology_mask, dtype=bool)
    if probability.ndim != 3 or geology.shape != probability.shape:
        raise ValueError('matching 3D probability and geology required')
    spacing = np.asarray(voxel_meta['spacing'], dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('positive XYZ spacing required')
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('threshold must be in [0,1]')
    if density_t_m3 is not None and (not math.isfinite(density_t_m3) or density_t_m3 <= 0):
        raise ValueError('density must be positive finite t/m3')
    domain = np.isfinite(probability)
    if voxel_meta.get('inference_domain_mask') is not None:
        domain &= np.asarray(voxel_meta['inference_domain_mask'], dtype=bool)
    if voxel_meta.get('padding_mask') is not None:
        domain &= ~np.asarray(voxel_meta['padding_mask'], dtype=bool)
    body = domain & geology & (probability >= threshold)
    cell_volume = float(np.prod(spacing))
    fill = np.ones(body.shape[1:]) if fill_fraction is None else np.asarray(fill_fraction, dtype=float)
    if fill.shape != body.shape[1:]:
        raise ValueError('fill_fraction must be one value per XY column')
    cell_fill = np.broadcast_to(fill[None], body.shape)
    volume = float(cell_fill[body].sum() * cell_volume)
    domain_volume = float(domain.sum() * cell_volume)
    resource_domain = domain & geology
    resource_volume = float(resource_domain.sum() * cell_volume)
    footprint = body.any(axis=0)
    domain_xy = domain.any(axis=0)
    cell_area = float(spacing[0] * spacing[1])
    row = {
        'area': int(area), 'threshold': float(threshold), 'body_voxels': int(body.sum()),
        'orebody_volume_m3': volume, 'study_volume_m3': domain_volume,
        'space_fraction': volume / domain_volume if domain_volume else np.nan,
        'resource_domain_voxels': int(resource_domain.sum()),
        'resource_domain_volume_m3': resource_volume,
        'resource_domain_fraction': volume / resource_volume if resource_volume else np.nan,
        'footprint_area_m2': float(footprint.sum() * cell_area),
        'study_xy_area_m2': float(domain_xy.sum() * cell_area),
        'xy_fraction': float(footprint.sum() / domain_xy.sum()) if domain_xy.any() else np.nan,
        'density_t_m3': density_t_m3,
        'ore_tonnage_t': volume * density_t_m3 if density_t_m3 is not None else np.nan,
        'ore_tonnage_per_unit_density': volume,
        'quantity_role': 'model_geometric_estimate_not_economic_reserve',
        'grade_unit': 'percent_as_reported_no_U_U3O8_conversion',
        'denominator': 'finite_nonpadding_inference_domain_not_geology_bbox',
        'body_space_fraction': float(body.sum() * cell_volume / domain_volume) if domain_volume else np.nan,
        'resource_domain_fraction_basis': 'body_volume_over_supplied_geometry_in_inference_domain',
        'volume_basis': ('full_voxel' if fill_fraction is None
                         else 'observed_thickness_idw_fill_per_column'),
        'mask_provenance': {
            'shape_zyx': list(body.shape),
            'inference_domain_cells': int(domain.sum()),
            'geology_in_domain_cells': int((domain & geology).sum()),
            'body_mask_sha256': hashlib.sha256(np.packbits(body).tobytes()).hexdigest(),
            'formula': 'finite & inference_domain & ~padding & supplied_geometry & (p >= threshold)',
        },
    }
    indices = np.argwhere(body)
    for axis, index_axis in zip('xyz', (2, 1, 0)):
        if len(indices):
            centers = np.asarray(voxel_meta[f'{axis}_coords'])[indices[:, index_axis]]
            half = spacing['xyz'.index(axis)] / 2
            low, high = float(centers.min() - half), float(centers.max() + half)
        else:
            low = high = np.nan
        row.update({f'{axis}_min': low, f'{axis}_max': high, f'{axis}_span_m': high - low})
    grade_values = np.full(probability.shape, np.nan) if grade is None else np.asarray(grade, dtype=float)
    if grade_values.shape != body.shape:
        raise ValueError('grade and body shape mismatch')
    graded = body & np.isfinite(grade_values) & (grade_values >= 0)
    graded_volume = float(cell_fill[graded].sum() * cell_volume)
    metal_coefficient = float((grade_values[graded] / 100. * cell_fill[graded] * cell_volume).sum())
    row.update(grade_covered_volume_m3=graded_volume,
               grade_coverage_fraction=graded_volume / volume if volume else np.nan,
               mean_grade_pct=(metal_coefficient * 100. / graded_volume
                               if graded_volume > 0 else np.nan),
               contained_metal_per_unit_density=metal_coefficient if graded.any() else np.nan,
               contained_metal_t=(metal_coefficient * density_t_m3
                                  if graded.any() and density_t_m3 is not None else np.nan),
               quantity_status=('density_missing' if density_t_m3 is None else
                                'complete_model_estimate' if graded.sum() == body.sum() and body.any()
                                else 'partial_grade_coverage'))
    if density_t_m3 is not None:
        row = apply_resource_density(row, density_t_m3)
    return row, body


def plot_resource_summary(rows, output):
    apply_acawlr_style()
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError('no resource rows')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    n_areas = len(frame)
    figure, axes = plt.subplots(2, n_areas, figsize=(7 * n_areas, 12), squeeze=False)

    for col_idx, row in enumerate(frame.to_dict('records')):
        # 上方：文本摘要
        text_ax = axes[0, col_idx]
        text_ax.axis('off')
        text_ax.set_title(f'研究区 {row["area"]} | P ≥ {row["threshold"]:.2f}', fontsize=15)
        number = lambda value: '待数据' if pd.isna(value) else f'{value:,.2f}'
        grade_text = ('不可用（品位样本不足）' if pd.isna(row['mean_grade_pct'])
                      else f'{row["mean_grade_pct"]:.6f} %')
        partial = pd.notna(row['grade_coverage_fraction']) and 0 < row['grade_coverage_fraction'] < 1
        lines = [
            f'X：{number(row["x_min"])} ～ {number(row["x_max"])} m',
            f'跨度：{number(row["x_span_m"])} m',
            f'Y：{number(row["y_min"])} ～ {number(row["y_max"])} m',
            f'跨度：{number(row["y_span_m"])} m',
            f'Z：{number(row["z_min"])} ～ {number(row["z_max"])} m（标高）',
            f'跨度：{number(row["z_span_m"])} m',
            '', f'缓冲域满单元体积：{number(row["orebody_volume_m3"])} m$^3$',
            f'三维空间占比：{100*row["space_fraction"]:.2f}%',
            f'二维投影面积：{number(row["footprint_area_m2"])} m$^2$',
            f'二维平面占比：{100*row["xy_fraction"]:.2f}%',
            f'{"已覆盖部分平均品位" if partial else "预测平均品位"}：{grade_text}',
            f'品位覆盖矿体：{100*row["grade_coverage_fraction"]:.1f}%',
        ]
        if 'resource_domain_fraction' in row:
            lines.insert(6, '资源候选域内占比：{:.2%}'.format(row['resource_domain_fraction']))
        if pd.isna(row['density_t_m3']):
            lines += ['', '未提供体积密度 ρ（t/m$^3$），吨位待定：',
                      f'矿石量 = {number(row["orebody_volume_m3"])} × ρ t',
                      (f'含金属量 = {number(row["contained_metal_per_unit_density"])} × ρ t'
                       if not pd.isna(row['contained_metal_per_unit_density'])
                       else '含金属量：不可用（品位样本不足）')]
        else:
            lines += ['', f'密度：{number(row["density_t_m3"])} t/m$^3$',
                      f'满单元假设量（仅诊断）：{number(row["ore_tonnage_t"])} t',
                      (f'{"已覆盖部分品位乘积" if partial else "满单元品位乘积（仅诊断）"}：{number(row["contained_metal_t"])} t'
                       if not pd.isna(row['contained_metal_t'])
                       else '含金属量：不可用（品位样本不足）')]
        text_ax.text(.02, .98, '\n'.join(lines), transform=text_ax.transAxes, va='top', fontsize=11,
                  linespacing=1.55, bbox={'facecolor': '#fff7e8', 'edgecolor': '#e9c49a', 'pad': 12})

        # 下方：金属量柱状图
        bar_ax = axes[1, col_idx]
        if not pd.isna(row.get('contained_metal_t')):
            metal_t = row['contained_metal_t']
            bars = bar_ax.bar([0], [metal_t], width=0.5, color='#d97706', edgecolor='#92400e', linewidth=2)
            bar_ax.set_xlim(-0.5, 0.5)
            bar_ax.set_ylim(0, metal_t * 1.2)
            bar_ax.set_xticks([])
            bar_ax.set_ylabel('含金属量 (t)', fontsize=12, fontweight='bold')
            bar_ax.text(0, metal_t * 1.05, f'{metal_t:,.0f} t', ha='center', va='bottom',
                       fontsize=14, fontweight='bold', color='#92400e')
            bar_ax.spines['top'].set_visible(False)
            bar_ax.spines['right'].set_visible(False)
            bar_ax.grid(axis='y', alpha=0.3, linestyle='--')
            bar_ax.set_title('已覆盖部分金属量（全域待补品位）' if partial else '金属量计算结果', fontsize=13, pad=10)
        else:
            bar_ax.text(0.5, 0.5, '品位样本不足\n无法计算金属量', ha='center', va='center',
                       transform=bar_ax.transAxes, fontsize=12, color='#6b7280',
                       bbox={'facecolor': '#f3f4f6', 'edgecolor': '#d1d5db', 'pad': 15})
            bar_ax.set_xticks([])
            bar_ax.set_yticks([])
            bar_ax.spines['top'].set_visible(False)
            bar_ax.spines['right'].set_visible(False)
            bar_ax.spines['bottom'].set_visible(False)
            bar_ax.spines['left'].set_visible(False)
    figure.suptitle('旧口径：地质缓冲域满体素诊断量（不是实矿体积，不作储量）', fontsize=17, y=.99)
    figure.text(.5, .015, '保留用于口径对比；不能把缓冲层、连接走廊或整条矿化记录全部当作实矿。\n逐矿体界面算量见 orebody_surface_resources.png。',
                ha='center', fontsize=10)
    figure.subplots_adjust(top=.90, bottom=.11, wspace=.16)
    figure.savefig(output, dpi=170, bbox_inches='tight')
    plt.close(figure)
    return output


def apply_resource_density(row, density_t_m3):
    if not math.isfinite(density_t_m3) or density_t_m3 <= 0:
        raise ValueError('density must be positive finite t/m3')
    result = dict(row)
    result['density_t_m3'] = float(density_t_m3)
    result['ore_tonnage_t'] = result['orebody_volume_m3'] * density_t_m3
    result['contained_metal_t'] = result['contained_metal_per_unit_density'] * density_t_m3
    coverage = result['grade_coverage_fraction']
    result['quantity_status'] = ('complete_model_estimate' if coverage == 1.
                                 else 'grade_unavailable' if pd.isna(coverage) or coverage == 0.
                                 else 'partial_grade_coverage')
    return result
