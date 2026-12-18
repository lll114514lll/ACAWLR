"""Load geological projections from explicit, coordinate-aligned source data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_production_projection(directory, area=1):
    """Project the full production geometry, including predicted interwell cells."""
    from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
    from ACAWLR.voxel_output_contract import masked_max_projection, output_domains

    directory = Path(directory)
    workbook = directory / 'voxel_predictions.xlsx'
    domains_path = directory / 'production_interpretation_domains.npz'
    volume = load_area_volume_from_excel(area, workbook)
    metadata, probability = volume['voxel_meta'], volume['probability_raw']
    with np.load(domains_path, allow_pickle=False) as archive:
        for axis in ('x_coords', 'y_coords', 'z_coords'):
            saved, actual = archive[axis], np.asarray(metadata[axis])
            if saved.shape != actual.shape or not np.allclose(saved, actual, rtol=0, atol=1e-6):
                raise ValueError(f'Production domain {axis} does not match the prediction grid')
        geometry = np.asarray(archive['geometry'], dtype=bool)
        excluded = np.asarray(archive['excluded'], dtype=bool)
    if geometry.shape != probability.shape or excluded.shape != probability.shape:
        raise ValueError('Production domain mask shape does not match the prediction grid')
    support = np.asarray(metadata.get('inference_support_mask', np.zeros_like(geometry)), dtype=bool)
    if support.shape != probability.shape:
        raise ValueError('Production support mask shape does not match the prediction grid')
    prediction = output_domains(probability, metadata)['prediction']
    domain = geometry & prediction & ~excluded
    if not domain.any():
        raise ValueError('Production geometry has no finite prediction cells')
    values = masked_max_projection(probability, domain)
    finite = values[np.isfinite(values)]
    if (finite < 0).any() or (finite > 1).any():
        raise ValueError('Production probabilities must remain in the original 0..1 range')
    info = {
        'source': 'current_production_prediction_excel', 'method': 'masked_Z_max',
        'domain': 'geology', 'boundary_policy': 'production_geometry_prediction_domain',
        'domain_expression': 'geometry & finite_nonpadding_prediction & ~excluded',
        'clips_to_local_drillhole_support': False,
        'interwell_values': 'existing_production_predictions_not_filled_from_holes',
        'source_excel': str(workbook.resolve()),
        'source_sheet': f'area{int(area)}_voxel_predictions',
        'source_excel_sha256': hashlib.sha256(workbook.read_bytes()).hexdigest(),
        'domains_npz': str(domains_path.resolve()),
        'domains_npz_sha256': hashlib.sha256(domains_path.read_bytes()).hexdigest(),
        'grid_shape_zyx': list(probability.shape),
        'production_domain_voxels': int(domain.sum()),
        'local_support_domain_voxels': int((domain & support).sum()),
        'interwell_prediction_voxels': int((domain & ~support).sum()),
        'projected_pixels': int(np.isfinite(values).sum()),
        'uses_npz_probability': False, 'probability_threshold_applied': False,
        'extrapolation_or_hull_fill': False,
        'observation_conditioned_geometry': True,
        'comparison_role': 'descriptive_soft_evidence_not_independent_validation',
    }
    return values, metadata['x_coords'], metadata['y_coords'], info


def load_geology_projection(directory):
    directory = Path(directory)
    workbook = directory / 'geology_projection_values.xlsx'
    audit_path = directory / 'geology_product_audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    if audit.get('main_domain') != 'geology' or audit.get('projection') != 'masked_Z_max':
        raise ValueError('Uranium comparison requires the canonical geological Z maximum')
    frame = pd.read_excel(workbook, usecols=['x', 'y', 'geology_max_probability'])
    if not np.isfinite(frame[['x', 'y']].to_numpy(float)).all() or frame.duplicated(['x', 'y']).any():
        raise ValueError('Projection coordinates must be finite unique XY pairs')
    grid_x, grid_y = np.sort(frame.x.unique()), np.sort(frame.y.unique())
    if len(frame) != len(grid_x) * len(grid_y) or min(len(grid_x), len(grid_y)) < 2:
        raise ValueError('Projection Excel must contain the complete rectangular XY grid')
    values = frame.pivot(index='y', columns='x', values='geology_max_probability').reindex(
        index=grid_y, columns=grid_x).to_numpy(float)
    finite = values[np.isfinite(values)]
    if np.isinf(values).any() or (finite.size and ((finite < 0).any() or (finite > 1).any())):
        raise ValueError('Projection probabilities must remain in the original0..1 range')
    info = {'source': 'geology_projection_values_excel', 'method': 'masked_Z_max',
            'domain': 'geology', 'source_excel': audit.get('source_excel'),
            'source_sheet': audit.get('source_sheet'), 'projection_excel': str(workbook.resolve()),
            'projection_excel_sha256': hashlib.sha256(workbook.read_bytes()).hexdigest(),
            'geology_audit': str(audit_path.resolve()), 'boundary_band_m': audit.get('boundary_band_m'),
            'projected_pixels': int(np.isfinite(values).sum()), 'uses_npz_probability': False,
            'geometry_evidence': audit.get('geometry_evidence'),
            'projection_display': audit.get('projection_display'),
            'observation_conditioned_geometry': bool(audit.get('uses_targets', False)),
            'comparison_role': 'descriptive_soft_evidence_not_independent_validation'}
    return values, grid_x, grid_y, info
