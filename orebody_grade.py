"""Per-observed-orebody geometry and grade products.

This module intentionally separates an observed orebody interpretation from the
ASPNN probability field.  Every operation is keyed by ``(area_id, orebody_id)``
and refuses to extrapolate past an explicit support limit.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .orebody_continuity import (
    _adaptive_triangle_edge_limit,
    _collapse_hole_intersections,
    observed_orebody_key,
)


OREBODY_GRADE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class GradeModelConfig:
    """Auditable physical settings for the sparse per-orebody estimator."""

    xy_bandwidth_m: float = 250.0
    z_bandwidth_m: float = 45.0
    power: float = 2.0
    n_neighbors: int = 8
    max_scaled_distance: float = 3.0

    def __post_init__(self):
        values = (self.xy_bandwidth_m, self.z_bandwidth_m, self.power,
                  self.max_scaled_distance)
        if not np.isfinite(values).all() or any(value <= 0 for value in values):
            raise ValueError("grade model scales and power must be positive finite")
        if int(self.n_neighbors) < 1:
            raise ValueError("n_neighbors must be at least one")


def _valid_intersections(grade_data, area_id, orebody_id):
    intersections = (grade_data or {}).get('intersections')
    if intersections is None or len(intersections) == 0:
        return pd.DataFrame()
    required = {'area_id', 'orebody_id', 'hole_id_norm', 'x', 'y',
                'top_z_m', 'bottom_z_m', 'grade_pct', 'qc_status'}
    missing = sorted(required - set(intersections.columns))
    if missing:
        raise ValueError(f'grade intersections missing columns: {missing}')
    result = intersections[
        intersections['qc_status'].astype(str).eq('valid') &
        pd.to_numeric(intersections['area_id'], errors='coerce').eq(int(area_id)) &
        pd.to_numeric(intersections['orebody_id'], errors='coerce').eq(int(orebody_id))
    ].copy()
    numeric = ['x', 'y', 'top_z_m', 'bottom_z_m', 'grade_pct']
    for column in numeric:
        result[column] = pd.to_numeric(result[column], errors='coerce')
    return result.dropna(subset=numeric)


def _hole_grade_samples(intersections):
    """Collapse repeated intervals within a hole without mixing orebody IDs."""
    if intersections is None or intersections.empty:
        return np.empty((0, 3)), np.empty(0), []
    rows = []
    for hole_id, group in intersections.groupby('hole_id_norm', sort=True):
        rows.append({
            'hole_id_norm': str(hole_id),
            'x': float(group['x'].median()),
            'y': float(group['y'].median()),
            'z': float(((group['top_z_m'] + group['bottom_z_m']) / 2).median()),
            'grade_pct': float(group['grade_pct'].mean()),
        })
    frame = pd.DataFrame(rows)
    return frame[['x', 'y', 'z']].to_numpy(float), frame['grade_pct'].to_numpy(float), frame['hole_id_norm'].tolist()


def _idw_predict(sample_points, sample_values, query_points, config):
    """Anisotropic IDW with support distance, weighted variance and mask."""
    samples = np.asarray(sample_points, dtype=float)
    values = np.asarray(sample_values, dtype=float).reshape(-1)
    queries = np.asarray(query_points, dtype=float)
    if queries.ndim == 1:
        queries = queries.reshape(1, -1)
    if samples.ndim != 2 or samples.shape[1] != 3 or len(samples) != len(values):
        raise ValueError('sample points/values must be finite Nx3/N arrays')
    if len(samples) == 0:
        shape = (len(queries),)
        return {
            'grade_estimate': np.full(shape, np.nan),
            'grade_std': np.full(shape, np.nan),
            'support_distance_m': np.full(shape, np.inf),
            'supported': np.zeros(shape, dtype=bool),
            'n_neighbors': np.zeros(shape, dtype=np.int16),
        }
    finite = np.isfinite(samples).all(axis=1) & np.isfinite(values)
    samples, values = samples[finite], values[finite]
    if len(samples) == 0:
        return _idw_predict(np.empty((0, 3)), np.empty(0), queries, config)
    scale = np.array([config.xy_bandwidth_m, config.xy_bandwidth_m,
                      config.z_bandwidth_m], dtype=float)
    distances_scaled = np.sqrt(
        (((queries[:, None, :] - samples[None, :, :]) / scale) ** 2).sum(axis=2))
    physical = np.sqrt(((queries[:, None, :] - samples[None, :, :]) ** 2).sum(axis=2))
    k = min(int(config.n_neighbors), len(samples))
    order = np.argpartition(distances_scaled, kth=k - 1, axis=1)[:, :k]
    local_d = np.take_along_axis(distances_scaled, order, axis=1)
    sorted_order = np.argsort(local_d, axis=1)
    order = np.take_along_axis(order, sorted_order, axis=1)
    local_d = np.take_along_axis(distances_scaled, order, axis=1)
    local_values = values[order]
    nearest_physical = physical[np.arange(len(queries)), order[:, 0]]
    supported = np.isfinite(local_d[:, 0]) & (
        local_d[:, 0] <= float(config.max_scaled_distance))
    exact = local_d <= 1e-12
    weights = 1.0 / np.maximum(local_d, 1e-12) ** float(config.power)
    weights = np.where(exact, 0.0, weights)
    exact_rows = exact.any(axis=1)
    if exact_rows.any():
        first_exact = np.argmax(exact, axis=1)
        weights[exact_rows] = 0.0
        weights[exact_rows, first_exact[exact_rows]] = 1.0
    weight_sum = weights.sum(axis=1)
    prediction = np.divide(
        (weights * local_values).sum(axis=1), weight_sum,
        out=np.full(len(queries), np.nan), where=weight_sum > 0)
    variance = np.divide(
        (weights * (local_values - prediction[:, None]) ** 2).sum(axis=1),
        weight_sum, out=np.full(len(queries), np.nan), where=weight_sum > 0)
    prediction[~supported] = np.nan
    variance[~supported] = np.nan
    return {
        'grade_estimate': prediction,
        'grade_std': np.sqrt(np.maximum(variance, 0.0)),
        'support_distance_m': np.where(supported, nearest_physical, np.inf),
        'supported': supported,
        'n_neighbors': np.sum(weights > 0, axis=1).astype(np.int16),
    }


def leave_one_hole_out_grade_cv(intersections, config=None):
    """Evaluate the grade estimator by leaving complete holes out."""
    config = config or GradeModelConfig()
    if intersections is None or intersections.empty:
        return {'supported': False, 'reason': 'no_valid_intersections',
                'metrics': {}, 'predictions': pd.DataFrame()}
    intersections = intersections.copy()
    if 'qc_status' in intersections.columns:
        intersections = intersections[intersections['qc_status'].astype(str).eq('valid')]
    numeric = ['x', 'y', 'top_z_m', 'bottom_z_m', 'grade_pct']
    for column in numeric:
        if column not in intersections.columns:
            return {'supported': False, 'reason': f'missing_{column}',
                    'metrics': {}, 'predictions': pd.DataFrame()}
        intersections[column] = pd.to_numeric(intersections[column], errors='coerce')
    intersections = intersections.dropna(subset=numeric)
    if intersections.empty:
        return {'supported': False, 'reason': 'no_valid_intersections',
                'metrics': {}, 'predictions': pd.DataFrame()}
    groups = sorted(intersections['hole_id_norm'].astype(str).unique())
    if len(groups) < 3:
        return {'supported': False, 'reason': 'fewer_than_three_grade_holes',
                'metrics': {}, 'predictions': pd.DataFrame()}
    rows = []
    for held_out in groups:
        train = intersections[intersections['hole_id_norm'].astype(str) != held_out]
        test = intersections[intersections['hole_id_norm'].astype(str) == held_out]
        train_points, train_values, _ = _hole_grade_samples(train)
        query = np.column_stack([
            test['x'].to_numpy(float), test['y'].to_numpy(float),
            ((test['top_z_m'] + test['bottom_z_m']) / 2).to_numpy(float)])
        predicted = _idw_predict(train_points, train_values, query, config)
        for source_index, (observed, estimate, std, distance, supported) in enumerate(zip(
                test['grade_pct'], predicted['grade_estimate'],
                predicted['grade_std'], predicted['support_distance_m'],
                predicted['supported'])):
            rows.append({
                'hole_id_norm': held_out,
                'source_row': test.iloc[source_index].get('source_row'),
                'observed_grade_pct': float(observed),
                'predicted_grade_pct': estimate,
                'predicted_grade_std_pct': std,
                'support_distance_m': distance,
                'supported': bool(supported),
            })
    predictions = pd.DataFrame(rows)
    valid = predictions['supported'] & predictions['predicted_grade_pct'].notna()
    if not valid.any():
        return {'supported': False, 'reason': 'no_supported_holdout_predictions',
                'metrics': {'n_predictions': int(len(predictions))},
                'predictions': predictions}
    error = (predictions.loc[valid, 'predicted_grade_pct'] -
             predictions.loc[valid, 'observed_grade_pct']).to_numpy(float)
    metrics = {
        'n_holes': int(len(groups)),
        'n_predictions': int(len(predictions)),
        'n_supported_predictions': int(valid.sum()),
        'coverage': float(valid.mean()),
        'mae_pct': float(np.abs(error).mean()),
        'rmse_pct': float(np.sqrt(np.mean(error ** 2))),
        'bias_pct': float(error.mean()),
    }
    return {'supported': True, 'reason': None, 'metrics': metrics,
            'predictions': predictions}


def _polygon_records(grade_data, area_id, orebody_id):
    polygons = [p for p in (grade_data or {}).get('polygons', [])
                if int(p.get('area_id', -1)) == int(area_id) and
                int(p.get('orebody_id', -1)) == int(orebody_id)]
    if not polygons:
        return [], 'no_complete_authoritative_polygon'
    return polygons, None


def _find_polygon_interior_point(ring):
    """Find a deterministic interior point for convex or mildly concave rings."""
    from matplotlib.path import Path as MplPath
    ring = np.asarray(ring, dtype=float)
    path = MplPath(np.vstack([ring, ring[0]]), closed=True)
    candidate = ring.mean(axis=0)
    if path.contains_point(candidate, radius=1e-9):
        return candidate
    x_min, y_min = ring.min(axis=0)
    x_max, y_max = ring.max(axis=0)
    grid_x = np.linspace(x_min, x_max, 31)
    grid_y = np.linspace(y_min, y_max, 31)
    gx, gy = np.meshgrid(grid_x, grid_y)
    candidates = np.column_stack([gx.ravel(), gy.ravel()])
    inside = path.contains_points(candidates, radius=1e-9)
    if not inside.any():
        return None
    inside_points = candidates[inside]
    return inside_points[np.argmin(
        np.square(inside_points - candidate).sum(axis=1))]


def _interpolate_surface(hole_xy, hole_z, query_xy):
    points = np.asarray(hole_xy, dtype=float)
    values = np.asarray(hole_z, dtype=float)
    query = np.asarray(query_xy, dtype=float)
    distances = np.sqrt(((query[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))
    exact = distances <= 1e-9
    weights = 1.0 / np.maximum(distances, 1e-9) ** 2
    estimate = (weights * values).sum(axis=1) / weights.sum(axis=1)
    if exact.any():
        estimate[np.any(exact, axis=1)] = values[np.argmax(exact, axis=1)[np.any(exact, axis=1)]]
    return estimate, distances.min(axis=1)


def _mesh_edge_statistics(vertices, faces):
    """Return physical lengths for every unique edge in a triangular mesh."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        return {'n_edges': 0, 'max_edge_m': np.nan, 'edge_lengths_m': np.empty(0)}
    edge_pairs = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]],
                            faces[:, [2, 0]]))
    edge_pairs = np.unique(np.sort(edge_pairs, axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edge_pairs[:, 0]] -
                             vertices[edge_pairs[:, 1]], axis=1)
    lengths_xy = np.linalg.norm(
        vertices[edge_pairs[:, 0], :2] - vertices[edge_pairs[:, 1], :2], axis=1)
    return {
        'n_edges': int(len(lengths)),
        'max_edge_m': float(np.max(lengths)) if len(lengths) else np.nan,
        'max_edge_xy_m': (float(np.max(lengths_xy)) if len(lengths_xy)
                          else np.nan),
        'edge_lengths_m': lengths,
        'edge_lengths_xy_m': lengths_xy,
    }


def build_closed_orebody_mesh(grade_data, area_id, orebody_id, *, min_holes=3,
                              max_triangle_edge_m=None):
    """Build a closed top/bottom/side mesh for one observed orebody ID."""
    intersections = _valid_intersections(grade_data, area_id, orebody_id)
    holes, ambiguous = _collapse_hole_intersections(intersections)
    key = observed_orebody_key(area_id, orebody_id)
    if max_triangle_edge_m is not None:
        max_triangle_edge_m = float(max_triangle_edge_m)
        if not np.isfinite(max_triangle_edge_m) or max_triangle_edge_m <= 0:
            raise ValueError('max_triangle_edge_m must be positive and finite')
    base = {
        'schema_version': OREBODY_GRADE_SCHEMA_VERSION,
        'entity_namespace': 'observed_orebody_grade',
        'observed_orebody_key': key,
        'area_id': int(area_id), 'orebody_id': int(orebody_id),
        'interpretation_only': True, 'model_prediction_continuity': False,
        'n_holes': int(len(holes)), 'ambiguous_holes': ';'.join(ambiguous),
    }
    if ambiguous:
        return {**base, 'status': 'unsupported_ambiguous_holes',
                'vertices': np.empty((0, 3)), 'faces': np.empty((0, 3), dtype=np.int32),
                'top_faces': np.empty((0, 3), dtype=np.int32),
                'bottom_faces': np.empty((0, 3), dtype=np.int32),
                'side_faces': np.empty((0, 3), dtype=np.int32)}
    if len(holes) < int(min_holes):
        return {**base, 'status': 'unsupported_insufficient_holes',
                'vertices': np.empty((0, 3)), 'faces': np.empty((0, 3), dtype=np.int32),
                'top_faces': np.empty((0, 3), dtype=np.int32),
                'bottom_faces': np.empty((0, 3), dtype=np.int32),
                'side_faces': np.empty((0, 3), dtype=np.int32)}
    hole_xy = holes[['x', 'y']].to_numpy(float)
    rank = np.linalg.matrix_rank(hole_xy - hole_xy.mean(axis=0))
    if rank < 2:
        return {**base, 'status': 'unsupported_collinear_holes',
                'vertices': np.empty((0, 3)), 'faces': np.empty((0, 3), dtype=np.int32),
                'top_faces': np.empty((0, 3), dtype=np.int32),
                'bottom_faces': np.empty((0, 3), dtype=np.int32),
                'side_faces': np.empty((0, 3), dtype=np.int32)}
    polygons, reason = _polygon_records(grade_data, area_id, orebody_id)
    polygon_qc = (grade_data or {}).get('polygon_qc')
    qc_records = (polygon_qc.to_dict('records') if hasattr(polygon_qc, 'to_dict')
                  else list(polygon_qc or []))
    partial_boundary = any(
        int(row.get('area_id', -1)) == int(area_id) and
        int(row.get('orebody_id', -1)) == int(orebody_id)
        for row in qc_records)
    if reason:
        return {**base, 'status': f'unsupported_{reason}',
                'vertices': np.empty((0, 3)), 'faces': np.empty((0, 3), dtype=np.int32),
                'top_faces': np.empty((0, 3), dtype=np.int32),
                'bottom_faces': np.empty((0, 3), dtype=np.int32),
                'side_faces': np.empty((0, 3), dtype=np.int32)}

    top_values = holes['top_z_m'].to_numpy(float)
    bottom_values = holes['bottom_z_m'].to_numpy(float)
    records = []
    for polygon_index, polygon in enumerate(polygons):
        ring = np.asarray(polygon['vertices'], dtype=float)
        if ring.ndim != 2 or len(ring) < 3 or not np.isfinite(ring).all():
            continue
        if np.allclose(ring[0], ring[-1], rtol=0, atol=1e-7):
            ring = ring[:-1]
        if len(ring) < 3:
            continue
        try:
            adaptive = _adaptive_triangle_edge_limit(hole_xy, ring)
        except Exception as support_exc:
            records.append({**base, 'polygon_index': polygon_index,
                            'status': 'unsupported_insufficient_edge_statistics',
                            'support_error': str(support_exc),
                            'vertices': np.empty((0, 3)),
                            'faces': np.empty((0, 3), dtype=np.int32)})
            continue
        edge_limit = (max_triangle_edge_m if max_triangle_edge_m is not None
                      else float((adaptive or {}).get('max_triangle_edge_m', np.nan)))
        if not np.isfinite(edge_limit) or edge_limit <= 0:
            records.append({**base, 'polygon_index': polygon_index,
                            'status': 'unsupported_insufficient_edge_statistics',
                            'max_triangle_edge_m': edge_limit,
                            'vertices': np.empty((0, 3)),
                            'faces': np.empty((0, 3), dtype=np.int32)})
            continue
        centroid = _find_polygon_interior_point(ring)
        if centroid is None:
            records.append({**base, 'polygon_index': polygon_index,
                            'status': 'unsupported_invalid_polygon',
                            'vertices': np.empty((0, 3)),
                            'faces': np.empty((0, 3), dtype=np.int32)})
            continue
        ring_nearest = np.sqrt(((ring[:, None, :] - hole_xy[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        center_nearest = float(np.sqrt(((centroid[None, :] - hole_xy) ** 2).sum(axis=1)).min())
        if (float(ring_nearest.max()) > edge_limit or
                center_nearest > edge_limit):
            records.append({**base, 'polygon_index': polygon_index,
                            'status': 'unsupported_boundary_outside_hole_support',
                            'max_triangle_edge_m': edge_limit,
                            'boundary_nearest_hole_distance_m': float(ring_nearest.max()),
                            'centroid_nearest_hole_distance_m': center_nearest,
                            'vertices': np.empty((0, 3)),
                            'faces': np.empty((0, 3), dtype=np.int32)})
            continue
        from .surface_triangulation import triangulate_ring
        try:
            top_xy, top_faces = triangulate_ring(ring, np.vstack([centroid, hole_xy]),
                                                 max_edge_m=edge_limit)
        except ValueError as exc:
            records.append({**base, 'polygon_index': polygon_index,
                            'status': ('unsupported_triangle_edge_exceeds_limit'
                                       if str(exc) == 'boundary_edge_exceeds_limit'
                                       else 'unsupported_invalid_polygon'), 'error': str(exc),
                            'vertices': np.empty((0, 3)),
                            'faces': np.empty((0, 3), dtype=np.int32)})
            continue
        top_z, _ = _interpolate_surface(hole_xy, top_values, top_xy)
        bottom_z, _ = _interpolate_surface(hole_xy, bottom_values, top_xy)
        top_vertices = np.column_stack([top_xy, top_z])
        bottom_vertices = np.column_stack([top_xy, bottom_z])
        vertices = np.vstack([top_vertices, bottom_vertices])
        n = len(top_xy)
        bottom_faces = top_faces[:, ::-1] + n
        side_faces = np.asarray([
            (index, (index + 1) % len(ring), (index + 1) % len(ring) + n)
            for index in range(len(ring))
        ] + [
            (index, (index + 1) % len(ring) + n, index + n)
            for index in range(len(ring))], dtype=np.int32)
        faces = np.vstack([top_faces, bottom_faces, side_faces])
        edge_stats = _mesh_edge_statistics(vertices, faces)
        if edge_stats['max_edge_xy_m'] > edge_limit * (1.0 + 1e-9):
            records.append({
                **base, 'polygon_index': polygon_index,
                'status': 'unsupported_triangle_edge_exceeds_limit',
                'max_triangle_edge_m': edge_limit,
                'max_mesh_edge_m': edge_stats['max_edge_m'],
                'max_mesh_edge_xy_m': edge_stats['max_edge_xy_m'],
                'n_mesh_edges': edge_stats['n_edges'],
                'n_exceeding_edges': int(np.sum(
                    edge_stats['edge_lengths_xy_m'] > edge_limit * (1.0 + 1e-9))),
                'boundary_nearest_hole_distance_m': float(ring_nearest.max()),
                'centroid_nearest_hole_distance_m': center_nearest,
                'vertices': np.empty((0, 3)),
                'faces': np.empty((0, 3), dtype=np.int32),
            })
            continue
        records.append({
            **base, 'polygon_index': polygon_index, 'status': 'ok',
            'vertices': vertices,
            'polygon_ring': ring,
            'triangulation': 'boundary_preserving_ear_clipping_with_interior_hole_controls',
            'faces': faces,
            'top_faces': top_faces, 'bottom_faces': bottom_faces,
            'side_faces': side_faces,
            'source_hole_id': np.asarray(
                ['interpolated_boundary'] * len(ring) + ['interior_control'] * (n - len(ring)) +
                ['interpolated_boundary'] * len(ring) + ['interior_control'] * (n - len(ring)), dtype=object),
            'source_depth_kind': np.asarray(
                ['interpolated_boundary_top'] * len(ring) + ['interior_control_top'] * (n - len(ring)) +
                ['interpolated_boundary_bottom'] * len(ring) + ['interior_control_bottom'] * (n - len(ring)), dtype=object),
            'top_vertex_count': int(n), 'n_triangles': int(len(top_faces)),
            'polygon_source': polygon.get('block_id'),
            'max_triangle_edge_m': edge_limit,
            'max_mesh_edge_m': edge_stats['max_edge_m'],
            'n_mesh_edges': edge_stats['n_edges'],
            'adaptive_edge_statistics': adaptive,
            'boundary_nearest_hole_distance_m': float(ring_nearest.max()),
        })
    ok = [record for record in records if record.get('status') == 'ok']
    rejected = [record for record in records if record.get('status') != 'ok']
    if not ok:
        return {**base, 'status': 'unsupported_no_valid_polygon_mesh',
                'parts': records, 'vertices': np.empty((0, 3)),
                'faces': np.empty((0, 3), dtype=np.int32)}

    vertex_parts, face_parts = [], []
    top_parts, bottom_parts, side_parts = [], [], []
    source_hole_parts, source_kind_parts = [], []
    offset = 0
    for part in ok:
        vertex_parts.append(np.asarray(part['vertices'], dtype=float))
        face_parts.append(np.asarray(part['faces'], dtype=np.int32) + offset)
        top_parts.append(np.asarray(part['top_faces'], dtype=np.int32) + offset)
        bottom_parts.append(np.asarray(part['bottom_faces'], dtype=np.int32) + offset)
        side_parts.append(np.asarray(part['side_faces'], dtype=np.int32) + offset)
        source_hole_parts.append(np.asarray(part.get('source_hole_id', []), dtype=object))
        source_kind_parts.append(np.asarray(part.get('source_depth_kind', []), dtype=object))
        offset += len(part['vertices'])
    vertices = np.vstack(vertex_parts)
    faces = np.vstack(face_parts)
    top_faces = np.vstack(top_parts) if top_parts else np.empty((0, 3), dtype=np.int32)
    bottom_faces = (np.vstack(bottom_parts)
                    if bottom_parts else np.empty((0, 3), dtype=np.int32))
    side_faces = (np.vstack(side_parts)
                  if side_parts else np.empty((0, 3), dtype=np.int32))
    mesh_partial = bool(partial_boundary or rejected)
    boundary_status = (
        'partial_authoritative_boundary' if partial_boundary else
        'partial_mesh_support' if rejected else 'complete')
    return {
        **base, 'status': 'partial' if mesh_partial else 'ok',
        'boundary_status': boundary_status,
        'parts': ok, 'rejected_parts': rejected,
        'vertices': vertices, 'faces': faces,
        'top_faces': top_faces, 'bottom_faces': bottom_faces, 'side_faces': side_faces,
        'source_hole_id': np.concatenate(source_hole_parts) if source_hole_parts else np.empty(0, dtype=object),
        'source_depth_kind': np.concatenate(source_kind_parts) if source_kind_parts else np.empty(0, dtype=object),
        'top_vertex_count': int(sum(part['top_vertex_count'] for part in ok)),
        'n_triangles': int(len(top_faces)),
    }


def build_orebody_grade_product(grade_data, area_id=1, orebody_id=2, *,
                                config=None, grid_spacing=(50.0, 50.0, 5.0),
                                min_holes=3):
    """Return closed geometry, per-orebody grade field and validation metrics."""
    config = config or GradeModelConfig()
    intersections = _valid_intersections(grade_data, area_id, orebody_id)
    mesh = build_closed_orebody_mesh(
        grade_data, area_id, orebody_id, min_holes=min_holes)
    key = observed_orebody_key(area_id, orebody_id)
    if mesh.get('status') not in ('ok', 'partial'):
        return {
            'schema_version': OREBODY_GRADE_SCHEMA_VERSION,
            'observed_orebody_key': key, 'area_id': int(area_id),
            'orebody_id': int(orebody_id), 'status': mesh.get('status'),
            'mesh': mesh, 'grade_field': None,
            'validation': leave_one_hole_out_grade_cv(intersections, config),
            'config': config.__dict__,
        }
    sample_points, sample_values, sample_holes = _hole_grade_samples(intersections)
    if len(sample_points) < 3:
        validation = {'supported': False, 'reason': 'fewer_than_three_grade_holes',
                      'metrics': {}, 'predictions': pd.DataFrame()}
    else:
        validation = leave_one_hole_out_grade_cv(intersections, config)
    hole_groups = intersections.groupby('hole_id_norm', sort=True)
    hole_top_values = hole_groups['top_z_m'].median().reindex(sample_holes).to_numpy(float)
    hole_bottom_values = hole_groups['bottom_z_m'].median().reindex(sample_holes).to_numpy(float)
    dx, dy, dz = map(float, grid_spacing)
    if min(dx, dy, dz) <= 0:
        raise ValueError('grid_spacing must be positive')
    all_parts = mesh.get('parts', [mesh])
    bounds = np.vstack([np.asarray(part['vertices'], dtype=float) for part in all_parts])
    x_coords = np.arange(bounds[:, 0].min(), bounds[:, 0].max() + dx * 0.5, dx)
    y_coords = np.arange(bounds[:, 1].min(), bounds[:, 1].max() + dy * 0.5, dy)
    z_coords = np.arange(bounds[:, 2].min(), bounds[:, 2].max() + dz * 0.5, dz)
    zz, yy, xx = np.meshgrid(z_coords, y_coords, x_coords, indexing='ij')
    query = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    mask = np.zeros(len(query), dtype=bool)
    block_xy_mask = np.zeros(len(query), dtype=bool)
    from matplotlib.path import Path as MplPath
    # A grade field may only occupy polygons that contributed a supported closed
    # mesh.  If one authoritative block fails the edge/support checks, do not
    # retain it merely because another block for the same orebody is usable.
    mesh_polygon_indices = {
        int(part['polygon_index']) for part in mesh.get('parts', [])
        if part.get('polygon_index') is not None
    }
    target_polygons = [
        polygon for polygon in (grade_data or {}).get('polygons', [])
        if int(polygon.get('area_id', -1)) == int(area_id) and
        int(polygon.get('orebody_id', -1)) == int(orebody_id)
    ]
    for polygon_index, polygon in enumerate(target_polygons):
        if polygon_index not in mesh_polygon_indices:
            continue
        ring = np.asarray(polygon['vertices'], dtype=float)
        if len(ring) < 3:
            continue
        xy_mask = MplPath(np.vstack([ring, ring[0]]), closed=True).contains_points(query[:, :2])
        block_xy_mask |= xy_mask
        top, _ = _interpolate_surface(
            sample_points[:, :2], hole_top_values, query[:, :2])
        bottom, _ = _interpolate_surface(
            sample_points[:, :2], hole_bottom_values, query[:, :2])
        mask |= xy_mask & (query[:, 2] <= np.maximum(top, bottom)) & (query[:, 2] >= np.minimum(top, bottom))
    predicted = _idw_predict(sample_points, sample_values, query, config)
    grade = predicted['grade_estimate'].reshape(zz.shape)
    std = predicted['grade_std'].reshape(zz.shape)
    distance = predicted['support_distance_m'].reshape(zz.shape)
    mask_3d = mask.reshape(zz.shape)
    block_xy_mask_2d = block_xy_mask.reshape(zz.shape).any(axis=0)
    supported = (predicted['supported'] & mask).reshape(zz.shape)
    grade[~supported] = np.nan
    std[~supported] = np.nan
    distance[~mask_3d] = np.inf
    return {
        'schema_version': OREBODY_GRADE_SCHEMA_VERSION,
        'observed_orebody_key': key, 'area_id': int(area_id),
        'orebody_id': int(orebody_id),
        'status': 'partial' if mesh.get('status') == 'partial' else 'ok',
        'boundary_status': mesh.get('boundary_status', 'complete'),
        'mesh': mesh,
        'grade_field': {
            'x_coords': x_coords, 'y_coords': y_coords, 'z_coords': z_coords,
            'grade_estimate': grade.astype(np.float32),
            'grade_std': std.astype(np.float32),
            'support_distance_m': distance.astype(np.float32),
            'supported_mask': supported,
            'mask': mask_3d,
            'block_xy_mask': block_xy_mask_2d,
            'block_mask_source': 'authoritative_block_polygon',
            'spacing': (dx, dy, dz),
        },
        'validation': validation,
        'sample_holes': sample_holes,
        'n_grade_samples': int(len(sample_points)),
        '_sample_points': sample_points,
        '_sample_values': sample_values,
        'config': config.__dict__,
    }


def grade_mesh_vertex_values(product):
    """Attach grade estimates to every mesh vertex for color mapping/export."""
    mesh = (product or {}).get('mesh') or {}
    vertices = np.asarray(mesh.get('vertices', np.empty((0, 3))), dtype=float)
    if not len(vertices):
        return pd.DataFrame(columns=['vertex_id', 'x_m', 'y_m', 'z_absolute_m',
                                     'grade_estimate', 'grade_std', 'support_distance_m',
                                     'supported'])
    config = GradeModelConfig(**(product.get('config') or {}))
    intersections = _valid_intersections(product.get('_grade_data'),
                                         product.get('area_id'),
                                         product.get('orebody_id'))
    # The product normally carries an internal sample frame; use it when
    # available, and keep this helper useful for serialized products too.
    sample_points = np.asarray(product.get('_sample_points', np.empty((0, 3))), dtype=float)
    sample_values = np.asarray(product.get('_sample_values', np.empty(0)), dtype=float)
    if len(sample_points) == 0 and len(intersections):
        sample_points, sample_values, _ = _hole_grade_samples(intersections)
    prediction = _idw_predict(sample_points, sample_values, vertices, config)
    return pd.DataFrame({
        'vertex_id': np.arange(len(vertices), dtype=np.int64),
        'x_m': vertices[:, 0], 'y_m': vertices[:, 1], 'z_absolute_m': vertices[:, 2],
        'grade_estimate': prediction['grade_estimate'],
        'grade_std': prediction['grade_std'],
        'support_distance_m': prediction['support_distance_m'],
        'supported': prediction['supported'],
    })


def attach_internal_samples(product, grade_data):
    """Keep only derived arrays needed to color a mesh; never store raw workbook."""
    result = dict(product)
    intersections = _valid_intersections(
        grade_data, product.get('area_id'), product.get('orebody_id'))
    points, values, _ = _hole_grade_samples(intersections)
    result['_sample_points'] = points
    result['_sample_values'] = values
    return result


def export_orebody_grade_product(product, output_dir):
    """Write reproducible numeric artifacts for one selected orebody."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    key = str(product.get('observed_orebody_key', 'unknown')).replace(':', '_')
    validation = product.get('validation') or {}
    pd.DataFrame([{
        'observed_orebody_key': product.get('observed_orebody_key'),
        'status': product.get('status'), 'schema_version': product.get('schema_version'),
        **(validation.get('metrics') or {}),
    }]).to_csv(output_dir / f'{key}_grade_validation.csv', index=False, encoding='utf-8-sig')
    field = product.get('grade_field')
    if field is not None:
        zz, yy, xx = np.meshgrid(field['z_coords'], field['y_coords'], field['x_coords'], indexing='ij')
        block_xy = np.asarray(field.get('block_xy_mask',
                                         np.ones((len(field['y_coords']), len(field['x_coords'])), dtype=bool)), dtype=bool)
        block_3d = np.broadcast_to(block_xy[None, :, :], field['mask'].shape)
        frame = pd.DataFrame({
            'x_m': xx.ravel(), 'y_m': yy.ravel(), 'z_absolute_m': zz.ravel(),
            'grade_estimate': field['grade_estimate'].ravel(),
            'grade_std': field['grade_std'].ravel(),
            'support_distance_m': field['support_distance_m'].ravel(),
            'supported': field['supported_mask'].ravel(),
            'inside_block_xy': block_3d.ravel(),
            'inside_orebody': field['mask'].ravel(),
        })
        frame.to_csv(output_dir / f'{key}_grade_field.csv', index=False, encoding='utf-8-sig')
        np.savez_compressed(
            output_dir / f'{key}_grade_field.npz',
            **{name: value for name, value in field.items()})
    return output_dir
