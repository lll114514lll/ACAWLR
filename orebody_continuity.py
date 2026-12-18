"""Cross-hole orebody identity and interpretation helpers.

This module deliberately keeps source geological identities separate from
prediction component IDs.  It is an interpretation layer, not a replacement
for the raw ASPNN probability field.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


CROSSWALK_SCHEMA_VERSION = 1
GEOLOGICAL_CONSTRAINT_SCHEMA_VERSION = 1
OREBODY_LAYER_SCHEMA_VERSION = 2
MODEL_LAYER_GRAPH_SCHEMA_VERSION = 1


def load_geological_constraints(path):
    """Load per-area projection constraints and fail closed when disabled.

    The safe default file intentionally has ``enabled: false``.  An enabled
    production profile must provide explicit intervals and must never tune
    weights from target labels.
    """
    from pathlib import Path
    import yaml

    path = Path(path)
    with path.open('r', encoding='utf-8') as handle:
        config = yaml.safe_load(handle) or {}
    if int(config.get('schema_version', -1)) != GEOLOGICAL_CONSTRAINT_SCHEMA_VERSION:
        raise ValueError('unsupported geological constraint schema')
    if not bool(config.get('enabled', False)):
        return {'enabled': False, 'areas': {}, 'reason': 'disabled_pending_approved_values'}
    if config.get('purpose') != 'auxiliary_projection_only':
        raise ValueError('geological constraints may only drive auxiliary projection')
    areas = config.get('areas') or {}
    if not areas:
        raise ValueError('enabled geological constraints require per-area values')
    normalized = {}
    for area, values in areas.items():
        values = dict(values or {})
        if values.get('tune_from_target', False):
            raise ValueError('production geological constraints refuse target tuning')
        if values.get('vertical_axis') not in ('depth_from_reference', 'absolute_elevation'):
            raise ValueError(f'area {area}: explicit vertical_axis is required')
        intervals = values.get('favorable_intervals') or []
        if not intervals:
            raise ValueError(f'area {area}: favorable_intervals are required')
        for item in intervals:
            if not all(k in item for k in ('from', 'to', 'weight')):
                raise ValueError(f'area {area}: interval requires from/to/weight')
            numeric = [float(item[k]) for k in ('from', 'to', 'weight')]
            if not np.isfinite(numeric).all() or numeric[2] < 0:
                raise ValueError(f'area {area}: interval values must be finite and weight non-negative')
        normalized[int(area)] = values
    return {'enabled': True, 'areas': normalized,
            'purpose': 'auxiliary_projection_only'}


def observed_orebody_key(area_id, orebody_id) -> str:
    """Return an area-qualified source orebody identity."""
    return f"A{int(area_id)}:O{int(orebody_id)}"


def _interval_bounds(row, top_col="top_z_m", bottom_col="bottom_z_m"):
    """Return physical top/bottom, or ``(nan, nan)`` for invalid input."""
    top = pd.to_numeric(pd.Series([row.get(top_col)]), errors="coerce").iloc[0]
    bottom = pd.to_numeric(pd.Series([row.get(bottom_col)]), errors="coerce").iloc[0]
    if not (np.isfinite(top) and np.isfinite(bottom)):
        return np.nan, np.nan
    return max(float(top), float(bottom)), min(float(top), float(bottom))


def build_orebody_interval_crosswalk(intervals: pd.DataFrame,
                                     intersections: pd.DataFrame,
                                     *, overlap_tolerance_m: float = 0.0,
                                     min_overlap_m: float = 0.0,
                                     min_interval_overlap_ratio: float = 0.0,
                                     min_orebody_overlap_ratio: float = 0.0) -> pd.DataFrame:
    """Match Sheet1 intervals to same-hole Sheet10/11 orebody intervals.

    Matching is an auditable relation table and never mutates or duplicates the
    training interval table.  Ambiguous matches remain ambiguous.  ``area_id``
    is always part of the identity because orebody numbers are area-local.
    """
    if intervals is None:
        intervals = pd.DataFrame()
    if intersections is None:
        intersections = pd.DataFrame()
    required_i = {"hole_id", "depth_from", "depth_to"}
    required_g = {"area_id", "hole_id_norm", "top_z_m", "bottom_z_m", "orebody_id"}
    if not required_i.issubset(intervals.columns):
        raise ValueError(f"intervals missing columns: {sorted(required_i - set(intervals.columns))}")
    if not required_g.issubset(intersections.columns):
        raise ValueError(f"intersections missing columns: {sorted(required_g - set(intersections.columns))}")
    if min_overlap_m < 0 or overlap_tolerance_m < 0:
        raise ValueError("overlap tolerances must be non-negative")

    work = intervals.copy()
    if "source_interval_id" not in work.columns:
        work["source_interval_id"] = np.arange(len(work), dtype=np.int64)
    if "mining_area" not in work.columns:
        raise ValueError("intervals must include mining_area for area-qualified matching")
    work["_hole_norm"] = work["hole_id"].map(str).map(lambda x: x.strip().casefold())
    rows = []
    for _, interval in work.iterrows():
        area = interval["mining_area"]
        from_m = pd.to_numeric(pd.Series([interval.get("depth_from")]), errors="coerce").iloc[0]
        to_m = pd.to_numeric(pd.Series([interval.get("depth_to")]), errors="coerce").iloc[0]
        if not (np.isfinite(from_m) and np.isfinite(to_m)):
            continue
        # Use absolute geometry if available; otherwise derive from collar elevation.
        if "z_top_absolute" in interval and "z_bottom_absolute" in interval:
            top = pd.to_numeric(pd.Series([interval["z_top_absolute"]]), errors="coerce").iloc[0]
            bottom = pd.to_numeric(pd.Series([interval["z_bottom_absolute"]]), errors="coerce").iloc[0]
        elif "elevation" in interval:
            elevation = float(interval["elevation"])
            top, bottom = elevation - min(float(from_m), float(to_m)), elevation - max(float(from_m), float(to_m))
        else:
            top = bottom = np.nan
        top, bottom = (max(float(top), float(bottom)), min(float(top), float(bottom))) if np.isfinite(top) and np.isfinite(bottom) else (np.nan, np.nan)
        candidates = intersections[
            (intersections["area_id"].astype(str) == str(area)) &
            (intersections["hole_id_norm"].astype(str) == str(interval["_hole_norm"]))
        ]
        matches = []
        is_mineralized = bool(
            pd.to_numeric(pd.Series([interval.get('target', interval.get('mineralized', 0))]),
                          errors='coerce').fillna(0).iloc[0] > 0)
        if not is_mineralized:
            rows.append({
                "source_interval_id": interval["source_interval_id"],
                "orebody_event_id": interval.get("orebody_event_id"),
                "area_id": area, "hole_id_norm": interval["_hole_norm"],
                "match_status": "not_mineralized",
                "match_rule_version": CROSSWALK_SCHEMA_VERSION,
            })
            continue
        for source_idx, source in candidates.iterrows():
            source_top, source_bottom = _interval_bounds(source)
            if not (np.isfinite(top) and np.isfinite(bottom) and np.isfinite(source_top) and np.isfinite(source_bottom)):
                continue
            overlap = max(0.0, min(top, source_top) - max(bottom, source_bottom))
            gap = (max(0.0, max(bottom, source_bottom) - min(top, source_top))
                   if overlap <= 0 else 0.0)
            interval_thickness = max(top - bottom, 0.0)
            source_thickness = max(source_top - source_bottom, 0.0)
            interval_ratio = overlap / max(interval_thickness, 1e-12)
            source_ratio = overlap / max(source_thickness, 1e-12)
            eligible = ((overlap > 0 and overlap >= float(min_overlap_m) and
                         interval_ratio >= float(min_interval_overlap_ratio) and
                         source_ratio >= float(min_orebody_overlap_ratio)) or
                        (overlap <= 0 and float(overlap_tolerance_m) > 0 and
                         gap <= float(overlap_tolerance_m)))
            if eligible:
                matches.append((source_idx, source, overlap, gap, interval_ratio, source_ratio))
        status = "not_mineralized_or_no_source"
        if len(matches) == 1:
            status = "unique_overlap_match" if matches[0][2] > 0 else "unique_tolerance_match"
        elif len(matches) > 1:
            status = "ambiguous_multiple_orebodies"
        if not matches:
            rows.append({
                "source_interval_id": interval["source_interval_id"],
                "area_id": area, "hole_id_norm": interval["_hole_norm"],
                "match_status": status,
                "match_rule_version": CROSSWALK_SCHEMA_VERSION,
            })
            continue
        for source_idx, source, overlap, gap, interval_ratio, source_ratio in matches:
            rows.append({
                "source_interval_id": interval["source_interval_id"],
                "orebody_event_id": interval.get("orebody_event_id"),
                "area_id": int(area), "hole_id_norm": interval["_hole_norm"],
                "observed_orebody_id": int(source["orebody_id"]),
                "observed_orebody_key": observed_orebody_key(area, source["orebody_id"]),
                "source_sheet": source.get("source_sheet"),
                "source_row": source.get("source_row"),
                "interval_top_z_m": top, "interval_bottom_z_m": bottom,
                "orebody_top_z_m": _interval_bounds(source)[0],
                "orebody_bottom_z_m": _interval_bounds(source)[1],
                "overlap_m": float(overlap), "vertical_gap_m": float(gap),
                "interval_overlap_ratio": float(interval_ratio),
                "orebody_overlap_ratio": float(source_ratio),
                "match_status": status,
                "match_rule_version": CROSSWALK_SCHEMA_VERSION,
            })
    return pd.DataFrame(rows)


def summarize_orebody_crosswalk(crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Summarize matched holes and relation statuses by area-qualified ID."""
    if crosswalk is None or crosswalk.empty:
        return pd.DataFrame(columns=["observed_orebody_key", "n_holes", "n_intervals"])
    matched = crosswalk[crosswalk.get("observed_orebody_key", pd.Series(index=crosswalk.index)).notna()].copy()
    if matched.empty:
        return pd.DataFrame(columns=["observed_orebody_key", "n_holes", "n_intervals"])
    return matched.groupby("observed_orebody_key", as_index=False).agg(
        n_holes=("hole_id_norm", "nunique"),
        n_intervals=("source_interval_id", "nunique"),
        total_overlap_m=("overlap_m", "sum"),
        n_ambiguous=("match_status", lambda x: int((x == "ambiguous_multiple_orebodies").sum())),
    )


def _polygon_area(vertices):
    ring = np.asarray(vertices, dtype=np.float64)
    if ring.ndim != 2 or ring.shape[0] < 3:
        return np.nan
    x, y = ring[:, 0], ring[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) -
                     np.dot(y, np.roll(x, -1)))) * 0.5


def _collapse_hole_intersections(holes):
    """Return one auditable interval per hole or a fail-closed status."""
    rows = []
    ambiguous = []
    for hole_id, group in holes.groupby('hole_id_norm', sort=True):
        group = group.sort_values(['top_z_m', 'bottom_z_m'], ascending=False)
        if len(group) > 1:
            tops = group['top_z_m'].to_numpy(float)
            bottoms = group['bottom_z_m'].to_numpy(float)
            if not (np.allclose(tops, tops[0]) and
                    np.allclose(bottoms, bottoms[0])):
                ambiguous.append(str(hole_id))
                continue
        rows.append(group.iloc[0])
    return pd.DataFrame(rows), ambiguous


def _adaptive_triangle_edge_limit(hole_xy, polygon_vertices):
    """Derive a conservative, auditable edge limit from support geometry."""
    from scipy.spatial import Delaunay, distance_matrix

    points = np.asarray(hole_xy, dtype=np.float64)
    if len(points) < 3:
        return None
    tri = Delaunay(points)
    edge_pairs = set()
    for face in tri.simplices:
        for a, b in ((face[0], face[1]), (face[1], face[2]),
                     (face[2], face[0])):
            edge_pairs.add(tuple(sorted((int(a), int(b)))))
    edges = np.asarray([
        np.linalg.norm(points[a] - points[b]) for a, b in sorted(edge_pairs)
    ], dtype=np.float64)
    if not len(edges) or not np.isfinite(edges).all():
        return None
    q25, q75 = np.percentile(edges, [25, 75])
    robust_upper = float(q75 + 1.5 * (q75 - q25))
    distances = distance_matrix(points, points)
    distances[distances == 0] = np.inf
    nearest = np.min(distances, axis=1)
    nearest_upper = float(np.percentile(nearest, 90) * 2.0)
    polygon_area = _polygon_area(polygon_vertices)
    polygon_equivalent_diameter = (float(2.0 * np.sqrt(polygon_area / np.pi))
                                   if np.isfinite(polygon_area) and polygon_area > 0
                                   else np.nan)
    limits = [robust_upper, nearest_upper]
    if np.isfinite(polygon_equivalent_diameter):
        limits.append(max(polygon_equivalent_diameter, robust_upper))
    final = float(min(limits))
    return {
        'edge_count': int(len(edges)),
        'edge_min_m': float(edges.min()),
        'edge_median_m': float(np.median(edges)),
        'edge_p75_m': float(q75),
        'edge_iqr_m': float(q75 - q25),
        'robust_upper_m': robust_upper,
        'nearest_neighbor_upper_m': nearest_upper,
        'polygon_equivalent_diameter_m': polygon_equivalent_diameter,
        'max_triangle_edge_m': final,
        'method': 'min(robust_upper,nearest_upper,polygon_scale_floor)',
    }


def diagnose_observed_orebody_support(intersections, polygons, *, min_holes=3):
    """Report whether each authoritative orebody ID supports a layer surface."""
    valid = intersections.copy() if intersections is not None else pd.DataFrame()
    if valid.empty:
        return pd.DataFrame()
    if 'qc_status' in valid.columns:
        valid = valid[valid['qc_status'].astype(str).eq('valid')]
    rows = []
    for (area, orebody), group in valid.groupby(
            ['area_id', 'orebody_id'], sort=True):
        collapsed, ambiguous = _collapse_hole_intersections(group)
        xy = (collapsed[['x', 'y']].to_numpy(float)
              if len(collapsed) else np.empty((0, 2)))
        rank = (np.linalg.matrix_rank(xy - xy.mean(axis=0))
                if len(xy) >= 2 else 0)
        area_polys = [p for p in (polygons or [])
                      if int(p.get('area_id', -1)) == int(area)
                      and int(p.get('orebody_id', -1)) == int(orebody)]
        limits = [_adaptive_triangle_edge_limit(xy, p.get('vertices'))
                  for p in area_polys] if len(xy) >= min_holes and rank >= 2 else []
        limits = [item for item in limits if item is not None]
        reasons = []
        if ambiguous:
            reasons.append('ambiguous_multiple_intersections_per_hole')
        if len(xy) < min_holes:
            reasons.append('insufficient_holes')
        if rank < 2:
            reasons.append('collinear_or_duplicate_xy')
        if not area_polys:
            reasons.append('no_authoritative_polygon')
        if not limits and not reasons:
            reasons.append('insufficient_edge_statistics')
        status = 'supported' if limits and not reasons else 'unsupported'
        row = {
            'entity_namespace': 'observed_orebody',
            'observed_orebody_key': observed_orebody_key(area, orebody),
            'area_id': int(area), 'orebody_id': int(orebody),
            'n_source_rows': int(len(group)), 'n_holes': int(len(xy)),
            'n_polygons': int(len(area_polys)), 'xy_rank': int(rank),
            'ambiguous_holes': ';'.join(ambiguous), 'status': status,
            'failure_reason': ';'.join(reasons),
            'schema_version': OREBODY_LAYER_SCHEMA_VERSION,
            'interpretation_only': True,
            'model_prediction_continuity': False,
        }
        if limits:
            row.update({f'adaptive_{key}': value
                        for key, value in limits[0].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def build_observed_orebody_layer_meshes(intersections: pd.DataFrame,
                                        polygons: list[dict], *,
                                        min_holes: int = 3,
                                        max_triangle_edge_m: float | None = None,
                                        max_nearest_hole_distance_m: float | None = None):
    """Build conservative top/bottom meshes inside authoritative XY polygons.

    This is an interpretation artifact: geometry comes from source orebody IDs
    and block polygons, while hole intersections provide top/bottom elevations.
    It never changes an ASPNN probability array.  A distance limit is required
    so sparse observations fail closed rather than silently extrapolating.
    """
    if max_triangle_edge_m is None and max_nearest_hole_distance_m is not None:
        max_triangle_edge_m = float(max_nearest_hole_distance_m)
    if max_triangle_edge_m is not None and max_triangle_edge_m <= 0:
        raise ValueError('max_triangle_edge_m must be positive')
    if min_holes < 3:
        raise ValueError('min_holes must be at least 3')
    if intersections is None or intersections.empty:
        return []
    from matplotlib.path import Path as MplPath
    from scipy.spatial import Delaunay

    valid = intersections.copy()
    if 'qc_status' in valid.columns:
        valid = valid[valid['qc_status'].astype(str).eq('valid')]
    valid = valid.dropna(subset=['area_id', 'orebody_id', 'x', 'y', 'top_z_m', 'bottom_z_m'])
    outputs = []
    for (area, orebody), holes in valid.groupby(['area_id', 'orebody_id'], sort=True):
        holes, ambiguous_holes = _collapse_hole_intersections(holes)
        key = observed_orebody_key(area, orebody)
        status_base = {
            'entity_namespace': 'observed_orebody',
            'observed_orebody_key': key, 'area_id': int(area),
            'orebody_id': int(orebody), 'n_holes': int(len(holes)),
            'ambiguous_holes': ';'.join(ambiguous_holes),
            'interpretation': 'observed_id_polygon_interpolation',
            'interpretation_only': True,
            'model_prediction_continuity': False,
            'schema_version': OREBODY_LAYER_SCHEMA_VERSION,
        }
        if ambiguous_holes:
            outputs.append({**status_base,
                            'status': 'unsupported_ambiguous_intersections',
                            'vertices': np.empty((0, 3)),
                            'faces': np.empty((0, 3), dtype=np.int32)})
            continue
        if len(holes) < min_holes or np.linalg.matrix_rank(
                holes[['x', 'y']].to_numpy(float) - holes[['x', 'y']].to_numpy(float).mean(axis=0)) < 2:
            outputs.append({**status_base, 'status': 'unsupported_insufficient_noncollinear_holes',
                            'vertices': np.empty((0, 3)), 'faces': np.empty((0, 3), dtype=np.int32)})
            continue
        hole_xy = holes[['x', 'y']].to_numpy(float)
        hole_top = holes['top_z_m'].to_numpy(float)
        hole_bottom = holes['bottom_z_m'].to_numpy(float)
        hole_ids = holes['hole_id_norm'].astype(str).to_numpy()
        try:
            triangulation = Delaunay(hole_xy)
        except Exception as exc:
            outputs.append({**status_base, 'status': 'unsupported_delaunay_failure',
                            'failure_detail': str(exc),
                            'vertices': np.empty((0, 3)),
                            'faces': np.empty((0, 3), dtype=np.int32)})
            continue
        area_polys = [p for p in polygons
                      if int(p.get('area_id', -1)) == int(area)
                      and int(p.get('orebody_id', -1)) == int(orebody)]
        if not area_polys:
            outputs.append({**status_base, 'status': 'unsupported_no_authoritative_polygon',
                            'vertices': np.empty((0, 3)), 'faces': np.empty((0, 3), dtype=np.int32)})
            continue
        for poly_no, polygon in enumerate(area_polys):
            ring = np.asarray(polygon.get('vertices'), dtype=float)
            if ring.ndim != 2 or ring.shape[0] < 3 or not np.isfinite(ring).all():
                continue
            path = MplPath(ring, closed=True)
            # Matplotlib Path expects a closed polygon orientation, but its
            # implicit CLOSEPOLY can reject a three-point ring without a
            # repeated first vertex on some versions.  Test with an explicit
            # closed ring for deterministic clipping.
            if not np.allclose(ring[0], ring[-1], rtol=0, atol=1e-7):
                path = MplPath(np.vstack([ring, ring[0]]), closed=True)
            adaptive = _adaptive_triangle_edge_limit(hole_xy, ring)
            edge_limit = (float(max_triangle_edge_m)
                          if max_triangle_edge_m is not None
                          else (adaptive or {}).get('max_triangle_edge_m'))
            if edge_limit is None or not np.isfinite(edge_limit):
                outputs.append({**status_base, 'polygon_index': poly_no,
                                'status': 'unsupported_edge_limit',
                                'vertices': np.empty((0, 3)),
                                'faces': np.empty((0, 3), dtype=np.int32)})
                continue
            faces = []
            for face in triangulation.simplices:
                xy = hole_xy[face]
                centroid = xy.mean(axis=0)
                edges = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
                vertices_inside = path.contains_points(xy, radius=1e-6).all()
                if (path.contains_point(centroid, radius=1e-9) and
                        vertices_inside and float(edges.max()) <= edge_limit):
                    faces.append(face)
            if not faces:
                outputs.append({**status_base, 'polygon_index': poly_no,
                                'status': 'unsupported_no_valid_interior_triangles',
                                'vertices': np.empty((0, 3)), 'faces': np.empty((0, 3), dtype=np.int32)})
                continue
            faces = np.asarray(faces, dtype=np.int32)
            used = np.unique(faces)
            remap = {int(old): new for new, old in enumerate(used)}
            local_faces = np.vectorize(remap.get)(faces).astype(np.int32)
            xyz_top = np.column_stack([hole_xy[used], hole_top[used]])
            xyz_bottom = np.column_stack([hole_xy[used], hole_bottom[used]])
            vertices = np.vstack([xyz_top, xyz_bottom])
            source_holes = np.concatenate([hole_ids[used], hole_ids[used]])
            n = len(used)
            bottom_faces = local_faces[:, ::-1] + n
            side_faces = np.empty((0, 3), dtype=np.int32)
            # The triangular top/bottom pair is sufficient for a surface-only
            # interpretation; side walls are added only when polygon edges are
            # themselves supported by accepted triangles.
            outputs.append({
                **status_base, 'polygon_index': poly_no, 'status': 'ok',
                'vertices': vertices,
                'faces': np.vstack([local_faces, bottom_faces]),
                'top_faces': local_faces, 'bottom_faces': bottom_faces,
                'source_hole_id': source_holes,
                'source_depth_kind': np.array(
                    ['observed_top'] * n + ['observed_bottom'] * n),
                'top_vertex_count': int(n),
                'n_triangles': int(len(local_faces)),
                'polygon_source': polygon.get('block_id'),
                'triangle_edge_policy': (
                    'explicit_max_triangle_edge_m'
                    if max_triangle_edge_m is not None
                    else 'adaptive_local_support'),
                'max_triangle_edge_m': float(edge_limit),
                'adaptive_edge_statistics': adaptive,
                'polygon_constraint': 'centroid_and_support_vertices_inside',
            })
    return outputs


def flatten_observed_layer_meshes(mesh_records):
    """Convert layer mesh records to summary/vertex/face tables for export."""
    summary_rows, vertex_rows, face_rows = [], [], []
    for index, record in enumerate(mesh_records or []):
        mesh_id = f"{record.get('observed_orebody_key', 'unknown')}:M{index + 1:03d}"
        vertices = np.asarray(record.get('vertices', np.empty((0, 3))), dtype=float)
        faces = np.asarray(record.get('faces', np.empty((0, 3))), dtype=np.int32)
        summary_rows.append({
            'entity_namespace': 'observed_orebody', 'mesh_id': mesh_id,
            'observed_orebody_key': record.get('observed_orebody_key'),
            'area_id': record.get('area_id'), 'orebody_id': record.get('orebody_id'),
            'polygon_source': record.get('polygon_source'),
            'n_holes': record.get('n_holes'), 'status': record.get('status'),
            'n_vertices': int(len(vertices)), 'n_faces': int(len(faces)),
            'max_triangle_edge_m': record.get('max_triangle_edge_m'),
            'triangle_edge_policy': record.get('triangle_edge_policy'),
            'interpretation_only': True, 'model_prediction_continuity': False,
            'schema_version': OREBODY_LAYER_SCHEMA_VERSION,
        })
        holes = np.asarray(record.get('source_hole_id', []), dtype=object)
        kinds = np.asarray(record.get('source_depth_kind', []), dtype=object)
        for vertex_id, xyz in enumerate(vertices):
            vertex_rows.append({
                'entity_namespace': 'observed_orebody', 'mesh_id': mesh_id,
                'observed_orebody_key': record.get('observed_orebody_key'),
                'vertex_id': vertex_id,
                'source_hole_id_norm': (holes[vertex_id]
                                        if vertex_id < len(holes) else None),
                'surface': kinds[vertex_id] if vertex_id < len(kinds) else None,
                'x_m': xyz[0], 'y_m': xyz[1], 'z_absolute_m': xyz[2],
            })
        top_count = int(record.get('top_vertex_count', 0))
        for face_id, face in enumerate(faces):
            face_rows.append({
                'entity_namespace': 'observed_orebody', 'mesh_id': mesh_id,
                'observed_orebody_key': record.get('observed_orebody_key'),
                'face_id': face_id,
                'surface': ('top' if face_id < len(faces) // 2 else 'bottom'),
                'vertex_0': int(face[0]), 'vertex_1': int(face[1]),
                'vertex_2': int(face[2]), 'top_vertex_count': top_count,
            })
    return (pd.DataFrame(summary_rows), pd.DataFrame(vertex_rows),
            pd.DataFrame(face_rows))


def rasterize_observed_orebody_intersections(intersections, voxel_meta):
    """Rasterize authoritative orebody intervals without changing probabilities."""
    shape = tuple(voxel_meta.get('shape', voxel_meta.get('raw_shape')))
    ox, oy, oz = map(float, voxel_meta['origin'])
    dx, dy, dz = map(float, voxel_meta['spacing'])
    labels = np.zeros(shape, dtype=np.int32)
    hole_codes = np.full(shape, -1, dtype=np.int32)
    key_to_code, code_to_key, hole_to_code = {}, {}, {}
    conflicts = np.zeros(shape, dtype=bool)
    valid = intersections.copy() if intersections is not None else pd.DataFrame()
    if valid.empty:
        return {'labels': labels, 'hole_codes': hole_codes,
                'conflicts': conflicts, 'key_to_code': {}, 'code_to_key': {}}
    if 'qc_status' in valid.columns:
        valid = valid[valid['qc_status'].astype(str).eq('valid')]
    for _, row in valid.iterrows():
        key = observed_orebody_key(row['area_id'], row['orebody_id'])
        code = key_to_code.setdefault(key, len(key_to_code) + 1)
        code_to_key[code] = key
        hole = str(row['hole_id_norm'])
        hole_code = hole_to_code.setdefault(hole, len(hole_to_code))
        ix = int(np.floor((float(row['x']) - ox) / dx))
        iy = int(np.floor((float(row['y']) - oy) / dy))
        if not (0 <= ix < shape[2] and 0 <= iy < shape[1]):
            continue
        top = max(float(row['top_z_m']), float(row['bottom_z_m']))
        bottom = min(float(row['top_z_m']), float(row['bottom_z_m']))
        iz0 = max(0, int(np.floor((bottom - oz) / dz)))
        iz1 = min(shape[0] - 1, int(np.floor((top - oz) / dz)))
        for iz in range(iz0, iz1 + 1):
            old = labels[iz, iy, ix]
            if old not in (0, code):
                conflicts[iz, iy, ix] = True
                labels[iz, iy, ix] = 0
                hole_codes[iz, iy, ix] = -1
            elif not conflicts[iz, iy, ix]:
                labels[iz, iy, ix] = code
                hole_codes[iz, iy, ix] = hole_code
    return {'labels': labels, 'hole_codes': hole_codes,
            'conflicts': conflicts, 'key_to_code': key_to_code,
            'code_to_key': code_to_key, 'hole_to_code': hole_to_code}


def associate_observed_orebodies_to_components(observed_raster,
                                                component_labels,
                                                voxel_meta, *,
                                                area_id,
                                                threshold=0.60,
                                                connectivity=6):
    """Build an auditable observed-to-predicted relation table."""
    observed = np.asarray(observed_raster['labels'], dtype=np.int32)
    components = np.asarray(component_labels, dtype=np.int32)
    if observed.shape != components.shape:
        raise ValueError('observed and component labels must have the same shape')
    voxel_volume = float(np.prod(voxel_meta['spacing']))
    rows = []
    for obs_code, obs_key in sorted(observed_raster['code_to_key'].items()):
        obs_mask = observed == int(obs_code)
        obs_total = int(obs_mask.sum())
        component_ids = np.unique(components[obs_mask])
        component_ids = component_ids[component_ids > 0]
        for component_id in component_ids:
            comp_mask = components == int(component_id)
            overlap = obs_mask & comp_mask
            overlap_n = int(overlap.sum())
            hole_codes = observed_raster['hole_codes'][overlap]
            rows.append({
                'entity_namespace': 'observed_to_model_relation',
                'observed_orebody_key': obs_key,
                'predicted_component_key': (
                    f'A{int(area_id)}:MP:CCMAX:T{int(round(threshold*100)):03d}:'
                    f'K{int(connectivity):02d}:C{int(component_id):04d}'),
                'component_id_local': int(component_id),
                'threshold': float(threshold), 'connectivity': int(connectivity),
                'n_overlap_voxels': overlap_n,
                'overlap_volume_m3': overlap_n * voxel_volume,
                'n_distinct_holes': int(len(np.unique(hole_codes[hole_codes >= 0]))),
                'observed_coverage': overlap_n / max(obs_total, 1),
                'component_observation_coverage': overlap_n / max(int(comp_mask.sum()), 1),
                'uses_targets': False, 'changes_probability': False,
                'schema_version': MODEL_LAYER_GRAPH_SCHEMA_VERSION,
            })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    obs_counts = result.groupby('observed_orebody_key')['component_id_local'].transform('nunique')
    comp_counts = result.groupby('predicted_component_key')['observed_orebody_key'].transform('nunique')
    result['association_status'] = np.select(
        [comp_counts > 1, obs_counts > 1],
        ['possible_overmerge', 'prediction_fragmentation'],
        default='supported_match')
    return result

