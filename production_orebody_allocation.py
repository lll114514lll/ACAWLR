import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .geo_modeling.source_surface_mask import _clip


def assign_connected_production_voxels(selected, morphology, references, spacing):
    selected, morphology = np.asarray(selected, bool), np.asarray(morphology, bool)
    spacing = np.asarray(spacing, float)
    if selected.ndim != 3 or morphology.shape != selected.shape or np.any(selected & ~morphology):
        raise ValueError('Selected voxels must be contained in a matching three-dimensional morphology')
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('Positive finite XYZ spacing required')
    coordinates = np.argwhere(morphology)
    node_ids = np.full(selected.shape, -1, dtype=np.int32)
    node_ids[morphology] = np.arange(len(coordinates))
    normalized = {}
    reference_count = np.zeros(selected.shape, np.int32)
    for orebody, reference in sorted(references.items()):
        reference = np.asarray(reference, bool)
        if reference.shape != selected.shape or int(orebody) <= 0:
            raise ValueError('Reference masks require matching shape and positive orebody IDs')
        normalized[int(orebody)] = reference & morphology
        reference_count += reference & morphology
    source_conflict = reference_count > 1
    rows, columns, weights = [], [], []
    for depth_step in (-1, 0, 1):
        for row_step in (-1, 0, 1):
            for column_step in (-1, 0, 1):
                offset = np.array([depth_step, row_step, column_step])
                if not offset.any():
                    continue
                neighbors = coordinates + offset
                valid = ((neighbors >= 0) & (neighbors < selected.shape)).all(axis=1)
                starts = np.flatnonzero(valid)
                ends = node_ids[tuple(neighbors[valid].T)]
                inside = ends >= 0
                rows.append(starts[inside])
                columns.append(ends[inside])
                weights.append(np.full(int(inside.sum()), np.linalg.norm(offset * spacing[::-1])))
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
                       shape=(len(coordinates), len(coordinates))).tocsr()
    best = np.full(len(coordinates), np.inf)
    assigned = np.zeros(len(coordinates), np.int16)
    tied = np.zeros(len(coordinates), bool)
    for orebody, reference in normalized.items():
        seeds = node_ids[reference & ~source_conflict]
        if not len(seeds):
            continue
        distance = dijkstra(graph, directed=False, indices=seeds, min_only=True)
        reachable = np.isfinite(distance)
        better = reachable & (distance < best - 1e-8)
        same = reachable & np.isclose(distance, best, rtol=0., atol=1e-8)
        assigned[better] = orebody
        best[better] = distance[better]
        tied[better] = False
        tied[same & ~better] = True
    assigned[tied | source_conflict[morphology]] = 0
    orebody_ids = np.zeros(selected.shape, np.int16)
    orebody_ids[morphology] = assigned
    ambiguous = np.zeros(selected.shape, bool)
    ambiguous[morphology] = tied | source_conflict[morphology]
    distance_grid = np.full(selected.shape, np.nan)
    distance_grid[morphology] = best
    unanchored = selected & ~np.isfinite(distance_grid)
    unresolved = selected & ~unanchored & (orebody_ids == 0)
    components, component_count = label(morphology, structure=np.ones((3, 3, 3), bool))
    return {'orebody_id': np.where(selected, orebody_ids, 0),
            'morphology_orebody_id': orebody_ids, 'ambiguous': selected & ambiguous,
            'unanchored': unanchored, 'unresolved': unresolved,
            'source_conflict': source_conflict, 'geodesic_distance_m': distance_grid,
            'morphology_component': components, 'morphology_components': component_count,
            'method': 'source_anchored_26_connected_physical_distance_geodesic_interpretation'}


def assign_production_voxels(body, references, spacing, xy_limit_m=100., z_limit_m=5.):
    body = np.asarray(body, dtype=bool)
    spacing = np.asarray(spacing, dtype=float)
    if body.ndim != 3 or spacing.shape != (3,) or (spacing <= 0).any() or not np.isfinite(spacing).all():
        raise ValueError('Matching three-dimensional grid and positive spacing required')
    if xy_limit_m <= 0 or z_limit_m <= 0 or not np.isfinite([xy_limit_m, z_limit_m]).all():
        raise ValueError('Allocation limits must be positive finite')
    best = np.full(body.shape, np.inf)
    assigned = np.zeros(body.shape, dtype=np.int16)
    tied = np.zeros(body.shape, dtype=bool)
    exact = np.zeros(body.shape, dtype=bool)
    sampled = (spacing[2] / z_limit_m, spacing[1] / xy_limit_m, spacing[0] / xy_limit_m)
    for orebody, reference in sorted(references.items()):
        reference = np.asarray(reference, dtype=bool)
        if reference.shape != body.shape or int(orebody) <= 0:
            raise ValueError('Reference masks require matching shape and positive orebody IDs')
        if not reference.any():
            continue
        distance = distance_transform_edt(~reference, sampling=sampled)
        eligible = body & (distance <= 1. + 1e-10)
        better = eligible & (distance < best - 1e-10)
        same = eligible & np.isclose(distance, best, rtol=0., atol=1e-10)
        assigned[better] = int(orebody)
        best[better] = distance[better]
        exact[better] = reference[better]
        tied[better] = False
        tied[same & ~better] = True
    assigned[tied] = 0
    exact &= (assigned > 0)
    supplemental, count = label(body & (assigned == 0), structure=np.ones((3, 3, 3), bool))
    components = [{'component': component, 'cells': int((supplemental == component).sum())}
                  for component in range(1, count + 1)]
    components.sort(key=lambda row: (-row['cells'], row['component']))
    return {'orebody_id': assigned, 'exact_reference': exact, 'ambiguous': body & tied,
            'normalized_reference_distance': np.where(body, best, np.nan),
            'supplement_component': supplemental, 'supplement_components': components}


def prism_cell_overlap_volume(parts, meta):
    x_coords, y_coords, z_coords = (np.asarray(meta[axis + '_coords'], dtype=float) for axis in 'xyz')
    dx, dy, dz = np.asarray(meta['spacing'], dtype=float)
    volumes = np.zeros((len(z_coords), len(y_coords), len(x_coords)), dtype=float)
    for part in parts:
        if part.get('status') != 'ok':
            continue
        vertices = np.asarray(part['vertices'], dtype=float)
        count = int(part['top_vertex_count'])
        for face in np.asarray(part['top_faces'], dtype=int):
            prism = np.column_stack([vertices[face], vertices[face + count, 2]])
            columns = np.flatnonzero((x_coords + dx / 2 > prism[:, 0].min()) & (x_coords - dx / 2 < prism[:, 0].max()))
            rows = np.flatnonzero((y_coords + dy / 2 > prism[:, 1].min()) & (y_coords - dy / 2 < prism[:, 1].max()))
            for row in rows:
                for column in columns:
                    clipped = prism
                    for axis, low, high in ((0, x_coords[column] - dx / 2, x_coords[column] + dx / 2),
                                            (1, y_coords[row] - dy / 2, y_coords[row] + dy / 2)):
                        for level, sign in ((low, 1.), (high, -1.)):
                            if len(clipped) >= 3:
                                clipped = _clip(clipped, axis, level, sign)
                    if len(clipped) < 3:
                        continue
                    layers = np.flatnonzero((z_coords + dz / 2 > clipped[:, 3].min()) &
                                            (z_coords - dz / 2 < clipped[:, 2].max()))
                    for layer in layers:
                        low, high = z_coords[layer] - dz / 2, z_coords[layer] + dz / 2
                        for top_full in (False, True):
                            if not top_full and np.all(np.abs(clipped[:, 2] - high) < 1e-10):
                                continue
                            for bottom_full in (False, True):
                                if not bottom_full and np.all(np.abs(clipped[:, 3] - low) < 1e-10):
                                    continue
                                section = _clip(clipped, 2, high, 1. if top_full else -1.)
                                if len(section) >= 3:
                                    section = _clip(section, 3, low, -1. if bottom_full else 1.)
                                if len(section) >= 3:
                                    section = _clip(section, 2, low, 1.)
                                if len(section) >= 3:
                                    section = _clip(section, 3, high, -1.)
                                if len(section) < 3:
                                    continue
                                height = (np.full(len(section), high) if top_full else section[:, 2]) - (
                                    np.full(len(section), low) if bottom_full else section[:, 3])
                                for index in range(1, len(section) - 1):
                                    indices = [0, index, index + 1]
                                    triangle = section[indices, :2]
                                    first, second = triangle[1] - triangle[0], triangle[2] - triangle[0]
                                    area = abs(first[0] * second[1] - first[1] * second[0]) / 2
                                    volumes[layer, row, column] += area * max(0., float(height[indices].mean()))
    return volumes
