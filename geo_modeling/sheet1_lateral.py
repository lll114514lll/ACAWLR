"""Bounded, inferred Sheet1 corridors between observations of a compatible layer."""

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree


def connect_observed_layers(mask, observed, layer_present, layer_starts, layer_stops,
                            voxel_meta, protected_gap, max_distance_m, width_m,
                            vertical_tolerance_m, max_slope, negative_mask=None):
    from .stratiform_mask import _vertical_runs

    mask = np.asarray(mask, dtype=bool)
    added = np.zeros_like(mask)
    audit = {'role': 'inferred_observation_supported_corridor_not_true_orebody',
             'uses_prediction_or_prior': False, 'links': [], 'added_voxels': 0,
             'max_distance_m': float(max_distance_m), 'width_m': float(width_m),
             'vertical_tolerance_m': float(vertical_tolerance_m), 'max_slope': float(max_slope)}
    if observed is None or not observed.any() or not len(layer_present) or max_distance_m == 0:
        audit['status'] = 'disabled_or_insufficient_layer_evidence'
        return added, audit
    parameters = np.asarray([max_distance_m, width_m, vertical_tolerance_m, max_slope])
    if not np.isfinite(parameters).all() or (parameters <= 0).any():
        raise ValueError('Observed lateral corridor parameters must be positive and finite')
    x_coords, y_coords, z_coords = (np.asarray(voxel_meta[name], dtype=float)
                                  for name in ('x_coords', 'y_coords', 'z_coords'))
    dx, dy, dz = np.asarray(voxel_meta['spacing'], dtype=float)
    columns = np.argwhere(observed.any(axis=0))
    xy = np.column_stack([x_coords[columns[:, 1]], y_coords[columns[:, 0]]])
    if len(xy) < 2:
        audit['status'] = 'insufficient_independent_columns'
        return added, audit
    spacing = cKDTree(xy).query(xy, k=2)[0][:, 1]
    tree_edges = minimum_spanning_tree(cdist(xy, xy)).data
    cluster_gap = float(tree_edges.max())
    support = min(max_distance_m, max(2 * max(dx, dy), 2 * float(np.quantile(spacing, .9)),
                                      1.25 * cluster_gap))
    audit['effective_max_distance_m'] = support
    audit['nearest_observed_spacing_p90_m'] = float(np.quantile(spacing, .9))
    audit['largest_observed_spanning_tree_edge_m'] = cluster_gap
    layer_reference = []
    for layer_index, present in enumerate(layer_present):
        rows, cols = np.where(present)
        coords = np.column_stack([x_coords[cols], y_coords[rows]])
        components, _ = label(present, np.ones((3, 3)))
        layer_reference.append((cKDTree(coords), rows, cols, components))
    nodes = []
    unmatched = []
    initial_components, _ = label(mask, np.ones((3, 3, 3)))
    for row, col in columns:
        point = np.array([x_coords[col], y_coords[row]])
        for start, stop in _vertical_runs(observed[:, row, col]):
            centre = (z_coords[start] + z_coords[stop]) / 2
            matches = []
            local_layers = np.flatnonzero(layer_present[:, row, col])
            in_gap = protected_gap[start:stop + 1, row, col].any()
            if in_gap:
                continue
            for layer_index, (tree, rows, cols, components) in enumerate(layer_reference):
                if len(local_layers) and layer_index not in local_layers:
                    continue
                distance, nearest = tree.query(point)
                ref_row, ref_col = rows[nearest], cols[nearest]
                low = z_coords[layer_starts[layer_index, ref_row, ref_col]] - dz / 2
                high = z_coords[layer_stops[layer_index, ref_row, ref_col]] + dz / 2
                offset = max(low - centre, centre - high, 0.)
                if distance <= 2 * support and offset <= vertical_tolerance_m:
                    score = offset / vertical_tolerance_m + distance / (2 * support)
                    matches.append((score, layer_index))
            if not matches:
                if not len(local_layers):
                    unmatched.append({'row': int(row), 'col': int(col), 'start': start, 'stop': stop,
                                      'centre': centre, 'xy': point,
                                      'core_component': int(initial_components[start, row, col])})
                continue
            _, layer_index = min(matches)
            component = int(initial_components[start, row, col])
            nodes.append({'row': int(row), 'col': int(col), 'start': start, 'stop': stop,
                          'centre': centre, 'xy': point, 'layer': layer_index,
                          'core_component': component})
    while unmatched:
        inferred_matches = []
        for candidate_index, candidate in enumerate(unmatched):
            for reference in nodes:
                distance = float(np.linalg.norm(candidate['xy'] - reference['xy']))
                vertical = abs(candidate['centre'] - reference['centre'])
                if (0 < distance <= support and vertical <= vertical_tolerance_m and
                        vertical / distance <= max_slope):
                    score = distance / support + vertical / vertical_tolerance_m
                    inferred_matches.append((score, candidate_index, reference['layer']))
        if not inferred_matches:
            break
        _, candidate_index, layer_index = min(inferred_matches)
        candidate = unmatched.pop(candidate_index)
        candidate.update(layer=layer_index, layer_assignment='compatible_observed_peer_chain')
        nodes.append(candidate)
    audit['unmatched_observed_runs'] = [
        {'xy': node['xy'].tolist(), 'centre_z_m': node['centre']} for node in unmatched]
    parent = list(range(len(nodes)))
    audit['matched_observed_runs'] = [
        {'xy': node['xy'].tolist(), 'centre_z_m': node['centre'],
         'layer_index': node['layer'], 'initial_3d_component': node['core_component'],
         'layer_assignment': node.get('layer_assignment', 'nearest_compatible_gempy_layer')}
        for node in nodes]

    # A nearby hole in a different layer must not shrink the support radius
    # for this layer. Derive each layer's limit from its own control spacing,
    # retaining the configured physical cap and all vertical restrictions.
    layer_support = {}
    for layer_index in sorted({node['layer'] for node in nodes}):
        points = np.unique(np.asarray([node['xy'] for node in nodes
                                       if node['layer'] == layer_index]), axis=0)
        limit = support
        if len(points) >= 2:
            nearest = cKDTree(points).query(points, k=2)[0][:, 1]
            longest = float(minimum_spanning_tree(cdist(points, points)).data.max())
            limit = min(max_distance_m, max(2 * max(dx, dy),
                        2 * float(np.quantile(nearest, .9)), 1.25 * longest))
        layer_support[layer_index] = float(limit)
    audit['layer_max_distance_m'] = {str(k): v for k, v in layer_support.items()}
    audit['distance_policy'] = 'same_layer_control_spacing_with_configured_physical_cap'
    audit['longer_links_only_between_disconnected_xy_components'] = True

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    core_roots = {}
    for index, node in enumerate(nodes):
        if node['core_component']:
            key = (node['layer'], node['core_component'])
            if key in core_roots:
                parent[index] = root(core_roots[key])
            else:
                core_roots[key] = index
    edges = []
    for first, left in enumerate(nodes):
        for second in range(first + 1, len(nodes)):
            right = nodes[second]
            if left['layer'] != right['layer']:
                continue
            distance = float(np.linalg.norm(left['xy'] - right['xy']))
            vertical = abs(left['centre'] - right['centre'])
            left_peers = [node for node in nodes if node['layer'] == left['layer'] and
                          node['row'] == left['row'] and node['col'] == left['col']]
            right_peers = [node for node in nodes if node['layer'] == right['layer'] and
                           node['row'] == right['row'] and node['col'] == right['col']]
            if (vertical > min(abs(left['centre'] - peer['centre']) for peer in right_peers) + 1e-9 or
                    vertical > min(abs(right['centre'] - peer['centre']) for peer in left_peers) + 1e-9):
                continue
            if (0 < distance <= layer_support[left['layer']] and vertical <= vertical_tolerance_m and
                    vertical / distance <= max_slope):
                edges.append((distance, first, second))
    allowed = ~np.asarray(protected_gap, dtype=bool)
    if negative_mask is not None:
        negative = np.asarray(negative_mask, dtype=bool)
        if negative.shape != mask.shape:
            raise ValueError('Observed negative mask must match geometry')
        allowed &= ~negative | observed
    for name, invert in (('inference_domain_mask', False), ('padding_mask', True)):
        domain = voxel_meta.get(name)
        if domain is not None:
            domain = np.asarray(domain, dtype=bool)
            if domain.shape != mask.shape:
                raise ValueError(f'{name} must match lateral geometry')
            allowed &= ~domain if invert else domain
    mesh_y, mesh_x = np.meshgrid(y_coords, x_coords, indexing='ij')
    queries = np.stack([mesh_x, mesh_y], axis=-1)
    for distance, first, second in sorted(edges):
        if root(first) == root(second):
            continue
        left, right = nodes[first], nodes[second]
        if distance > support:
            xy_components, _ = label((mask | added).any(axis=0), np.ones((3, 3)))
            if (xy_components[left['row'], left['col']] ==
                    xy_components[right['row'], right['col']]):
                continue
        segment = right['xy'] - left['xy']
        fraction = np.sum((queries - left['xy']) * segment, axis=-1) / distance ** 2
        nearest = left['xy'] + np.clip(fraction, 0, 1)[..., None] * segment
        clipped_fraction = np.clip(fraction, 0., 1.)
        taper = 0.45 + 0.55 * np.sin(np.pi * clipped_fraction) ** 0.75
        local_width = width_m * taper
        footprint = ((fraction >= 0) & (fraction <= 1) &
                     (np.linalg.norm(queries - nearest, axis=-1) <= local_width))
        corridor = np.zeros_like(mask)
        half_span = .5 * (abs(segment[0]) * dx + abs(segment[1]) * dy) / distance ** 2
        for row, col in np.argwhere(footprint):
            portion = fraction[row, col]
            portions = np.clip([portion - half_span, portion + half_span], 0, 1)
            low = np.min((1 - portions) * (z_coords[left['start']] - dz / 2) + portions * (z_coords[right['start']] - dz / 2))
            high = np.max((1 - portions) * (z_coords[left['stop']] + dz / 2) + portions * (z_coords[right['stop']] + dz / 2))
            corridor[:, row, col] = ((z_coords + dz / 2 > low + 1e-9) &
                                     (z_coords - dz / 2 < high - 1e-9))
            for other_layer in np.flatnonzero(layer_present[:, row, col]):
                if other_layer != left['layer']:
                    low_index = layer_starts[other_layer, row, col]
                    high_index = layer_stops[other_layer, row, col]
                    corridor[max(0, low_index - 1):high_index + 2, row, col] = False
        corridor &= allowed
        connected, _ = label(mask | added | corridor, np.ones((3, 3, 3)))
        left_code = connected[left['start'], left['row'], left['col']]
        right_code = connected[right['start'], right['row'], right['col']]
        if not left_code or left_code != right_code:
            continue
        new = corridor & ~mask & ~added
        added |= new
        parent[root(second)] = root(first)
        audit['links'].append({'layer_index': left['layer'], 'distance_m': distance,
                               'layer_max_distance_m': layer_support[left['layer']],
                               'left_xy': left['xy'].tolist(), 'right_xy': right['xy'].tolist(),
                               'left_z_m': left['centre'], 'right_z_m': right['centre'],
                               'corridor_width_m': float(width_m),
                               'corridor_profile': 'rounded_taper_0.45_to_1.0_to_0.45',
                               'connectivity_check': 'three_dimensional_26_neighbors',
                               'added_voxels': int(new.sum())})
    audit.update(status='available', matched_runs=len(nodes), added_voxels=int(added.sum()),
                 inferred_columns=int(added.any(axis=0).sum()),
                 inferred_columns_xy=[[float(x_coords[col]), float(y_coords[row])]
                                      for row, col in np.argwhere(added.any(axis=0))])
    return added, audit
