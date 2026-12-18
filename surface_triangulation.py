"""Boundary-preserving triangulation of simple concave orebody footprints."""

import numpy as np


def cross_xy(first, second):
    return first[0] * second[1] - first[1] * second[0]


def triangulate_ring(ring, interior_points=(), max_edge_m=None):
    ring = np.asarray(ring, dtype=float)
    if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3 or not np.isfinite(ring).all():
        raise ValueError('finite simple polygon required')
    local = ring - ring[0]
    scale = max(float(np.ptp(local, axis=0).max()), 1.)
    tolerance = scale ** 2 * 1e-12
    for first in range(len(local)):
        first_next = (first + 1) % len(local)
        for second in range(first + 1, len(local)):
            second_next = (second + 1) % len(local)
            if len({first, first_next, second, second_next}) < 4:
                continue
            start, stop = local[first], local[first_next]
            other_start, other_stop = local[second], local[second_next]
            sides = [cross_xy(stop - start, other_start - start),
                     cross_xy(stop - start, other_stop - start),
                     cross_xy(other_stop - other_start, start - other_start),
                     cross_xy(other_stop - other_start, stop - other_start)]
            if sides[0] * sides[1] < -tolerance ** 2 and sides[2] * sides[3] < -tolerance ** 2:
                raise ValueError('self-intersecting polygon boundary')
    if max_edge_m is not None:
        if not np.isfinite(max_edge_m) or max_edge_m <= 0:
            raise ValueError('positive max_edge_m required')
        if np.linalg.norm(np.roll(local, -1, axis=0) - local, axis=1).max() > max_edge_m * (1. + 1e-9):
            raise ValueError('boundary_edge_exceeds_limit')
    signed_area = sum(cross_xy(local[index], local[(index + 1) % len(local)])
                      for index in range(len(local))) / 2.
    if abs(signed_area) <= tolerance:
        raise ValueError('zero area polygon')
    remaining = list(range(len(ring)))
    if signed_area < 0:
        remaining.reverse()
    triangles = []
    while len(remaining) > 3:
        found = False
        for position, middle in enumerate(remaining):
            first, last = remaining[position - 1], remaining[(position + 1) % len(remaining)]
            corners = local[[first, middle, last]]
            if cross_xy(corners[1] - corners[0], corners[2] - corners[0]) <= tolerance:
                continue
            other = [index for index in remaining if index not in (first, middle, last)]
            inside = False
            for index in other:
                point = local[index]
                sides = [cross_xy(corners[(edge + 1) % 3] - corners[edge], point - corners[edge])
                         for edge in range(3)]
                if min(sides) >= -tolerance:
                    inside = True
                    break
            if inside:
                continue
            triangles.append([first, middle, last])
            remaining.pop(position)
            found = True
            break
        if not found:
            raise ValueError('polygon is not a valid simple triangulable ring')
    triangles.append(remaining)
    points = list(local)

    def insert_query(query):
        nonlocal triangles
        if min(np.linalg.norm(np.asarray(points) - query, axis=1)) <= scale * 1e-10:
            return False
        selected = []
        for index, triangle in enumerate(triangles):
            corners = np.asarray(points)[triangle]
            sides = [cross_xy(corners[(edge + 1) % 3] - corners[edge], query - corners[edge])
                     for edge in range(3)]
            if min(sides) >= -tolerance:
                selected.append(index)
        if not selected:
            return False
        new_index = len(points)
        points.append(query)
        replacements = []
        for index in selected:
            triangle = triangles[index]
            for edge in range(3):
                first, last = triangle[edge], triangle[(edge + 1) % 3]
                if cross_xy(points[last] - points[first], query - points[first]) > tolerance:
                    replacements.append([first, last, new_index])
        triangles = [triangle for index, triangle in enumerate(triangles) if index not in selected] + replacements
        return True

    for query in np.asarray(interior_points, dtype=float).reshape(-1, 2):
        insert_query(query - ring[0])
    if max_edge_m is not None:
        for iteration in range(10000):
            triangle_points = np.asarray(points)[np.asarray(triangles)]
            edge_vectors = np.roll(triangle_points, -1, axis=1) - triangle_points
            lengths = np.linalg.norm(edge_vectors, axis=2)
            triangle_index, edge_index = np.unravel_index(np.argmax(lengths), lengths.shape)
            if lengths[triangle_index, edge_index] <= max_edge_m * (1. + 1e-9):
                break
            triangle = triangles[triangle_index]
            midpoint = (points[triangle[edge_index]] + points[triangle[(edge_index + 1) % 3]]) / 2.
            if not insert_query(midpoint):
                raise ValueError('unable to refine internal surface edge')
        else:
            raise ValueError('surface edge refinement did not converge')
    return np.asarray(points) + ring[0], np.asarray(triangles, dtype=np.int32)
