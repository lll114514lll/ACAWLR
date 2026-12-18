"""Post-inference geo_mask from GemPy Sheet10/11 layers and source Sheet1 intervals.

Sheet10/11 anchors the layer position. Source Sheet1 positive mineralization
intervals contribute observed thickness and are retained at their actual XY/Z,
including columns outside the GemPy footprint. Default thickness source weights
are Sheet10/11=0.6 and Sheet1=0.4; exact evidence is never weighted away.
Same-object bounded XY-gap interpolation preserves separate vertical layers.
No probability, prior, Sheet7 score or training target supplies source evidence.
The resulting mask is observation-conditioned, not independent evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: 写到每个采区目录下的产物文件名。
GEO_MASK_ARTIFACT = "gempy_stratiform_geo_mask.npz"

DEFAULT_Z_BUFFER_M = 5.0
DEFAULT_IDW_POWER = 2.0
DEFAULT_IDW_NEIGHBOURS = 8
DEFAULT_LATERAL_GAP_M = 100.0
DEFAULT_MIN_VERTICAL_GAP_M = 5.0
GEO_MASK_SCHEMA_VERSION = 4


def _column_extent(labels: np.ndarray, z_coords: np.ndarray):
    """每个 (y, x) 列上标签体的顶、底高程；无标签的列为 NaN。"""
    present = labels.any(axis=0)
    nz = labels.shape[0]
    first = np.argmax(labels, axis=0)
    last = nz - 1 - np.argmax(labels[::-1], axis=0)
    z_lo = np.where(present, np.minimum(z_coords[first], z_coords[last]), np.nan)
    z_hi = np.where(present, np.maximum(z_coords[first], z_coords[last]), np.nan)
    return present, z_lo, z_hi


def observed_thickness_map(target: np.ndarray, dz: float) -> np.ndarray:
    """每列实测矿化体素累计厚度（米）；无矿化的列为 NaN。"""
    target = np.asarray(target) > 0
    thickness = target.sum(axis=0).astype(np.float64) * float(dz)
    return np.where(target.any(axis=0), thickness, np.nan)


def _vertical_runs(column: np.ndarray) -> list[tuple[int, int]]:
    """Return contiguous true runs as inclusive ``(start, stop)`` indices."""
    indices = np.flatnonzero(np.asarray(column, dtype=bool))
    if not len(indices):
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    groups = np.split(indices, breaks)
    return [(int(group[0]), int(group[-1])) for group in groups]


def _layer_run_maps(labels: np.ndarray, z_coords: np.ndarray, dz: float):
    """Keep object identity and separated runs when layers pinch out locally."""
    _, n_rows, n_columns = labels.shape
    records = {}
    for row_index in range(n_rows):
        for column_index in range(n_columns):
            column = labels[:, row_index, column_index]
            for object_id in np.unique(column[column > 0]):
                for run_index, (start, stop) in enumerate(_vertical_runs(column == object_id)):
                    records.setdefault((int(object_id), run_index), []).append(
                        (row_index, column_index, start, stop))
    shape = (len(records), n_rows, n_columns)
    present = np.zeros(shape, dtype=bool)
    starts = np.full(shape, -1, dtype=np.int32)
    stops = np.full(shape, -1, dtype=np.int32)
    centres = np.full(shape, np.nan, dtype=np.float64)
    thickness = np.full(shape, np.nan, dtype=np.float64)
    for layer_index, object_key in enumerate(sorted(records)):
        for row_index, column_index, start, stop in records[object_key]:
            present[layer_index, row_index, column_index] = True
            starts[layer_index, row_index, column_index] = start
            stops[layer_index, row_index, column_index] = stop
            centres[layer_index, row_index, column_index] = (z_coords[start] + z_coords[stop]) / 2.0
            thickness[layer_index, row_index, column_index] = (stop - start + 1) * dz
    return present, starts, stops, centres, thickness


def _connect_layer_surfaces(present, starts, stops, centres, thickness,
                            x_coords, y_coords, z_coords, dz, lateral_gap_m):
    """Fill short same-layer XY gaps using interpolated top and bottom surfaces."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.ndimage import binary_closing
    from scipy.spatial import QhullError, cKDTree

    if lateral_gap_m <= 0 or len(x_coords) < 2 or len(y_coords) < 2:
        return 0
    dx = float(np.median(np.diff(x_coords)))
    dy = float(np.median(np.diff(y_coords)))
    radius_x = int(np.ceil(lateral_gap_m / dx))
    radius_y = int(np.ceil(lateral_gap_m / dy))
    offsets_y, offsets_x = np.meshgrid(
        np.arange(-radius_y, radius_y + 1) * dy,
        np.arange(-radius_x, radius_x + 1) * dx, indexing='ij')
    structure = offsets_x ** 2 + offsets_y ** 2 <= lateral_gap_m ** 2
    added_columns = 0
    for layer_index in range(len(present)):
        footprint = present[layer_index]
        known_rows, known_columns = np.where(footprint)
        if len(known_rows) < 3:
            continue
        candidates = binary_closing(footprint, structure=structure) & ~footprint
        query_rows, query_columns = np.where(candidates)
        if not len(query_rows):
            continue
        known_xy = np.column_stack([x_coords[known_columns], y_coords[known_rows]])
        query_xy = np.column_stack([x_coords[query_columns], y_coords[query_rows]])
        bounds = np.column_stack([starts[layer_index][footprint], stops[layer_index][footprint]])
        try:
            interpolated = LinearNDInterpolator(known_xy, bounds, fill_value=np.nan)(query_xy)
        except QhullError:
            continue
        accepted = np.isfinite(interpolated).all(axis=1)
        accepted &= cKDTree(known_xy).query(query_xy)[0] <= lateral_gap_m
        for query_index in np.flatnonzero(accepted):
            row_index = query_rows[query_index]
            column_index = query_columns[query_index]
            start, stop = np.rint(interpolated[query_index]).astype(int)
            if start > stop:
                continue
            others = np.flatnonzero(present[:, row_index, column_index])
            if any(start <= stops[other, row_index, column_index] and
                   stop >= starts[other, row_index, column_index] for other in others):
                continue
            present[layer_index, row_index, column_index] = True
            starts[layer_index, row_index, column_index] = start
            stops[layer_index, row_index, column_index] = stop
            centres[layer_index, row_index, column_index] = (z_coords[start] + z_coords[stop]) / 2.
            thickness[layer_index, row_index, column_index] = (stop - start + 1) * dz
            added_columns += 1
    return added_columns


def _observed_layer_thickness(target: np.ndarray, layer_present: np.ndarray,
                              layer_centres: np.ndarray, z_coords: np.ndarray,
                              dz: float) -> np.ndarray:
    """Assign the thickest observed contiguous run to its nearest local layer."""
    n_layers, n_rows, n_columns = layer_present.shape
    result = np.full((n_layers, n_rows, n_columns), np.nan, dtype=np.float64)
    for row_index in range(n_rows):
        for column_index in range(n_columns):
            candidates = np.flatnonzero(layer_present[:, row_index, column_index])
            if not len(candidates):
                continue
            for start, stop in _vertical_runs(target[:, row_index, column_index]):
                centre = (z_coords[start] + z_coords[stop]) / 2.0
                layer = candidates[np.argmin(np.abs(
                    layer_centres[candidates, row_index, column_index] - centre))]
                value = (stop - start + 1) * dz
                if not np.isfinite(result[layer, row_index, column_index]):
                    result[layer, row_index, column_index] = value
                else:
                    result[layer, row_index, column_index] = max(
                        result[layer, row_index, column_index], value)
    return result


def _idw_fill(values: np.ndarray, x_coords: np.ndarray, y_coords: np.ndarray,
              where: np.ndarray, *, power: float, neighbours: int) -> np.ndarray:
    """把 ``values`` 中有限的列按反距离插值到 ``where`` 为真的列。"""
    from scipy.spatial import cKDTree

    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
    known = np.isfinite(values)
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if not known.any():
        return out
    tree = cKDTree(np.column_stack([xx[known], yy[known]]))
    query = np.column_stack([xx[where], yy[where]])
    k = int(min(neighbours, known.sum()))
    dist, idx = tree.query(query, k=k)
    dist = np.asarray(dist, dtype=np.float64).reshape(len(query), k)
    idx = np.asarray(idx).reshape(len(query), k)
    weights = 1.0 / np.maximum(dist, 1e-6) ** float(power)
    known_values = values[known]
    out[where] = (weights * known_values[idx]).sum(axis=1) / weights.sum(axis=1)
    return out


def build_stratiform_geo_mask(
    gempy_labels: np.ndarray,
    target_observed: np.ndarray | None,
    voxel_meta: dict,
    *,
    z_buffer_m: float = DEFAULT_Z_BUFFER_M,
    idw_power: float = DEFAULT_IDW_POWER,
    idw_neighbours: int = DEFAULT_IDW_NEIGHBOURS,
    lateral_gap_m: float = DEFAULT_LATERAL_GAP_M,
    min_vertical_gap_m: float = DEFAULT_MIN_VERTICAL_GAP_M,
    sheet10_11_weight: float = 0.6,
    sheet1_weight: float = 0.4,
    observed_lateral_max_m: float = 0.,
    observed_lateral_width_m: float = 50.,
    observed_lateral_vertical_m: float = 60.,
    observed_lateral_slope: float = .2,
    observed_negative_mask: np.ndarray | None = None,
    xy_extension_m: float = 0.,
) -> dict:
    """组合 GemPy 层位与实测厚度，生成 (z, y, x) 布尔掩膜。

    Args:
        gempy_labels: GemPy 真实矿体回栅格化的标签体，非 0 即层内。
        target_observed: 真值体素（>0 为矿化）；None 时只用 GemPy 层厚。
        voxel_meta: 需含 ``x_coords`` / ``y_coords`` / ``z_coords`` / ``spacing``。
    """
    object_labels = np.asarray(gempy_labels)
    if (not np.isfinite(object_labels).all() or np.any(object_labels < 0) or
            np.any(object_labels != np.floor(object_labels))):
        raise ValueError('GemPy object labels must be finite nonnegative integers')
    labels = object_labels > 0
    if labels.ndim != 3:
        raise ValueError(f"gempy_labels 必须是 3D，得到 {labels.shape}")
    x_coords = np.asarray(voxel_meta["x_coords"], dtype=np.float64)
    y_coords = np.asarray(voxel_meta["y_coords"], dtype=np.float64)
    z_coords = np.asarray(voxel_meta["z_coords"], dtype=np.float64)
    if labels.shape != (len(z_coords), len(y_coords), len(x_coords)):
        raise ValueError(f"gempy_labels shape {labels.shape} 与坐标长度不一致")
    dz = float(np.asarray(voxel_meta["spacing"], dtype=np.float64).reshape(3)[2])
    parameters = [dz, z_buffer_m, idw_power, idw_neighbours, lateral_gap_m, min_vertical_gap_m, xy_extension_m,
                  observed_lateral_max_m, observed_lateral_width_m,
                  observed_lateral_vertical_m, observed_lateral_slope]
    if (not np.isfinite(parameters).all() or dz <= 0 or z_buffer_m < 0 or
            idw_power <= 0 or idw_neighbours < 1 or int(idw_neighbours) != idw_neighbours or
            lateral_gap_m < 0 or min_vertical_gap_m < 0 or observed_lateral_max_m < 0 or xy_extension_m < 0 or
            min(observed_lateral_width_m, observed_lateral_vertical_m, observed_lateral_slope) <= 0):
        raise ValueError('invalid stratiform mask spacing or support parameters')
    source_weights = np.asarray([sheet10_11_weight, sheet1_weight], dtype=float)
    if not np.isfinite(source_weights).all() or (source_weights <= 0).any():
        raise ValueError('Sheet10/11 and Sheet1 source weights must be positive and finite')
    source_weights /= source_weights.sum()
    for axis in (x_coords, y_coords, z_coords):
        if axis.ndim != 1 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
            raise ValueError('stratiform coordinates must be finite increasing axes')

    layer_present, layer_starts, layer_stops, layer_centres, layer_thickness = \
        _layer_run_maps(object_labels, z_coords, dz)
    lateral_columns = _connect_layer_surfaces(
        layer_present, layer_starts, layer_stops, layer_centres, layer_thickness,
        x_coords, y_coords, z_coords, dz, lateral_gap_m)
    footprint = layer_present.any(axis=0)
    centre_sum = np.nansum(layer_centres, axis=0)
    centre = np.full(footprint.shape, np.nan)
    np.divide(centre_sum, layer_present.sum(axis=0), out=centre, where=footprint)
    gempy_thickness = np.nansum(layer_thickness, axis=0)
    gempy_thickness[~footprint] = np.nan

    observed = None
    target = None
    observed_filled = np.full(layer_thickness.shape, np.nan)
    if target_observed is not None:
        target = np.asarray(target_observed) > 0
        if target.shape != labels.shape:
            raise ValueError(f"target_observed shape {target.shape} != {labels.shape}")
        observed = observed_thickness_map(target, dz)
        observed_layers = _observed_layer_thickness(
            target, layer_present, layer_centres, z_coords, dz)
        for layer in range(layer_present.shape[0]):
            observed_filled[layer] = _idw_fill(
                observed_layers[layer], x_coords, y_coords, layer_present[layer],
                power=idw_power, neighbours=idw_neighbours)

    combined_thickness = (source_weights[0] * layer_thickness +
                          source_weights[1] * observed_filled)
    band_layers = np.fmax(layer_thickness, combined_thickness)
    extra_half = np.where(
        layer_present,
        0.5 * np.fmax(band_layers - layer_thickness, 0.0) + float(z_buffer_m),
        0.0)
    radius = np.ceil(extra_half / dz - 1e-6).astype(np.int64)
    mask = np.zeros_like(labels, dtype=bool)
    for layer in range(layer_present.shape[0]):
        for row_index, column_index in zip(*np.where(layer_present[layer])):
            start = max(0, int(layer_starts[layer, row_index, column_index] -
                               radius[layer, row_index, column_index]))
            stop = min(labels.shape[0] - 1,
                       int(layer_stops[layer, row_index, column_index] +
                           radius[layer, row_index, column_index]))
            mask[start:stop + 1, row_index, column_index] = True
    gap_mask = np.zeros_like(mask)
    minimum_gap_voxels = max(1, int(np.ceil(min_vertical_gap_m / dz)))
    for row_index, column_index in zip(*np.where(footprint)):
        ordered = sorted((int(layer_starts[layer, row_index, column_index]),
                          int(layer_stops[layer, row_index, column_index]))
                         for layer in np.flatnonzero(layer_present[:, row_index, column_index]))
        for (_, lower_stop), (upper_start, _) in zip(ordered, ordered[1:]):
            gap_length = upper_start - lower_stop - 1
            if gap_length <= 0:
                continue
            width = min(gap_length, minimum_gap_voxels)
            gap_start = lower_stop + 1 + (gap_length - width) // 2
            gap_mask[gap_start:gap_start + width, row_index, column_index] = True
    mask &= ~gap_mask
    n_observed_outside_layer = 0
    observed_gap_voxels = 0
    if target is not None:
        n_observed_outside_layer = int((target & ~mask).sum())
        observed_gap_voxels = int((target & gap_mask).sum())
        mask |= target

    from .sheet1_lateral import connect_observed_layers
    inferred, lateral_audit = connect_observed_layers(
        mask, target, layer_present, layer_starts, layer_stops, voxel_meta, gap_mask,
        observed_lateral_max_m, observed_lateral_width_m, observed_lateral_vertical_m,
        observed_lateral_slope, observed_negative_mask)
    mask |= inferred
    from .xy_extension import extend_column_profiles
    extension, extension_audit = extend_column_profiles(
        mask, voxel_meta, xy_extension_m if layer_present.any() else 0.,
        negative_mask=observed_negative_mask)
    extension_audit['configured_radius_m'] = float(xy_extension_m)
    extension_audit['requires_supported_gempy_layer'] = True
    mask |= extension

    combined_footprint = mask.any(axis=0)
    observed_only = combined_footprint & ~footprint
    centre[combined_footprint] = np.divide(
        (mask * z_coords[:, None, None]).sum(axis=0)[combined_footprint],
        mask.sum(axis=0)[combined_footprint])

    def _stat(arr):
        values = arr[np.isfinite(arr)]
        if not values.size:
            return None
        return {"median": float(np.median(values)), "p90": float(np.quantile(values, 0.9)),
                "max": float(values.max())}

    details = {
        "schema_version": GEO_MASK_SCHEMA_VERSION,
        "geometry_policy": "same_object_xy_connection_separate_vertical_layers",
        "source": "gempy_Sheet10_11_layers + Sheet1_observed_intervals" if target is not None
                  else "gempy_Sheet10_11_layers_only",
        "source_weights": {"Sheet10_11": float(source_weights[0]), "Sheet1": float(source_weights[1])},
        "fusion_rule": "weighted_layer_thickness_with_full_GemPy_and_observed_anchor_retention",
        "source_weights_change_model_probabilities": False,
        "z_buffer_m": float(z_buffer_m),
        "idw_power": float(idw_power),
        "idw_neighbours": int(idw_neighbours),
        "footprint_columns": int(combined_footprint.sum()),
        "gempy_footprint_columns": int(footprint.sum()),
        "observed_only_columns": int(observed_only.sum()),
        "vertical_layers": int(layer_present.shape[0]),
        "preserves_vertical_gaps": observed_gap_voxels == 0,
        "lateral_gap_m": float(lateral_gap_m),
        "lateral_interpolated_columns": int(lateral_columns),
        "min_vertical_gap_m": float(min_vertical_gap_m),
        "protected_gap_voxels": int(gap_mask.sum()),
        "observed_voxels_in_protected_gap": observed_gap_voxels,
        "mask_voxels": int(mask.sum()),
        "gempy_voxels": int(labels.sum()),
        "gempy_thickness_m": _stat(gempy_thickness),
        "observed_thickness_m": _stat(observed) if observed is not None else None,
        "band_thickness_m": _stat(np.where(combined_footprint, mask.sum(axis=0) * dz, np.nan)),
        "observed_voxels_outside_gempy_band_retained": n_observed_outside_layer,
        "uses_targets": target_observed is not None,
        "observed_lateral_connection": lateral_audit,
        "xy_extension": extension_audit,
        "role": "post_inference_constraint_only",
    }
    return {"mask": mask,
            "band_thickness_m": np.where(combined_footprint, mask.sum(axis=0) * dz, np.nan).astype(np.float32),
            "centre_z_m": centre.astype(np.float32), "details": details,
            "inferred_lateral_mask": inferred}


def save_geo_mask(path: str | Path, result: dict, voxel_meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, geo_mask=result["mask"],
        band_thickness_m=result["band_thickness_m"],
        centre_z_m=result["centre_z_m"],
        x_coords=np.asarray(voxel_meta["x_coords"], dtype=np.float64),
        y_coords=np.asarray(voxel_meta["y_coords"], dtype=np.float64),
        z_coords=np.asarray(voxel_meta["z_coords"], dtype=np.float64),
        spacing=np.asarray(voxel_meta["spacing"], dtype=np.float64),
        metadata_json=json.dumps(result["details"], ensure_ascii=False))
    return path


def load_geo_mask_for(path: str | Path, target_shape, x_coords, y_coords, z_coords):
    """读取 geo_mask 并对齐到 ``target_shape``（末端 padding 补 False）。

    坐标前缀必须一致，否则返回 ``(None, reason)``，调用方应重建或跳过地质主图。
    """
    path = Path(path)
    if not path.is_file():
        return None, "missing_geo_mask_artifact"
    with np.load(path, allow_pickle=True) as data:
        mask = np.asarray(data["geo_mask"], dtype=bool)
        coords = [np.asarray(data[k], dtype=np.float64) for k in ("z_coords", "y_coords", "x_coords")]
        details = json.loads(str(data["metadata_json"])) if "metadata_json" in data.files else {}
    target_shape = tuple(int(v) for v in target_shape)
    if len(target_shape) != 3 or mask.ndim != 3 or any(length <= 0 for length in target_shape):
        return None, 'geo_mask and target shape must be positive 3-D grids'
    if any(m > t for m, t in zip(mask.shape, target_shape)):
        return None, f"geo_mask shape {mask.shape} larger than {target_shape}"
    for axis_index, (name, ref, got) in enumerate(zip(
            ("z", "y", "x"), (z_coords, y_coords, x_coords), coords)):
        ref = np.asarray(ref, dtype=np.float64).reshape(-1)
        if (got.ndim != 1 or len(got) == 0 or len(got) > mask.shape[axis_index] or
                len(ref) > target_shape[axis_index] or len(ref) < len(got) or
                not np.isfinite(got).all() or not np.isfinite(ref).all() or
                not np.allclose(ref[:len(got)], got, atol=1e-3, rtol=0)):
            return None, f"geo_mask {name}_coords mismatch"
    padded = np.zeros(target_shape, dtype=bool)
    padded[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
    details = dict(details, path=str(path))
    return padded, details


__all__ = [
    "GEO_MASK_ARTIFACT",
    "observed_thickness_map",
    "build_stratiform_geo_mask",
    "save_geo_mask",
    "load_geo_mask_for",
]
