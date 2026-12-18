"""共享体素网格的读取与坐标换算。

坐标约定（照抄 ``voxel_interp.build_voxel_grid`` 的权威定义）：
  - 数组轴序 ``(nz, ny, nx)``
  - ``origin`` 是网格**角点**（下界），不是第一个体素中心
  - 体素中心 = ``origin + spacing * (i + 0.5)``
  - 坐标单位米，UTM 投影坐标，Z 为绝对高程
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import (
    INFERENCE_ARTIFACT,
    SEMANTICS_ARTIFACT,
    VOXEL_ARTIFACT_ROOT,
    VOXEL_GRID_KEYS,
)


class VoxelArtifactMissing(FileNotFoundError):
    """该采区尚无体素产物（训练未完成时的正常情况，不是错误）。"""


def resolve_artifact_path(
    area_id: int,
    artifact: str = SEMANTICS_ARTIFACT,
    *,
    root: str | Path = VOXEL_ARTIFACT_ROOT,
) -> Path:
    """返回体素产物路径；不存在则抛 ``VoxelArtifactMissing``。"""
    path = Path(root) / f"area{int(area_id)}" / artifact
    if not path.is_file():
        raise VoxelArtifactMissing(f"体素产物不存在: {path}")
    return path


def available_artifacts(
    area_id: int, *, root: str | Path = VOXEL_ARTIFACT_ROOT
) -> list[str]:
    """列出某采区已存在的 npz 产物名。"""
    directory = Path(root) / f"area{int(area_id)}"
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.glob("*.npz"))


def load_voxel_meta_from_npz(path: str | Path) -> dict:
    """只读网格元数据（坐标、origin、spacing、shape），不载入任何体数据。"""
    path = Path(path)
    with np.load(path, allow_pickle=True) as data:
        missing = [key for key in VOXEL_GRID_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"{path.name} 缺少网格键 {missing}；现有键 {sorted(data.files)}")
        origin = np.asarray(data["origin"], dtype=np.float64).reshape(3)
        spacing = np.asarray(data["spacing"], dtype=np.float64).reshape(3)
        x_coords = np.asarray(data["x_coords"], dtype=np.float64).reshape(-1)
        y_coords = np.asarray(data["y_coords"], dtype=np.float64).reshape(-1)
        z_coords = np.asarray(data["z_coords"], dtype=np.float64).reshape(-1)
        shape = None
        for key in ("valid_mask", "probability_raw", "probability_binary"):
            if key in data.files:
                shape = tuple(np.asarray(data[key]).shape)
                break
    if shape is None:
        shape = (len(z_coords), len(y_coords), len(x_coords))
    expected = (len(z_coords), len(y_coords), len(x_coords))
    if shape != expected:
        raise ValueError(f"{path.name} shape {shape} 与坐标长度 {expected} 不一致")
    return {
        "path": str(path),
        "origin": origin,
        "spacing": spacing,
        "x_coords": x_coords,
        "y_coords": y_coords,
        "z_coords": z_coords,
        "shape": shape,
    }


def load_area_voxel_meta(
    area_id: int,
    *,
    root: str | Path = VOXEL_ARTIFACT_ROOT,
    artifact: str | None = None,
) -> dict:
    """载入某采区的体素网格元数据；语义产物优先，缺失时回退推理产物。"""
    if artifact is None:
        try:
            path = resolve_artifact_path(area_id, SEMANTICS_ARTIFACT, root=root)
        except VoxelArtifactMissing:
            path = resolve_artifact_path(area_id, INFERENCE_ARTIFACT, root=root)
    else:
        path = resolve_artifact_path(area_id, artifact, root=root)
    meta = load_voxel_meta_from_npz(path)
    meta["area_id"] = int(area_id)
    return meta


#: 语义产物中可用于建模的体数据键。
SEMANTICS_FIELDS = (
    "valid_mask",
    "probability_raw",
    "probability_binary",
    "target_observed_raw",
    "target_observed_fractional",
    "predicted_dominant_lithology",
    "lithology_probabilities",
)

#: 推理产物只带预测与掩膜。
INFERENCE_FIELDS = (
    "valid_mask",
    "probability_raw",
    "probability_binary",
)


def load_area_volume(
    area_id: int,
    *,
    root: str | Path = VOXEL_ARTIFACT_ROOT,
    fields: tuple[str, ...] | None = None,
) -> dict:
    """载入某采区的体数据子集。

    只读取 ``fields`` 里点名的数组——npz 是惰性的，不会把整档解压进内存。
    语义产物优先；缺失时回退推理产物并把真值字段记为 None。
    """
    try:
        path = resolve_artifact_path(area_id, SEMANTICS_ARTIFACT, root=root)
        source = "semantics"
    except VoxelArtifactMissing:
        path = resolve_artifact_path(area_id, INFERENCE_ARTIFACT, root=root)
        source = "inference"

    wanted = fields or (SEMANTICS_FIELDS if source == "semantics" else INFERENCE_FIELDS)
    out: dict = {"area_id": int(area_id), "source": source, "path": str(path)}
    with np.load(path, allow_pickle=True) as data:
        for key in wanted:
            out[key] = np.asarray(data[key]) if key in data.files else None
        if "metadata_json" in data.files:
            out["metadata_json"] = str(data["metadata_json"])
    out["voxel_meta"] = load_voxel_meta_from_npz(path)
    return out


def voxel_frame(probability, voxel_meta):
    import pandas as pd

    probability = np.asarray(probability)
    shape = probability.shape
    if probability.ndim != 3:
        raise ValueError('Voxel probability must be three-dimensional')
    depth, rows, columns = np.indices(shape)
    frame = pd.DataFrame({
        'x': np.asarray(voxel_meta['x_coords'])[columns.ravel()],
        'y': np.asarray(voxel_meta['y_coords'])[rows.ravel()],
        'z': np.asarray(voxel_meta['z_coords'])[depth.ravel()],
        'probability_raw': probability.ravel(),
    })
    for key in ('valid_mask', 'inference_domain_mask', 'padding_mask',
                'inference_support_mask', 'classification_eval_mask',
                'target_observed_raw', 'target_raw_any_overlap',
                'classification_observation_mask', 'observation_hole_index'):
        values = voxel_meta.get(key)
        if values is not None:
            values = np.asarray(values)
            if values.shape != shape:
                raise ValueError(f'{key} shape does not match voxel probability')
            frame[key] = values.ravel()
    return frame


GRADE_ARRAY_FIELDS = (
    'conditional_grade_pct', 'grade_std_pct', 'grade_ci95_low_pct',
    'grade_ci95_high_pct', 'expected_grade_pct',
    'predicted_conditional_grade_pct', 'predicted_grade_std_pct',
    'predicted_grade_ci95_low_pct', 'predicted_grade_ci95_high_pct',
    'predicted_expected_grade_pct', 'grade_valid_mask', 'grade_observed_mask',
    'grade_prediction_valid_mask', 'grade_prediction_extrapolated_mask',
)


def write_voxel_excel(path, probability, voxel_meta, area_id, grade_result=None):
    import pandas as pd
    import xlsxwriter

    frame = voxel_frame(probability, voxel_meta)
    if grade_result and grade_result.get('supported'):
        for key in GRADE_ARRAY_FIELDS:
            if key not in grade_result:
                continue
            values = np.asarray(grade_result[key])
            if values.shape != np.asarray(probability).shape:
                raise ValueError(f'{key} shape does not match voxel probability')
            frame[key] = values.ravel()
    with xlsxwriter.Workbook(str(path), {'constant_memory': True}) as workbook:
        sheet = workbook.add_worksheet(f'area{int(area_id)}_voxel_predictions')
        sheet.write_row(0, 0, list(frame.columns))
        for row_index, row in enumerate(frame.itertuples(index=False, name=None), start=1):
            sheet.write_row(row_index, 0, [None if pd.isna(value) else value for value in row])
    return Path(path)


def load_area_volume_from_excel(
    area_id: int,
    excel_path: str | Path,
    *,
    sheet_name: str | None = None,
) -> dict:
    """Rebuild an ACAWLR voxel volume from the exported Excel table.

    The Excel table is intentionally the only numerical input used by this
    loader.  It must contain one row per voxel and the columns ``x``, ``y``,
    ``z`` and ``probability_raw``; optional ``valid_mask`` and
    ``probability_binary`` columns are preserved when present.
    """
    import pandas as pd

    sheet = sheet_name or f"area{int(area_id)}_voxel_predictions"
    frame = pd.read_excel(excel_path, sheet_name=sheet)
    required = {"x", "y", "z", "probability_raw"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{sheet} 缺少三维体素字段: {sorted(missing)}")
    if frame[['x', 'y', 'z']].isna().any().any():
        raise ValueError(f'{sheet} contains missing coordinates')
    if frame.duplicated(['x', 'y', 'z']).any():
        raise ValueError(f'{sheet} contains duplicate voxel coordinates')

    coordinates = {
        axis: np.sort(pd.to_numeric(frame[axis], errors="coerce").dropna().unique())
        for axis in ("x", "y", "z")
    }
    if any(not len(values) for values in coordinates.values()):
        raise ValueError(f"{sheet} 坐标为空，无法恢复体素网格")
    x_coords, y_coords, z_coords = (coordinates[axis] for axis in ("x", "y", "z"))
    for axis, centers in coordinates.items():
        if len(centers) > 2 and not np.allclose(np.diff(centers), np.diff(centers)[0], rtol=0, atol=1e-6):
            raise ValueError(f'{sheet} has a nonuniform {axis} grid')
    shape = (len(z_coords), len(y_coords), len(x_coords))
    probability = np.full(shape, np.nan, dtype=np.float32)
    binary = np.zeros(shape, dtype=np.uint8)
    valid = np.zeros(shape, dtype=bool)

    x_index = {float(value): index for index, value in enumerate(x_coords)}
    y_index = {float(value): index for index, value in enumerate(y_coords)}
    z_index = {float(value): index for index, value in enumerate(z_coords)}
    x_values = pd.to_numeric(frame["x"], errors="coerce").to_numpy()
    y_values = pd.to_numeric(frame["y"], errors="coerce").to_numpy()
    z_values = pd.to_numeric(frame["z"], errors="coerce").to_numpy()
    ix = np.array([x_index[float(value)] for value in x_values], dtype=np.int64)
    iy = np.array([y_index[float(value)] for value in y_values], dtype=np.int64)
    iz = np.array([z_index[float(value)] for value in z_values], dtype=np.int64)
    probability[iz, iy, ix] = pd.to_numeric(
        frame["probability_raw"], errors="coerce").to_numpy(dtype=np.float32)
    if "probability_binary" in frame:
        binary[iz, iy, ix] = pd.to_numeric(
            frame["probability_binary"], errors="coerce").fillna(0).to_numpy(dtype=np.uint8)
    else:
        binary[iz, iy, ix] = (probability[iz, iy, ix] >= 0.30).astype(np.uint8)
    if "valid_mask" in frame:
        valid[iz, iy, ix] = pd.to_numeric(
            frame["valid_mask"], errors="coerce").fillna(0).to_numpy(dtype=bool)
    valid &= np.isfinite(probability)
    fields = {}
    for key in ('inference_domain_mask', 'padding_mask',
                'inference_support_mask', 'classification_eval_mask',
                'target_observed_raw', 'target_raw_any_overlap',
                'classification_observation_mask', 'observation_hole_index', *GRADE_ARRAY_FIELDS):
        if key in frame:
            grade_float = key in GRADE_ARRAY_FIELDS and not key.endswith('mask')
            initial = np.nan if grade_float else (-1 if key == 'observation_hole_index' else 0)
            values = np.full(shape, initial, dtype=np.float32)
            column = pd.to_numeric(frame[key], errors='coerce')
            values[iz, iy, ix] = (column if grade_float else column.fillna(0)).to_numpy()
            fields[key] = values.astype(bool) if key.endswith('mask') else values

    spacing = np.array([
        float(np.median(np.diff(x_coords))) if len(x_coords) > 1 else 1.0,
        float(np.median(np.diff(y_coords))) if len(y_coords) > 1 else 1.0,
        float(np.median(np.diff(z_coords))) if len(z_coords) > 1 else 1.0,
    ])
    origin = np.array([
        float(x_coords[0] - spacing[0] / 2),
        float(y_coords[0] - spacing[1] / 2),
        float(z_coords[0] - spacing[2] / 2),
    ])
    metadata = {
        'area_id': int(area_id), 'shape': shape, 'spacing': spacing, 'origin': origin,
        'x_coords': x_coords.astype(np.float64), 'y_coords': y_coords.astype(np.float64),
        'z_coords': z_coords.astype(np.float64), 'valid_mask': valid,
        'inference_domain_mask': np.isfinite(probability), **fields,
    }
    return {
        "area_id": int(area_id),
        "source": "excel",
        "path": str(excel_path),
        "sheet_name": sheet,
        "probability_raw": probability,
        "probability_binary": binary,
        "valid_mask": valid,
        "inference_domain_mask": np.isfinite(probability),
        **fields,
        'target_observed_raw': fields.get('target_observed_raw'),
        "voxel_meta": metadata,
    }


def voxel_centers(voxel_meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(x_coords, y_coords, z_coords)`` 体素中心（已是中心，无需再偏移）。"""
    return (
        np.asarray(voxel_meta["x_coords"], dtype=np.float64),
        np.asarray(voxel_meta["y_coords"], dtype=np.float64),
        np.asarray(voxel_meta["z_coords"], dtype=np.float64),
    )


def nearest_voxel_index(coords: np.ndarray, values: np.ndarray) -> np.ndarray:
    """把世界坐标映射到**最近的**体素中心索引。

    必须用最近邻而不是 ``searchsorted``：观测矿体常只有 2~12 m 厚，而网格列
    间距 50 m；孔位往往落在两列之间，用"右侧第一列"会引入最多一整列的偏移，
    在倾角 0.14 的面上就是 ~4 m 的垂向误差 —— 恰好一个体素层，足以把
    "模型是否穿过钻孔观测区间"的判定整体打翻。
    """
    coords = np.asarray(coords, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if coords.size == 0:
        raise ValueError("体素坐标为空")
    if coords.size == 1:
        return np.zeros_like(values, dtype=np.int64)
    step = float(np.median(np.diff(coords)))
    if step <= 0:
        step = float(coords.max() - coords.min()) or 1.0
    return np.clip(np.rint((values - coords[0]) / step).astype(np.int64),
                   0, coords.size - 1)


def z_tolerance_m(voxel_meta: dict) -> float:
    """比较用的一格垂向容差：观测矿体常薄于 dz，判定必须放开至少一个 dz。"""
    return float(np.asarray(voxel_meta["spacing"], dtype=np.float64)[2])


def world_to_index(xyz: np.ndarray, voxel_meta: dict) -> np.ndarray:
    """世界坐标 -> 体素索引（floor 口径，与 grade_data 的栅格化一致）。

    落在网格外的点返回 -1，便于调用方显式丢弃而不是就近吸附。
    """
    origin = np.asarray(voxel_meta["origin"], dtype=np.float64)
    spacing = np.asarray(voxel_meta["spacing"], dtype=np.float64)
    shape = np.asarray(voxel_meta["shape"], dtype=np.int64)
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    raw = np.floor((xyz - origin) / spacing).astype(np.int64)
    # shape 是 (nz,ny,nx)，而 xyz 是 (x,y,z)，故索引顺序需反过来比较。
    limits = np.array([shape[2], shape[1], shape[0]], dtype=np.int64)  # nx, ny, nz
    inside = np.all((raw >= 0) & (raw < limits[None, :]), axis=1)
    raw[~inside] = -1
    return raw


def voxel_volume(volume: np.ndarray, voxel_meta: dict) -> float:
    """给定布尔体，返回其体积（立方米）。"""
    spacing = np.asarray(voxel_meta["spacing"], dtype=np.float64)
    return float(np.count_nonzero(volume)) * float(np.prod(spacing))


def build_fallback_voxel_meta(
    area_id: int,
    z_range: tuple[float, float],
    *,
    plot_bounds: dict | None = None,
    voxel_config: dict | None = None,
) -> dict | None:
    """体素产物缺失时，用成图范围 + 体素配置合成一个共享网格。

    这样即使某个采区还没跑出体素预测（训练进行中），真实矿体与钻井岩性
    依然能建模并落到一个确定的网格上——只是缺少体素侧的对比对象。

    Args:
        z_range: ``(z_min, z_max)``，通常取该区钻孔对象的 z 包围盒外扩。
        plot_bounds: ``{area_id: {'x_range': (...), 'y_range': (...)}}``；
            None 时惰性从 ``run_example.AREA_PLOT_BOUNDS`` 取。
        voxel_config: ``{area_id: {'voxel_size_m': (dx, dy, dz)}}``；
            None 时从 ``voxel_prediction_config.AREA_VOXEL_CONFIG`` 取。

    Returns:
        与 ``load_area_voxel_meta`` 同构的字典；该采区无配置时返回 None。
    """
    if plot_bounds is None:
        from ..run_example import AREA_PLOT_BOUNDS  # noqa: PLC0415 - 惰性：该模块导入较重
        plot_bounds = AREA_PLOT_BOUNDS
    if voxel_config is None:
        from ..voxel_prediction_config import AREA_VOXEL_CONFIG  # noqa: PLC0415
        voxel_config = AREA_VOXEL_CONFIG

    bounds = plot_bounds.get(int(area_id))
    config = voxel_config.get(int(area_id))
    if not bounds or not config:
        return None
    dx, dy, dz = (float(v) for v in config["voxel_size_m"])
    x0, x1 = (float(v) for v in bounds["x_range"])
    y0, y1 = (float(v) for v in bounds["y_range"])
    z0, z1 = float(min(z_range)), float(max(z_range))

    nx = max(1, int(np.ceil((x1 - x0) / dx)))
    ny = max(1, int(np.ceil((y1 - y0) / dy)))
    nz = max(1, int(np.ceil((z1 - z0) / dz)))
    origin = np.array([x0, y0, z0], dtype=np.float64)
    spacing = np.array([dx, dy, dz], dtype=np.float64)
    x_coords = x0 + dx * (np.arange(nx) + 0.5)
    y_coords = y0 + dy * (np.arange(ny) + 0.5)
    z_coords = z0 + dz * (np.arange(nz) + 0.5)
    return {
        "path": "(synthetic: 体素产物缺失, 由成图范围+体素配置合成)",
        "synthetic": True,
        "area_id": int(area_id),
        "origin": origin,
        "spacing": spacing,
        "x_coords": x_coords,
        "y_coords": y_coords,
        "z_coords": z_coords,
        "shape": (nz, ny, nx),
    }


__all__ = [
    "VoxelArtifactMissing",
    "resolve_artifact_path",
    "available_artifacts",
    "load_voxel_meta_from_npz",
    "load_area_voxel_meta",
    "load_area_volume",
    "voxel_centers",
    "nearest_voxel_index",
    "z_tolerance_m",
    "world_to_index",
    "voxel_volume",
    "build_fallback_voxel_meta",
    "SEMANTICS_FIELDS",
    "INFERENCE_FIELDS",
]
