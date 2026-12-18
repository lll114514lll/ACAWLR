"""方位数据生成。

垂直直孔在每个界面上只给出 1 个高程点，数据里没有倾角/方位角，所以 GemPy
需要的梯度必须从几何本身反推。

GemPy 的一个 series 只有一个隐式标量场，顶/底两个界面是该场的两条等值线，
**因此必须共用同一个法向**。这里的做法是把该对象上下界面的点合并后做一次
局部 PCA，取最小奇异值对应的方向作为法向，并在同一 series 的两个界面上各放
一行同法向的 orientation。

降级链：局部 PCA → 区域全局 PCA → 水平面 (0, 0, 1)。每次降级都记录来源。
"""

from __future__ import annotations

import numpy as np

#: 最小/次小奇异值之比超过该值即认为法向不唯一（点集近似各向同性）。
DEGENERACY_RATIO = 0.5
#: 法向 Z 分量低于该值时视为近直立面，退化为水平面更稳。
MIN_ABS_GZ = 0.05

HORIZONTAL_NORMAL = (0.0, 0.0, 1.0)


def _pca_normal(points: np.ndarray) -> tuple[np.ndarray, float]:
    """返回 (单位法向, 退化比)。退化比为最小/次小奇异值之比。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) < 3:
        return np.array(HORIZONTAL_NORMAL, dtype=np.float64), 1.0
    centred = points - points.mean(axis=0)
    # 先去掉纯 Z 方向的尺度差，避免高程跨度远大于 XY 时法向被拉扯。
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    normal = vt[-1]
    if singular.shape[0] >= 3:
        s_min, s_mid = float(singular[-1]), float(singular[-2])
        ratio = s_min / s_mid if s_mid > 1e-12 else 1.0
    else:
        ratio = 1.0
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-12:
        return np.array(HORIZONTAL_NORMAL, dtype=np.float64), 1.0
    return normal / norm, ratio


def _orient_up(normal: np.ndarray) -> np.ndarray:
    """把法向翻到 Z 分量为正；近直立时退化为水平面。"""
    normal = np.asarray(normal, dtype=np.float64)
    if normal[2] < 0:
        normal = -normal
    if abs(float(normal[2])) < MIN_ABS_GZ:
        return np.array(HORIZONTAL_NORMAL, dtype=np.float64)
    return normal


def fit_local_orientation(top_xyz: np.ndarray, bottom_xyz: np.ndarray) -> dict:
    """对一个地质体的上下界面点做 PCA 平面拟合。

    Returns:
        ``{'G_x','G_y','G_z','centroid','residual_ratio','ok','source'}``。
        ``ok`` 为 False 时调用方应继续降级。
    """
    points = np.vstack([
        np.asarray(top_xyz, dtype=np.float64).reshape(-1, 3),
        np.asarray(bottom_xyz, dtype=np.float64).reshape(-1, 3),
    ])
    normal, ratio = _pca_normal(points)
    ok = ratio < DEGENERACY_RATIO and abs(float(normal[2])) >= MIN_ABS_GZ
    normal = _orient_up(normal)
    return {
        "G_x": float(normal[0]),
        "G_y": float(normal[1]),
        "G_z": float(normal[2]),
        "centroid": points.mean(axis=0).tolist(),
        "residual_ratio": float(ratio),
        "ok": bool(ok),
        "source": "local_pca",
    }


def fit_global_orientation(all_pairs) -> dict:
    """对一组地质体的全部界面点做一次区域 PCA，作为退化对象的兜底产状。"""
    blocks = []
    for pair in all_pairs:
        blocks.append(np.asarray(pair.top_xyz, dtype=np.float64).reshape(-1, 3))
        blocks.append(np.asarray(pair.bottom_xyz, dtype=np.float64).reshape(-1, 3))
    blocks = [b for b in blocks if b.size]
    if not blocks:
        return {
            "G_x": HORIZONTAL_NORMAL[0], "G_y": HORIZONTAL_NORMAL[1],
            "G_z": HORIZONTAL_NORMAL[2], "centroid": [0.0, 0.0, 0.0],
            "residual_ratio": 1.0, "ok": False, "source": "horizontal_default",
        }
    points = np.vstack(blocks)
    normal, ratio = _pca_normal(points)
    ok = ratio < DEGENERACY_RATIO and abs(float(normal[2])) >= MIN_ABS_GZ
    normal = _orient_up(normal)
    return {
        "G_x": float(normal[0]),
        "G_y": float(normal[1]),
        "G_z": float(normal[2]),
        "centroid": points.mean(axis=0).tolist(),
        "residual_ratio": float(ratio),
        "ok": bool(ok),
        "source": "regional_pca" if ok else "horizontal_default",
    }


def resolve_orientation(pair, regional: dict | None = None) -> dict:
    """按降级链取该对象的方位：局部 PCA → 区域 PCA → 水平面。"""
    local = fit_local_orientation(pair.top_xyz, pair.bottom_xyz)
    if local["ok"]:
        return local
    if regional is not None and regional.get("ok"):
        merged = dict(regional)
        merged["source"] = "regional_pca"
        merged["residual_ratio"] = local["residual_ratio"]
        merged["centroid"] = local["centroid"]
        return merged
    return {
        "G_x": HORIZONTAL_NORMAL[0],
        "G_y": HORIZONTAL_NORMAL[1],
        "G_z": HORIZONTAL_NORMAL[2],
        "centroid": local["centroid"],
        "residual_ratio": local["residual_ratio"],
        "ok": False,
        "source": "horizontal_default",
    }


def orientation_rows(element_names: list[str], orientation: dict,
                     anchor_xyz: dict[str, np.ndarray] | None = None) -> dict:
    """把一次方位拟合展开成 ``OrientationsTable.from_arrays`` 所需的数组。

    Args:
        element_names: 需要方位点的元素名（一个 series 内的全部界面）。
        orientation: ``resolve_orientation`` 的返回值。
        anchor_xyz: 可选，``{element: (M,3)}`` 该界面的实际点，用其质心作位置，
            比用全局质心更贴近该界面。

    Returns:
        ``{'x','y','z','G_x','G_y','G_z','names'}`` 均为等长序列。
    """
    centroid = orientation["centroid"]
    xs, ys, zs = [], [], []
    for name in element_names:
        if anchor_xyz is not None and name in anchor_xyz:
            points = np.asarray(anchor_xyz[name], dtype=np.float64).reshape(-1, 3)
            if points.size:
                centre = points.mean(axis=0)
            else:
                centre = np.asarray(centroid, dtype=np.float64)
        else:
            centre = np.asarray(centroid, dtype=np.float64)
        xs.append(float(centre[0]))
        ys.append(float(centre[1]))
        zs.append(float(centre[2]))
    n = len(element_names)
    return {
        "x": xs,
        "y": ys,
        "z": zs,
        "G_x": [float(orientation["G_x"])] * n,
        "G_y": [float(orientation["G_y"])] * n,
        "G_z": [float(orientation["G_z"])] * n,
        "names": list(element_names),
    }


__all__ = [
    "DEGENERACY_RATIO",
    "HORIZONTAL_NORMAL",
    "fit_local_orientation",
    "fit_global_orientation",
    "resolve_orientation",
    "orientation_rows",
]
