"""GemPy 地质建模的命令行编排与产物输出。

流程（每个采区）：

1. **自动检测**数据源，缺体素产物的采区只跳过"预测矿体"，其余照建。
2. 抽取四类待建对象：真实矿体（Sheet10/11 区间，按 ``orebody_id``）、
   真值体素矿体、预测矿体（连通分量）、钻井岩性指示体。
3. 逐对象 fail-closed 判支撑度；达标的建**局部 GemPy 模型**，
   自定义网格**只取该对象 bbox 内的共享体素中心**（有硬上限，防超时）。
4. 回栅格化到共享体素网格，与真值/预测体素逐体素对比，并渲染成图。
5. 成图（PNG 图件）并输出支撑度/指标 CSV 与 JSON 报告——几何块只留在内存，不落 npz。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from ..orebody_continuity import (
    _collapse_hole_intersections,
    observed_orebody_key,
    rasterize_observed_orebody_intersections,
)
from .compare import binary_metrics, interval_hit_rate
from .connectivity import apply_observed_connectivity
from .config import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PRODUCTION_THRESHOLD,
    DRILLHOLE_PATH,
    MAX_CUSTOM_GRID_POINTS,
    MAX_REFINEMENT,
    VOXEL_ARTIFACT_ROOT,
)
from .detection import detect_data_sources
from .extent import plan_local_extent, rasterize_local_result, select_sample_points
from .gempy_models import GemPyUnavailable, dense_voxel_meta, run_local_model
from .orientations import fit_global_orientation, resolve_orientation
from .schema import InterfacePair, ModelOutcome, SupportPolicy
from .sources_lithology import load_lithology_indicator_pairs
from .sources_observed import load_drillhole_frames, load_observed_orebody_pairs
from .stratiform_mask import GEO_MASK_ARTIFACT, build_stratiform_geo_mask, save_geo_mask
from .sheet1_evidence import rasterize_sheet1_mineralization, rasterize_sheet1_nonmineralized
from .sources_voxel import (
    load_predicted_orebody_pairs,
    load_truth_voxel_pairs,
)
from .voxel_grid import (
    VoxelArtifactMissing,
    build_fallback_voxel_meta,
    load_area_volume,
    load_area_volume_from_excel,
)

FAMILY_TRUE = "ore_true"
FAMILY_PRED = "ore_pred"
FAMILY_TRUTH_VOXEL = "truth_voxel"
FAMILY_LITH = "lithology"

#: 每个采区产出的图件文件名（英文名便于跨平台、便于脚本引用）。
FIGURE_NAMES: dict[str, str] = {
    FAMILY_TRUE: "fig01_orebody_true_3d.png",
    FAMILY_PRED: "fig02_orebody_pred_3d.png",
    FAMILY_LITH: "fig04_lithology_3d.png",
    "comparison": "fig03_orebody_comparison_3d.png",
    "validation": "fig05_hole_validation.png",
    "connectivity_voxel": "fig06_pred_connectivity_voxel.png",
    "connectivity_iso": "fig07_pred_connectivity_probability_isosurface.png",
}


def _dense_resolution_for(
    extent: Sequence[float], *, target_xy_m: float = 30.0, target_z_m: float = 3.0,
    max_cells: int = 3_000_000,
) -> list[int] | None:
    """给 DENSE 网格挑一个分辨率：比 ACAWLR 的 50x50x5 m 细，但受格数上限约束。"""
    spans = (extent[1] - extent[0], extent[3] - extent[2], extent[5] - extent[4])
    targets = (target_xy_m, target_xy_m, target_z_m)
    resolution = [max(2, int(round(span / target))) for span, target in zip(spans, targets)]
    while resolution[0] * resolution[1] * resolution[2] > max_cells:
        resolution = [max(2, v // 2) for v in resolution]
    return resolution


def _model_family(
    pairs: list[InterfacePair],
    *,
    dense_resolution_for=None,
) -> tuple[np.ndarray | None, list[ModelOutcome], dict[int, InterfacePair], dict[int, tuple]]:
    """对一组对象逐个建局部模型，返回合并后的标签体与逐对象结果。

    Args:
        dense_resolution_for: 给出则额外挂载 GemPy DENSE 网格（用于成图），
            是个 ``extent -> (nx, ny, nz) | None`` 的可调用对象。

    Returns:
        ``(label_volume, outcomes, code_to_pair, dense_by_code)``；``label_volume``
        在这些对象全部不可建或计算失败时为 None。``dense_by_code`` 是
        ``{对象码: (mask, meta)}``，仅在开了 DENSE 且该对象成功时才有条目。
    """
    outcomes: list[ModelOutcome] = []
    code_to_pair: dict[int, InterfacePair] = {}
    dense_by_code: dict[int, tuple] = {}
    label_volume: np.ndarray | None = None
    if not pairs:
        return None, outcomes, code_to_pair, dense_by_code

    regional = fit_global_orientation(pairs)
    for code, pair in enumerate(pairs, start=1):
        if pair.support is None or not pair.support.modelable:
            outcomes.append(ModelOutcome(
                object_key=pair.object_key, kind=pair.kind, status="skipped",
                reason=";".join(pair.support.failure_reasons) if pair.support else "no_support",
                n_points=pair.n_points,
            ))
            continue

        plan = plan_local_extent(pair.top_xyz, pair.bottom_xyz, polygon_ring=pair.polygon_ring)
        orientation = resolve_orientation(pair, regional)
        try:
            sample_xyz, sample_index, sampling = select_sample_points(
                pair.provenance.get("_voxel_meta"), plan["extent"],
                max_points=MAX_CUSTOM_GRID_POINTS,
                # 支撑点所在列必须完整包含，否则回栅格化后孔位处无采样，
                # "模型是否穿过钻孔观测区间"的验证就失效了。
                required_xy=pair.xy(),
            )
        except KeyError:
            outcomes.append(ModelOutcome(
                object_key=pair.object_key, kind=pair.kind, status="skipped",
                reason="missing_voxel_meta", n_points=pair.n_points,
            ))
            continue

        if not len(sample_xyz):
            outcomes.append(ModelOutcome(
                object_key=pair.object_key, kind=pair.kind, status="skipped",
                reason="no_voxels_inside_extent", n_points=pair.n_points,
            ))
            continue

        dense_resolution = dense_resolution_for(plan["extent"]) if dense_resolution_for else None
        formation_ids, outcome = run_local_model(
            pair, extent=plan["extent"], sample_index=sample_index,
            sample_xyz=sample_xyz, orientation=orientation, refinement=MAX_REFINEMENT,
            dense_resolution=dense_resolution,
        )
        outcome.details["sampling"] = sampling
        outcomes.append(outcome)
        if sampling.get("decimated"):
            # 抽稀会按比例削掉几何体积（stride=2 就只剩 1/4 的 XY 覆盖），
            # 曾经的静默抽稀让 A1:O2 的体积少算 4 倍，这里必须出声。
            outcome.details["decimation_warning"] = (
                f"XY 被抽稀 stride={int(sampling['stride_xy'])}，"
                f"几何体积与指标会按比例偏低")
            print(f"    ! {pair.object_key} 采样被抽稀 stride_xy={int(sampling['stride_xy'])}"
                  f"（{int(sampling['n_points'])} 点），体积与指标会偏低")
        if formation_ids is None:
            continue

        if label_volume is None:
            label_volume = np.zeros(
                tuple(pair.provenance["_voxel_meta"]["shape"]), dtype=np.int32)
        target_ids = set(outcome.details.get("target_element_ids", ()))
        rasterize_local_result(
            formation_ids, sample_index,
            shared_shape=tuple(pair.provenance["_voxel_meta"]["shape"]),
            target_element_ids=target_ids, object_code=code, out=label_volume,
        )
        code_to_pair[code] = pair

        dense_block = outcome.details.get("dense_block")
        if dense_block is not None and target_ids:
            dense_meta = dense_voxel_meta(outcome.details)
            dense_by_code[code] = (dense_block == sorted(target_ids)[0], dense_meta)

    return label_volume, outcomes, code_to_pair, dense_by_code


def _attach_voxel_meta(pairs: Iterable[InterfacePair], voxel_meta: dict) -> None:
    """把共享体素网格挂到每个对象的 provenance，供 extent 采样使用。"""
    for pair in pairs:
        pair.provenance["_voxel_meta"] = voxel_meta


def _render_area_figures(
    *,
    area_dir: Path,
    area_id: int,
    voxel_meta: dict,
    label_volumes: dict[str, np.ndarray | None],
    codes_by_family: dict[str, dict[int, InterfacePair]],
    dense_by_family: dict[str, dict[int, tuple]],
    connectivity_result: dict[str, Any] | None,
    probability_volume: np.ndarray | None,
    domain_mask: np.ndarray | None,
    threshold: float,
    hit_rows: list[dict[str, Any]],
    truth_volume: np.ndarray | None,
    verbose: bool = True,
    voxel_excel: str | Path | None = None,
) -> dict[str, Any]:
    """把一个采区的模型渲染成 PNG 图件。

    成图函数按仓库约定返回 ``fig`` 不外传，这里保存后统一关闭，避免批量跑
    三个采区时把十几个 figure 留在内存里。
    """
    import matplotlib.pyplot as plt

    from .figures import (
        COLOR_ORE_PRED,
        COLOR_ORE_TRUE,
        COLOR_TRUTH_VOXEL,
        lithology_color,
        plot_comparison_3d,
        plot_hole_validation,
        plot_objects_3d,
        plot_probability_isosurface_3d,
    )

    def _codes(family: str) -> list[int]:
        return sorted(codes_by_family.get(family, {}))

    def _keys(family: str) -> list[str]:
        codes = codes_by_family.get(family, {})
        return [codes[c].object_key for c in sorted(codes)]

    def _panel_source(name: str):
        """成图数据源：dense 模式优先用各对象自己的 DENSE 网格。"""
        dense = dense_by_family.get(name) or {}
        if dense:
            return ({code: mask for code, (mask, _) in dense.items()},
                    {code: meta for code, (_, meta) in dense.items()})
        volume = label_volumes.get(name)
        if volume is None:
            return None, None
        return volume, voxel_meta

    def _render(name: str, builder) -> str | None:
        codes = _codes(name)
        volume, meta = _panel_source(name)
        if volume is None or not codes:
            return None
        path = area_dir / FIGURE_NAMES[name]
        started_at = time.perf_counter()
        try:
            figure = builder(volume, codes, meta)
        except Exception as exc:  # noqa: BLE001 - 单张图失败不该拖垮整批
            figures.setdefault("failures", {})[name] = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"[area{area_id}] 成图失败 {FIGURE_NAMES[name]}: {exc}")
            return None
        plt.close(figure)
        figures.setdefault("seconds", {})[name] = round(time.perf_counter() - started_at, 2)
        return str(path)

    figures: dict[str, Any] = {}

    def _true_builder(volume, codes, meta):
        return plot_objects_3d(
            volume, meta, object_keys=_keys(FAMILY_TRUE), object_codes=codes,
            colors=COLOR_ORE_TRUE, title=f"图1  真实矿体 GemPy 地质模型（矿区{area_id}）",
            subtitle="数据来源：源工作簿 Sheet10/Sheet11 矿体区间，按 orebody_id 分组"
                     "（跨孔跨高程的同一矿体）",
            save_path=area_dir / FIGURE_NAMES[FAMILY_TRUE])

    def _pred_builder(volume, codes, meta):
        return plot_objects_3d(
            volume, meta, object_keys=_keys(FAMILY_PRED), object_codes=codes,
            colors=COLOR_ORE_PRED, title=f"图2  预测矿体 GemPy 地质模型（矿区{area_id}）",
            subtitle="数据来源：体素预测 probability_binary 的 26 邻域连通分量，"
                     "每个分量单独建模",
            save_path=area_dir / FIGURE_NAMES[FAMILY_PRED])

    def _lith_builder(volume, codes, meta):
        pairs = codes_by_family.get(FAMILY_LITH, {})
        colors = {c: lithology_color(pairs[c].provenance.get("lith_group", ""))
                  for c in codes}
        return plot_objects_3d(
            volume, meta, object_keys=_keys(FAMILY_LITH), object_codes=codes,
            colors=colors, title=f"图4  钻井岩性指示体 GemPy 地质模型（矿区{area_id}）",
            subtitle="数据来源：Sheet1 岩性编录，5 个岩性组各建一个指示体",
            save_path=area_dir / FIGURE_NAMES[FAMILY_LITH])

    for family, builder in ((FAMILY_TRUE, _true_builder),
                            (FAMILY_PRED, _pred_builder),
                            (FAMILY_LITH, _lith_builder)):
        path = _render(family, builder)
        if path:
            figures[family] = path

    # ---- 三类对象并排对照：共用同一套坐标范围才可比 ----
    panels = []
    if label_volumes.get(FAMILY_TRUE) is not None and _codes(FAMILY_TRUE):
        panels.append({"volume": label_volumes[FAMILY_TRUE], "codes": _codes(FAMILY_TRUE),
                       "color": COLOR_ORE_TRUE, "label": "真实矿体（钻孔矿体区间）"})
    if label_volumes.get(FAMILY_PRED) is not None and _codes(FAMILY_PRED):
        panels.append({"volume": label_volumes[FAMILY_PRED], "codes": _codes(FAMILY_PRED),
                       "color": COLOR_ORE_PRED, "label": "预测矿体（体素连通分量）"})
    if truth_volume is not None and np.any(np.asarray(truth_volume) != 0):
        panels.append({"volume": np.asarray(truth_volume), "codes": None,
                       "color": COLOR_TRUTH_VOXEL, "label": "真值体素（target_observed_raw）"})
    if len(panels) >= 2:
        path = area_dir / FIGURE_NAMES["comparison"]
        started_at = time.perf_counter()
        try:
            figure = plot_comparison_3d(
                panels, voxel_meta,
                title=f"图3  真实矿体 / 预测矿体 / 真值体素 并排对照（矿区{area_id}）",
                caption=f"体素分辨率 {tuple(int(v) for v in voxel_meta['spacing'])} m；"
                        "三块共用同一套坐标范围",
                save_path=path)
        except Exception as exc:  # noqa: BLE001
            figures.setdefault("failures", {})["comparison"] = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"[area{area_id}] 成图失败 {path.name}: {exc}")
        else:
            plt.close(figure)
            figures["comparison"] = str(path)
            figures.setdefault("seconds", {})["comparison"] = round(
                time.perf_counter() - started_at, 2)

    # ---- 孔位验证：模型是否穿过钻孔观测区间 ----
    if hit_rows:
        path = area_dir / FIGURE_NAMES["validation"]
        started_at = time.perf_counter()
        try:
            figure = plot_hole_validation(
                hit_rows,
                title=f"图5  孔位验证：模型 vs 钻孔观测矿化区间（矿区{area_id}）",
                tolerance_m=float(np.asarray(voxel_meta["spacing"])[2]),
                save_path=path)
        except Exception as exc:  # noqa: BLE001
            figures.setdefault("failures", {})["validation"] = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"[area{area_id}] 成图失败 {path.name}: {exc}")
        else:
            plt.close(figure)
            figures["validation"] = str(path)
            figures.setdefault("seconds", {})["validation"] = round(
                time.perf_counter() - started_at, 2)

    # ---- 真实连通性注入后的预测矿体：体素模块图 + 概率等值面图 ----
    if connectivity_result is not None and probability_volume is not None:
        group_labels = np.asarray(connectivity_result["group_labels"])
        code_to_key = dict(connectivity_result["observed_raster"]["code_to_key"])
        group_codes = sorted(int(c) for c in np.unique(group_labels) if c)
        if group_codes:
            group_keys = [code_to_key.get(c, f"code{c}") for c in group_codes]
            caption = (
                "归属规则：按重叠体素最多的真实矿体给整个预测分量打标。"
                f"观测栅格共 {connectivity_result['summary']['observed_raster_voxels']} 个体素，"
                f"逐分量重叠常仅 1~4 个，"
                f"{connectivity_result['summary']['n_components_ambiguous']} 个分量归属存疑。")
            for name, builder in (
                ("connectivity_voxel", lambda: plot_objects_3d(
                    group_labels, voxel_meta, object_keys=group_keys,
                    object_codes=group_codes, colors=COLOR_ORE_PRED,
                    title=f"图6  注入真实连通性后的预测矿体 · 体素模块图（矿区{area_id}）",
                    subtitle=caption + "　体素分辨率 "
                             f"{tuple(int(v) for v in voxel_meta['spacing'])} m",
                    save_path=area_dir / FIGURE_NAMES["connectivity_voxel"])),
                ("connectivity_iso", lambda: plot_probability_isosurface_3d(
                    probability_volume, voxel_meta,
                    group_labels=group_labels, object_keys=group_keys,
                    object_codes=group_codes, colors=COLOR_ORE_PRED,
                    title=f"图7  注入真实连通性后的预测矿体 · 概率等值面图（矿区{area_id}）",
                    level=float(threshold), subtitle=caption +
                    f"　等值面取自原始概率场 level={threshold:g}，无平滑",
                    domain_mask=domain_mask,
                    save_path=area_dir / FIGURE_NAMES["connectivity_iso"])),
            ):
                path = area_dir / FIGURE_NAMES[name]
                started_at = time.perf_counter()
                try:
                    figure = builder()
                except Exception as exc:  # noqa: BLE001
                    figures.setdefault("failures", {})[name] = f"{type(exc).__name__}: {exc}"
                    if verbose:
                        print(f"[area{area_id}] 成图失败 {path.name}: {exc}")
                else:
                    plt.close(figure)
                    figures[name] = str(path)
                    figures.setdefault("seconds", {})[name] = round(
                        time.perf_counter() - started_at, 2)

    if verbose:
        written = sum(1 for v in figures.values() if isinstance(v, str))
        print(f"[area{area_id}] 成图 {written} 张 -> {area_dir}")
        for name, reason in figures.get("failures", {}).items():
            print(f"    ! {name} 成图失败: {reason}")
    return figures


def run_area(
    area_id: int,
    *,
    intervals: pd.DataFrame | None,
    grade_data: dict | None,
    output_root: Path,
    policy: SupportPolicy | None = None,
    threshold: float = DEFAULT_PRODUCTION_THRESHOLD,
    volume_root: str | Path = VOXEL_ARTIFACT_ROOT,
    include_truth_voxels: bool = True,
    figure_surface: str = "voxel",
    verbose: bool = True,
) -> dict[str, Any]:
    """对一个采区建模并写出产物。

    Args:
        figure_surface: ``'voxel'`` 直接在 ACAWLR 体素网格上渲染（精确、快）；
            ``'dense'`` 额外挂载 GemPy DENSE 网格，按更细的格渲染（形状更细腻，
            但每个模型多花数倍时间）。两者都是精确边界，都不引入平滑参数。
    """
    if figure_surface not in ("voxel", "dense"):
        raise ValueError(f"figure_surface 应为 'voxel' 或 'dense'，得到 {figure_surface!r}")
    area_dir = Path(output_root) / f"area{int(area_id)}"
    area_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    report: dict[str, Any] = {
        "area_id": int(area_id),
        "threshold": float(threshold),
        "products": {},
        "families": {},
    }
    support_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []

    # ---------------- 体素侧（可能不存在） ----------------
    voxel_meta = None
    volume_info = None
    try:
        volume_info = (load_area_volume_from_excel(area_id, voxel_excel)
                       if voxel_excel is not None else load_area_volume(area_id, root=volume_root))
        voxel_meta = volume_info["voxel_meta"]
    except (VoxelArtifactMissing, OSError, ValueError) as exc:
        report["voxel_artifact"] = {"available": False, "reason": str(exc)}
        if verbose:
            print(f"[area{area_id}] 无体素产物，跳过预测/真值体素建模：{exc}")

    # ---------------- 钻孔侧的待建对象 ----------------
    observed_pairs: list[InterfacePair] = []
    if grade_data is not None:
        observed_pairs, observed_table = load_observed_orebody_pairs(
            grade_data=grade_data, area_ids=[area_id], policy=policy,
        )
        if len(observed_table):
            support_rows.extend(observed_table.to_dict("records"))

    lith_pairs: list[InterfacePair] = []
    if intervals is not None:
        lith_pairs, lith_table = load_lithology_indicator_pairs(
            intervals, area_ids=[area_id], policy=policy,
        )
        if len(lith_table):
            support_rows.extend(lith_table.to_dict("records"))

    # ---------------- 体素侧的待建对象 ----------------
    predicted_pairs: list[InterfacePair] = []
    truth_voxel_pairs: list[InterfacePair] = []
    if volume_info is not None:
        predicted_pairs, pred_table = load_predicted_orebody_pairs(
            area_id, threshold=threshold, policy=policy, volume_info=volume_info,
        )
        for row in pred_table:
            support_rows.append({"area_id": area_id, **row})
        if include_truth_voxels:
            truth_voxel_pairs, truth_table = load_truth_voxel_pairs(
                area_id, policy=policy, volume_info=volume_info,
            )
            for row in truth_table:
                support_rows.append({"area_id": area_id, **row})

    # ---------------- 体素网格缺失时的回退 ----------------
    # 训练仍在进行，采区可能还没有体素产物。此时真实矿体与钻井岩性依然值得
    # 建模——用一个由成图范围 + 体素配置合成的共享网格兜底，只是没有体素侧
    # 的对比对象。
    if voxel_meta is None and (observed_pairs or lith_pairs):
        drillhole_pairs = observed_pairs + lith_pairs
        all_z = np.concatenate([
            np.concatenate([p.top_xyz[:, 2], p.bottom_xyz[:, 2]]) for p in drillhole_pairs
        ])
        if all_z.size:
            z_pad = 0.10 * float(all_z.ptp() or 100.0)
            voxel_meta = build_fallback_voxel_meta(
                area_id, (float(all_z.min()) - z_pad, float(all_z.max()) + z_pad))
            if voxel_meta is not None and verbose:
                print(f"[area{area_id}] 无体素产物，改用合成网格 "
                      f"{voxel_meta['shape']} @ {voxel_meta['spacing']} 建钻孔侧模型")

    families = [
        (FAMILY_TRUE, observed_pairs, "真实矿体（钻孔矿体区间）"),
        (FAMILY_PRED, predicted_pairs, "预测矿体（体素连通分量）"),
        (FAMILY_TRUTH_VOXEL, truth_voxel_pairs, "真值体素矿体（包络）"),
        (FAMILY_LITH, lith_pairs, "钻井岩性指示体"),
    ]

    label_volumes: dict[str, np.ndarray | None] = {}
    codes_by_family: dict[str, dict[int, InterfacePair]] = {}
    dense_by_family: dict[str, dict[int, tuple]] = {}
    for family_name, pairs, description in families:
        if voxel_meta is None:
            label_volumes[family_name] = None
            codes_by_family[family_name] = {}
            dense_by_family[family_name] = {}
            report["families"][family_name] = {
                "description": description,
                "n_candidates": len(pairs),
                "status": "skipped_no_voxel_grid",
                "outcomes": [],
            }
            continue

        _attach_voxel_meta(pairs, voxel_meta)
        volume, outcomes, codes, dense_codes = _model_family(
            pairs, dense_resolution_for=_dense_resolution_for if figure_surface == "dense" else None)
        label_volumes[family_name] = volume
        codes_by_family[family_name] = codes
        dense_by_family[family_name] = dense_codes
        report["families"][family_name] = {
            "description": description,
            "n_candidates": len(pairs),
            "n_modelled": int(sum(1 for o in outcomes if o.status == "computed")),
            "n_skipped": int(sum(1 for o in outcomes if o.status == "skipped")),
            "n_failed": int(sum(1 for o in outcomes if o.status == "compute_failed")),
            "total_seconds": round(sum(o.seconds for o in outcomes), 2),
            "outcomes": [o.to_dict() for o in outcomes],
        }
        if verbose:
            stats = report["families"][family_name]
            print(f"[area{area_id}] {description}: 候选 {stats['n_candidates']}，"
                  f"建成 {stats['n_modelled']}，跳过 {stats['n_skipped']}，"
                  f"失败 {stats['n_failed']}，耗时 {stats['total_seconds']}s")
            for outcome in outcomes:
                if outcome.status != "computed":
                    print(f"    - {outcome.object_key}: {outcome.status} ({outcome.reason})")

    # ---------------- 逐体素对比 ----------------
    # 几何块只留在内存里供成图与对比使用，不再落 npz。
    if voxel_meta is not None:
        truth_volume = volume_info.get("target_observed_raw") if volume_info else None
        pred_volume = volume_info.get("probability_binary") if volume_info else None
        valid_mask = volume_info.get("valid_mask") if volume_info else None
        domain = np.asarray(valid_mask).astype(bool) if valid_mask is not None else None

        # 真实矿体的同源对照物：把**同一份** Sheet10/11 矿体区间栅格化。
        # 不能拿 target_observed_raw 来比——那标的是 Sheet1 `mineralized > 0`
        # 的全部 350 段，与有品位圈定的 43 条矿体区间是不同的"矿"定义。
        observed_raster_labels = None
        if grade_data is not None and grade_data.get("intersections") is not None:
            area_intersections = grade_data["intersections"]
            area_intersections = area_intersections[
                pd.to_numeric(area_intersections["area_id"], errors="coerce") == int(area_id)
            ]
            if len(area_intersections):
                observed_raster = rasterize_observed_orebody_intersections(
                    area_intersections, voxel_meta)
                observed_raster_labels = np.asarray(observed_raster["labels"])

        comparisons = [
            ("gempy_true_vs_observed_orebody_raster", label_volumes.get(FAMILY_TRUE),
             observed_raster_labels,
             "同一来源：Sheet10/11 矿体区间的栅格化"),
            ("gempy_pred_vs_prediction", label_volumes.get(FAMILY_PRED), pred_volume,
             "同一来源：体素预测 probability_binary"),
            ("gempy_true_vs_gempy_pred", label_volumes.get(FAMILY_TRUE),
             label_volumes.get(FAMILY_PRED),
             "两个 GemPy 模型互比"),
            ("gempy_true_vs_all_mineralized_intervals", label_volumes.get(FAMILY_TRUE),
             truth_volume,
             "参考项：target_observed_raw 标的是 Sheet1 全部矿化段，"
             "与矿体区间定义不同，数值不可直接解读"),
        ]
        for name, left, right, note in comparisons:
            if left is None or right is None:
                continue
            left_b = np.asarray(left) != 0
            right_b = np.asarray(right) != 0
            if domain is not None:
                left_b = left_b & domain
                right_b = right_b & domain
            metrics = binary_metrics(left_b, right_b)
            metric_rows.append({
                "area_id": area_id, "comparison": name, "note": note, **metrics,
            })

        # ---------------- 孔位命中率（地质建模对钻孔的标准验证） ----------------
        # 观测矿体常只有 2~12 m 厚，共享网格 dz 却是 5 m，且观测栅格只在孔的
        # 单个体素列打标记 —— 拿它与连续地质体算 IoU 会系统性偏低，
        # 必须补一个"模型是否穿过孔中观测区间"的判据。
        hit_rows: list[dict[str, Any]] = []
        true_volume = label_volumes.get(FAMILY_TRUE)
        modelled_keys = {
            pair.object_key for pair in codes_by_family.get(FAMILY_TRUE, {}).values()
        }
        if true_volume is not None and grade_data is not None:
            area_intersections = grade_data.get("intersections")
            area_intersections = area_intersections[
                pd.to_numeric(area_intersections["area_id"], errors="coerce") == int(area_id)
            ]
            area_intersections = area_intersections[
                area_intersections["qc_status"].astype(str).eq("valid")
            ]
            for orebody_id, group in area_intersections.groupby("orebody_id", sort=True):
                key = observed_orebody_key(area_id, orebody_id)
                # 只对**真正建成**的对象算命中率；被 skip 的对象在此评估无意义，
                # 它们的原因已记在支撑度表里。
                if key not in modelled_keys:
                    continue
                collapsed, ambiguous = _collapse_hole_intersections(group)
                if collapsed is None or len(collapsed) == 0:
                    continue
                rows, summary = interval_hit_rate(true_volume, voxel_meta, collapsed)
                for row in rows:
                    hit_rows.append({"area_id": area_id, "object_key": key, **row})
                report.setdefault("hole_hit_rate", {})[key] = {
                    **summary, "n_ambiguous_holes": int(len(ambiguous)),
                }
        if hit_rows:
            pd.DataFrame(hit_rows).to_csv(
                area_dir / "gempy_hole_hit_rate.csv", index=False, encoding="utf-8-sig")

    # ---------------- 把真实矿体的连通情况引入预测矿体 ----------------
    connectivity_result = None
    if (voxel_meta is not None and volume_info is not None
            and grade_data is not None and volume_info.get("probability_raw") is not None):
        area_intersections = grade_data.get("intersections")
        area_intersections = area_intersections[
            pd.to_numeric(area_intersections["area_id"], errors="coerce") == int(area_id)
        ]
        if len(area_intersections):
            connectivity_result = apply_observed_connectivity(
                area_id=int(area_id),
                probability=np.asarray(volume_info["probability_raw"]),
                voxel_meta=voxel_meta,
                intersections=area_intersections,
                domain_mask=(np.asarray(volume_info["valid_mask"]).astype(bool)
                             if volume_info.get("valid_mask") is not None else None),
                threshold=threshold,
            )
            assignment = connectivity_result["assignment"]
            if len(assignment):
                assignment.to_csv(area_dir / "gempy_pred_connectivity_assignment.csv",
                                 index=False, encoding="utf-8-sig")
            report["predicted_connectivity"] = {
                **connectivity_result["summary"],
                "assignment_table": str(area_dir / "gempy_pred_connectivity_assignment.csv"),
            }
            if verbose:
                s = connectivity_result["summary"]
                print(f"[area{area_id}] 连通性注入: {s['n_components']} 个预测分量 -> "
                      f"{s['n_components_assigned']} 个归属到真实矿体，"
                      f"{s['n_components_ambiguous']} 个归属存疑（平局）；"
                      f"预测体素归属率 {s['assigned_fraction']:.1%}")

    # ---------------- 层状 geo_mask（推理后约束用） ----------------
    true_layer = label_volumes.get(FAMILY_TRUE)
    sheet1 = (rasterize_sheet1_mineralization(intervals, voxel_meta, area_id)
              if voxel_meta is not None else None)
    has_true_layers = true_layer is not None and np.any(true_layer)
    if voxel_meta is not None and (has_true_layers or sheet1['mask'].any()):
        from .mask_policy import resolve_interpretation_mask_policy, stratiform_mask_kwargs
        mask_policy = resolve_interpretation_mask_policy(area_id, voxel_meta)
        geo_mask = build_stratiform_geo_mask(
            true_layer if has_true_layers else np.zeros_like(sheet1['mask'], dtype=np.int32),
            sheet1['mask'] if sheet1['mask'].any() else None,
            voxel_meta, observed_negative_mask=rasterize_sheet1_nonmineralized(intervals, voxel_meta, area_id),
            **stratiform_mask_kwargs(mask_policy))
        geo_mask['details']['mask_policy'] = mask_policy
        geo_mask['details']['sheet1_evidence'] = sheet1['details']
        geo_mask['details']['truth_figure_domain'] = 'Sheet10_11_only_not_fused_mask'
        sheet1['intervals'].to_csv(area_dir / 'sheet1_mineralization_evidence.csv', index=False,
                                  encoding='utf-8-sig')
        geo_mask_path = save_geo_mask(area_dir / GEO_MASK_ARTIFACT, geo_mask, voxel_meta)
        report["geo_mask"] = {**geo_mask["details"], "path": str(geo_mask_path)}
        if geo_mask['details'].get('observed_voxels_in_protected_gap', 0):
            print(f"[WARN] [area{area_id}] 实测矿化位于层间禁入带；保留实测体素，"
                  f"需核查层位/区间对齐: "
                  f"{geo_mask['details']['observed_voxels_in_protected_gap']} 体素")
        if verbose:
            d = geo_mask["details"]
            print(f"[area{area_id}] 层状 geo_mask: {d['footprint_columns']} 列 / "
                  f"{d['mask_voxels']} 体素 -> {geo_mask_path}")
    else:
        report["geo_mask"] = {"status": "skipped", "reason": "no_Sheet10_11_layer_or_Sheet1_evidence"}

    # ---------------- 成图 ----------------
    if voxel_meta is not None:
        report["figures"] = _render_area_figures(
            area_dir=area_dir, area_id=area_id, voxel_meta=voxel_meta,
            label_volumes=label_volumes, codes_by_family=codes_by_family,
            dense_by_family=dense_by_family,
            connectivity_result=connectivity_result,
            probability_volume=(np.asarray(volume_info["probability_raw"])
                                if volume_info is not None
                                and volume_info.get("probability_raw") is not None else None),
            domain_mask=(np.asarray(volume_info["valid_mask"]).astype(bool)
                         if volume_info is not None
                         and volume_info.get("valid_mask") is not None else None),
            threshold=float(threshold),
            hit_rows=hit_rows, truth_volume=(
                volume_info.get("target_observed_raw") if volume_info else None),
            verbose=verbose,
        )

    # ---------------- 报告 ----------------
    support_frame = pd.DataFrame(support_rows)
    if len(support_frame):
        support_frame.to_csv(area_dir / "gempy_object_support.csv",
                             index=False, encoding="utf-8-sig")
    metric_frame = pd.DataFrame(metric_rows)
    if len(metric_frame):
        metric_frame.to_csv(area_dir / "gempy_metrics.csv",
                            index=False, encoding="utf-8-sig")

    if volume_info is not None:
        report["voxel_artifact"] = {
            "available": True,
            "source": volume_info.get("source"),
            "path": volume_info.get("path"),
            "shape": list(voxel_meta["shape"]),
            "spacing": [float(v) for v in voxel_meta["spacing"]],
        }
    elif voxel_meta is not None:
        report["voxel_artifact"] = {
            "available": True,
            "source": "synthetic",
            "path": voxel_meta.get("path", ""),
            "shape": list(voxel_meta["shape"]),
            "spacing": [float(v) for v in voxel_meta["spacing"]],
            "note": "体素产物缺失，按成图范围+体素配置合成；无体素侧对比对象",
        }
    report["support_table"] = str(area_dir / "gempy_object_support.csv")
    report["metrics_table"] = str(area_dir / "gempy_metrics.csv")
    report["metrics"] = metric_rows
    report["seconds"] = round(time.perf_counter() - started, 2)
    with (area_dir / "gempy_model_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    if verbose:
        print(f"[area{area_id}] 完成，用时 {report['seconds']}s -> {area_dir}")
    return report


def run_geo_modeling(
    *,
    areas: Iterable[int] = (1, 2, 3),
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    workbook_path: str | Path = DRILLHOLE_PATH,
    volume_root: str | Path = VOXEL_ARTIFACT_ROOT,
    threshold: float = DEFAULT_PRODUCTION_THRESHOLD,
    policy: SupportPolicy | None = None,
    include_truth_voxels: bool = True,
    figure_surface: str = "voxel",
    verbose: bool = True,
    voxel_excel: str | Path | None = None,
) -> dict[str, Any]:
    """对若干采区跑完整的 GemPy 地质建模。"""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    detection = detect_data_sources(
        workbook_path=workbook_path, volume_root=volume_root,
        areas=tuple(int(a) for a in areas), output_root=output_root,
    )
    if verbose:
        print(detection.summary())
        print()

    intervals = None
    grade_data = None
    try:
        intervals, grade_data = load_drillhole_frames(workbook_path)
    except Exception as exc:  # noqa: BLE001 - 工作簿不可用时仍应尝试体素侧
        if verbose:
            print(f"钻孔工作簿不可用，跳过钻孔侧建模：{type(exc).__name__}: {exc}")

    reports = []
    for area_id in areas:
        reports.append(run_area(
            int(area_id), intervals=intervals, grade_data=grade_data,
            output_root=output_root, policy=policy, threshold=threshold,
            volume_root=volume_root, include_truth_voxels=include_truth_voxels,
            figure_surface=figure_surface, verbose=verbose,
            voxel_excel=voxel_excel,
        ))

    summary = {
        "detection": detection.to_dict(),
        "areas": reports,
        "parameters": {
            "threshold": float(threshold),
            "max_custom_grid_points": int(MAX_CUSTOM_GRID_POINTS),
            "refinement": int(MAX_REFINEMENT),
            "support_policy": (policy or SupportPolicy()).to_dict(),
        },
    }
    summary_path = output_root / "gempy_run_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    if verbose:
        print(f"\n总报告: {summary_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="用 GemPy 对 ACAWLR 的真实矿体/预测矿体/钻井岩性做地质建模")
    parser.add_argument("--areas", type=int, nargs="+", default=[1, 2, 3],
                        help="要建模的采区编号，默认全部")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help=f"输出根目录，默认 {DEFAULT_OUTPUT_ROOT}")
    parser.add_argument("--workbook", type=Path, default=None,
                        help="钻孔工作簿路径，默认取 data_utils.DRILLHOLE_PATH")
    parser.add_argument("--volume-root", type=Path, default=VOXEL_ARTIFACT_ROOT,
                        help="体素产物根目录")
    parser.add_argument("--threshold", type=float, default=DEFAULT_PRODUCTION_THRESHOLD,
                        help=f"矿化概率阈值，默认 {DEFAULT_PRODUCTION_THRESHOLD}")
    parser.add_argument("--min-points", type=int, default=None,
                        help="支撑度判据的最小去重 XY 点数")
    parser.add_argument("--no-truth-voxels", action="store_true",
                        help="不建真值体素包络模型")
    parser.add_argument("--figure-surface", choices=("voxel", "dense"), default="voxel",
                        help="成图网格：voxel=ACAWLR 体素网格（快），"
                             "dense=GemPy 细网格（形状更细腻，慢数倍）")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--voxel-excel', type=Path, default=None,
                        help='Use exported Excel voxels instead of NPZ for numerical modeling and figures')
    args = parser.parse_args(argv)

    policy = None
    if args.min_points is not None:
        policy = SupportPolicy(min_points=int(args.min_points))

    try:
        run_geo_modeling(
            areas=args.areas,
            output_root=args.out,
            workbook_path=args.workbook or DRILLHOLE_PATH,
            volume_root=args.volume_root,
            threshold=args.threshold,
            policy=policy,
            include_truth_voxels=not args.no_truth_voxels,
            figure_surface=args.figure_surface,
            verbose=not args.quiet,
            voxel_excel=args.voxel_excel,
        )
    except GemPyUnavailable as exc:
        print(f"错误: {exc}")
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["run_geo_modeling", "run_area", "main"]
