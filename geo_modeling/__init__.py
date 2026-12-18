"""用 GemPy 对 ACAWLR 的预测结果做三维地质建模。

三个建模对象：

* **真实矿体** —— 源工作簿 Sheet10（矿区1）/ Sheet11（矿区2）的矿体区间，
  按 ``orebody_id`` 分组（该 id 即"跨孔跨高程的同一矿体"的连续性设定）。
* **预测矿体** —— 体素预测 ``probability_binary`` 的 26 邻域连通分量。
* **真实钻井岩性** —— Sheet1 的岩性编录，按 5 个岩性组各建一个指示体。

矿体一律用**局部多模型**：GemPy 一个 series 只用一个隐式标量场、按层序叠加，
高程相近而平面上分离的多个矿体无法共存于同一模型（实测确认，``ONLAP`` 亦无效），
因此每个矿体单独建模、各自栅格化回共享体素网格后再合并。

本模块整体是**可选依赖**：只有真正调用建模函数时才会 import ``gempy``。
"""

from __future__ import annotations

import importlib

_LAZY_ATTRS: dict[str, tuple[str, str]] = {}


def _register(module_name: str, names: tuple[str, ...]) -> None:
    for name in names:
        _LAZY_ATTRS[name] = (module_name, name)


_register("config", (
    "ACAWLR_ROOT", "VOXEL_ARTIFACT_ROOT", "DEFAULT_OUTPUT_ROOT",
    "DRILLHOLE_PATH", "DEFAULT_PRODUCTION_THRESHOLD",
    "MAX_CUSTOM_GRID_POINTS", "MAX_REFINEMENT",
    "ORE_BODY_CONTINUITY_SHEETS",
))
_register("schema", (
    "SupportPolicy", "SupportAssessment", "InterfacePair",
    "LocalModelPlan", "ModelOutcome",
))
_register("support", ("DEFAULT_POLICY", "assess_support"))
_register("orientations", (
    "fit_local_orientation", "fit_global_orientation",
    "resolve_orientation", "orientation_rows",
))
_register("extent", (
    "plan_local_extent", "select_sample_points",
    "decimate_surface_points", "rasterize_local_result",
))
_register("voxel_grid", (
    "VoxelArtifactMissing", "resolve_artifact_path", "available_artifacts",
    "load_area_voxel_meta", "load_area_volume", "voxel_centers",
    "world_to_index", "voxel_volume",
))
_register("detection", (
    "DataSourceReport", "detect_data_sources",
))
_register("sources_observed", (
    "load_observed_orebody_pairs", "load_drillhole_frames",
))
_register("sources_voxel", (
    "extract_component_interfaces", "load_predicted_orebody_pairs",
    "load_truth_voxel_pairs",
))
_register("sources_lithology", (
    "load_lithology_indicator_pairs", "LITHOLOGY_GROUP_ORDER",
))
_register("gempy_models", (
    "GemPyUnavailable", "require_gempy", "build_local_model",
    "target_element_ids",
))
_register("compare", (
    "confusion_counts", "binary_metrics", "label_overlap_metrics",
    "volume_summary", "interval_hit_rate",
))
_register("figures", (
    "COLOR_ORE_TRUE", "COLOR_ORE_PRED", "COLOR_TRUTH_VOXEL",
    "voxel_boundary_quads", "plot_objects_3d", "plot_comparison_3d",
    "plot_hole_validation", "lithology_color",
))
_register("stratiform_mask", (
    "GEO_MASK_ARTIFACT", "build_stratiform_geo_mask", "save_geo_mask",
    "load_geo_mask_for",
))
_register("run_gempy_modeling", ("run_geo_modeling", "main"))

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name: str):
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
