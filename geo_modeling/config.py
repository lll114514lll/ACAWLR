"""GemPy 地质建模子包的常量与性能闸门。

数值来自 2026-10-08 的实测（见 docs 或 plan）：
  - 局部 extent + 2 界面 + 3.3 万网格点  -> 9.2 s
  - 全区 extent + 12 界面 + 63.7 万网格点 -> >600 s（超时）
因此 custom grid 点数与 refinement 必须设硬上限。
"""

from __future__ import annotations

from pathlib import Path

from ..data_utils import DRILLHOLE_PATH
from ..voxel_prediction_config import (
    AREA_VOXEL_CONFIG,
    PRODUCTION_THRESHOLD,
)

# ---------------------------------------------------------------- 路径

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ACAWLR_ROOT = Path(__file__).resolve().parent.parent

VOXEL_ARTIFACT_ROOT = ACAWLR_ROOT / "figure" / "voxel"
DEFAULT_OUTPUT_ROOT = ACAWLR_ROOT / "figure" / "gempy"

#: ``export_to_excel.py`` 写出的 2D 降维产物（首选数据源）。
EXCEL_EXPORT_NAMES = ("acawlr_all_data.xlsx",)
EXCEL_EXPORT_SEARCH_DIRS = (
    ACAWLR_ROOT / "figure",
    REPO_ROOT / "figure",
    REPO_ROOT,
)

# ---------------------------------------------------------------- 数据源文件名

#: 语义体素产物：带真值/预测/岩性，优先使用。
SEMANTICS_ARTIFACT = "asppn_voxel_semantics.npz"
#: 推理流产物：语义产物缺失时的回退（只有预测与掩膜，没有真值）。
INFERENCE_ARTIFACT = "asppn_probability_inference_raw.npz"

#: 必须存在的键，缺任一即 fail-closed。
VOXEL_GRID_KEYS = ("origin", "spacing", "x_coords", "y_coords", "z_coords")

# ---------------------------------------------------------------- 阈值

#: 生产统一阈值（`voxel_prediction_config.PRODUCTION_THRESHOLD`）。
DEFAULT_PRODUCTION_THRESHOLD = PRODUCTION_THRESHOLD

#: 用户补充：矿体连续性设定在源工作簿 Sheet10（矿区1）/ Sheet11（矿区2），
#: 故 ``orebody_id`` 就是"跨孔跨高程的同一矿体"分组键。
ORE_BODY_CONTINUITY_SHEETS = {1: "Sheet10", 2: "Sheet11"}

# ---------------------------------------------------------------- 性能闸门

#: 单个 GemPy 模型的 custom grid 点数上限；超出则只抽稀 XY（Z 永不抽稀）。
#: 上限按"局部 extent 全分辨率也不该被抽稀"来定：实测全分辨率最大约 61 万点
#: （岩性指示体，nz≈116），耗时 27~44 s，可接受。
#: 早期设成 20 万导致 19 个模型里 5 个被 stride=2 抽稀，XY 覆盖只剩 1/4 ——
#: A1:O2 的体积因此被少算 4 倍（与 GemPy 自身 dense lith_block 对比才发现）。
MAX_CUSTOM_GRID_POINTS = 800_000
#: 八叉树细化层级上限。
MAX_REFINEMENT = 2
#: 单个模型允许的最大 series 数（防御性上限，正常远低于此）。
MAX_SERIES_PER_MODEL = 24
#: 单个模型允许的最大界面点数（超出则抽稀）。
MAX_SURFACE_POINTS_PER_ELEMENT = 400

# ---------------------------------------------------------------- 几何边距

XY_MARGIN_FACTOR = 0.15
MIN_XY_MARGIN_M = 150.0
Z_MARGIN_FACTOR = 0.20
MIN_Z_MARGIN_M = 10.0

# ---------------------------------------------------------------- 支撑度判据

#: 隐式插值需要至少 3 个非共线点定平面，4 个才有冗余。
MIN_POINTS_TO_MODEL = 4
MIN_XY_RANK = 2
MIN_XY_EXTENT_M = 100.0
MAX_BBOX_ASPECT = 20.0
MIN_HULL_AREA_RATIO = 0.05
#: 与 `orebody_continuity.diagnose_observed_orebody_support(min_holes=3)` 对齐。
OFFICIAL_MIN_HOLES = 3

# ---------------------------------------------------------------- 岩性

#: 某一岩性组在单孔内多次出现时的聚合口径。
#:   dominant_run —— 取最厚的一段（默认，避免跨夹层虚胖）
#:   envelope     —— 取该组在该孔的顶界与底界包络
LITH_AGGREGATION_DOMINANT_RUN = "dominant_run"
LITH_AGGREGATION_ENVELOPE = "envelope"
DEFAULT_LITH_AGGREGATION = LITH_AGGREGATION_DOMINANT_RUN
MIN_RUN_THICKNESS_M = 1.0

#: GemPy 元素命名：**元素名 = 该界面之上的地层体**。
#: 故一个"体"的 series 自上而下为 [<上覆体>, <目标体>]，目标体是第二个元素。
OVERBURDEN_ELEMENT = "overburden"
ORE_ELEMENT = "orebody"
#: 最后一个 series 的隐式最深层，命名后即代表全区背景。
BASEMENT_ELEMENT = "basement"

__all__ = [
    "REPO_ROOT",
    "ACAWLR_ROOT",
    "VOXEL_ARTIFACT_ROOT",
    "DEFAULT_OUTPUT_ROOT",
    "DRILLHOLE_PATH",
    "EXCEL_EXPORT_NAMES",
    "EXCEL_EXPORT_SEARCH_DIRS",
    "SEMANTICS_ARTIFACT",
    "INFERENCE_ARTIFACT",
    "VOXEL_GRID_KEYS",
    "DEFAULT_PRODUCTION_THRESHOLD",
    "ORE_BODY_CONTINUITY_SHEETS",
    "AREA_VOXEL_CONFIG",
    "MAX_CUSTOM_GRID_POINTS",
    "MAX_REFINEMENT",
    "MAX_SERIES_PER_MODEL",
    "MAX_SURFACE_POINTS_PER_ELEMENT",
    "XY_MARGIN_FACTOR",
    "MIN_XY_MARGIN_M",
    "Z_MARGIN_FACTOR",
    "MIN_Z_MARGIN_M",
    "MIN_POINTS_TO_MODEL",
    "MIN_XY_RANK",
    "MIN_XY_EXTENT_M",
    "MAX_BBOX_ASPECT",
    "MIN_HULL_AREA_RATIO",
    "OFFICIAL_MIN_HOLES",
    "LITH_AGGREGATION_DOMINANT_RUN",
    "LITH_AGGREGATION_ENVELOPE",
    "DEFAULT_LITH_AGGREGATION",
    "MIN_RUN_THICKNESS_M",
    "OVERBURDEN_ELEMENT",
    "ORE_ELEMENT",
    "BASEMENT_ELEMENT",
]
