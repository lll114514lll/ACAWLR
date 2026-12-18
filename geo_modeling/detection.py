"""数据源自动检测。

回答"该导入什么数据、从哪里导入"：探测钻孔工作簿、各采区的体素产物、
以及 ``export_to_excel.py`` 的 2D 降维导出，给出可用性、新鲜度与缺失项。

设计前提：训练可能仍在进行，某采区没有产物是**正常状态**而非错误，
因此这里只报告、不抛异常；真正需要数据时由调用方按报告决定跳过。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import (
    DRILLHOLE_PATH,
    EXCEL_EXPORT_NAMES,
    EXCEL_EXPORT_SEARCH_DIRS,
    INFERENCE_ARTIFACT,
    ORE_BODY_CONTINUITY_SHEETS,
    SEMANTICS_ARTIFACT,
    VOXEL_ARTIFACT_ROOT,
)
from .voxel_grid import VoxelArtifactMissing, available_artifacts, load_area_voxel_meta


def _stat(path: Path) -> dict[str, Any]:
    """文件的轻量元信息；不存在时 ``exists=False``。"""
    try:
        info = path.stat()
    except OSError:
        return {"path": str(path), "exists": False}
    return {
        "path": str(path),
        "exists": True,
        "size_bytes": int(info.st_size),
        "modified": datetime.fromtimestamp(info.st_mtime, tz=timezone.utc).isoformat(
            timespec="seconds"),
    }


def _find_excel_export() -> Path | None:
    """在候选目录里找 ``export_to_excel.py`` 写的 2D 降维产物。"""
    for directory in EXCEL_EXPORT_SEARCH_DIRS:
        for name in EXCEL_EXPORT_NAMES:
            candidate = Path(directory) / name
            if candidate.is_file():
                return candidate
    return None


@dataclass
class DataSourceReport:
    """全部数据源的探测结果。"""

    workbook: dict[str, Any] = field(default_factory=dict)
    excel_export: dict[str, Any] = field(default_factory=dict)
    areas: dict[int, dict[str, Any]] = field(default_factory=dict)
    output_root: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "workbook": self.workbook,
            "excel_export": self.excel_export,
            "areas": {str(k): v for k, v in sorted(self.areas.items())},
            "output_root": self.output_root,
            "notes": list(self.notes),
        }

    def summary(self) -> str:
        """人类可读的一页纸摘要。"""
        lines = ["数据源自动检测", "=" * 52]
        wb = self.workbook
        lines.append(
            f"钻孔工作簿   : {'可用' if wb.get('exists') else '缺失'}  {wb.get('path', '')}")
        if wb.get("exists"):
            lines.append(
                f"               大小 {wb.get('size_bytes', 0):,} B  修改 {wb.get('modified', '')}")

        exp = self.excel_export
        lines.append(
            f"Excel 降维导出: {'可用' if exp.get('exists') else '尚未生成'}  {exp.get('path', '(未找到)')}")
        if not exp.get("exists"):
            lines.append("               回退到按需降维读取 npz（不整载 3-D 体素网格）")

        lines.append("")
        lines.append(f"{'采区':<8}{'钻孔':<8}{'体素产物':<26}{'网格':<20}{'修改时间'}")
        lines.append("-" * 52)
        for area_id, info in sorted(self.areas.items()):
            n_holes = info.get("n_holes")
            holes_txt = str(n_holes) if n_holes is not None else "?"
            artifact = info.get("artifact") or "(无)"
            if info.get("voxel_available") and info.get("shape"):
                shape_txt = "x".join(str(v) for v in info["shape"])
                spacing = info.get("spacing")
                grid_txt = f"{shape_txt} @ {spacing}" if spacing else shape_txt
            else:
                grid_txt = "-"
            lines.append(
                f"{area_id:<8}{holes_txt:<8}{artifact:<26}{grid_txt:<20}"
                f"{info.get('modified', '-')}")

        if self.notes:
            lines.append("")
            for note in self.notes:
                lines.append(f"· {note}")
        return "\n".join(lines)


def detect_area(
    area_id: int,
    *,
    root: str | Path = VOXEL_ARTIFACT_ROOT,
) -> dict[str, Any]:
    """探测单个采区的体素产物。"""
    info: dict[str, Any] = {
        "area_id": int(area_id),
        "voxel_available": False,
        "artifact": None,
        "artifacts_present": available_artifacts(area_id, root=root),
        "orebody_continuity_sheet": ORE_BODY_CONTINUITY_SHEETS.get(int(area_id)),
    }
    for artifact in (SEMANTICS_ARTIFACT, INFERENCE_ARTIFACT):
        try:
            meta = load_area_voxel_meta(area_id, root=root, artifact=artifact)
        except (VoxelArtifactMissing, OSError, ValueError):
            continue
        info.update({
            "voxel_available": True,
            "artifact": artifact,
            "shape": [int(v) for v in meta["shape"]],
            "spacing": [float(v) for v in meta["spacing"]],
            "origin": [float(v) for v in meta["origin"]],
            **_stat(Path(meta["path"])),
        })
        # 语义产物带真值；只有推理产物时"真实矿体（体素）"不可用。
        info["has_ground_truth"] = artifact == SEMANTICS_ARTIFACT
        break
    return info


def drillhole_summary(workbook_path: str | Path) -> dict[str, Any]:
    """读 Sheet1，给出孔数/段数/采区分布；失败时只报告不抛。"""
    info = _stat(Path(workbook_path))
    if not info.get("exists"):
        return info
    try:
        import pandas as pd

        frame = pd.read_excel(workbook_path, sheet_name="Sheet1")
    except Exception as exc:  # noqa: BLE001 - 探测阶段不应因读表失败而中断
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    info["n_segments"] = int(len(frame))
    if "hole_id" in frame.columns:
        info["n_holes"] = int(frame["hole_id"].nunique())
    if "mining_area" in frame.columns:
        counts = frame.groupby("mining_area")["hole_id"].nunique()
        info["holes_by_area"] = {str(int(k)): int(v) for k, v in counts.items()}
    info["columns"] = [str(c) for c in frame.columns]
    return info


def detect_data_sources(
    *,
    workbook_path: str | Path = DRILLHOLE_PATH,
    volume_root: str | Path = VOXEL_ARTIFACT_ROOT,
    areas: tuple[int, ...] = (1, 2, 3),
    output_root: str | Path | None = None,
    read_workbook: bool = True,
) -> DataSourceReport:
    """探测全部数据源。

    Args:
        read_workbook: 为 False 时只做文件存在性检查，不读 Sheet1
            （契约测试里可避免依赖真实工作簿）。
    """
    report = DataSourceReport(output_root=str(output_root or ""))
    report.workbook = (
        drillhole_summary(workbook_path) if read_workbook else _stat(Path(workbook_path))
    )

    export = _find_excel_export()
    report.excel_export = _stat(export) if export else {
        "path": "(未找到)", "exists": False,
    }

    for area_id in areas:
        info = detect_area(int(area_id), root=volume_root)
        holes_by_area = report.workbook.get("holes_by_area") or {}
        if str(int(area_id)) in holes_by_area:
            info["n_holes"] = holes_by_area[str(int(area_id))]
        report.areas[int(area_id)] = info

    missing = [a for a, i in report.areas.items() if not i["voxel_available"]]
    if missing:
        report.notes.append(
            f"采区 {missing} 尚无体素产物：预测矿体无法建模；"
            "真实矿体与钻井岩性依赖工作簿，仍可建模。")
    if not report.excel_export.get("exists"):
        report.notes.append(
            "未找到 Excel 降维导出，改用按需降维读取 npz（只取承载矿体的 XY 列）。")
    return report


__all__ = ["DataSourceReport", "detect_data_sources", "detect_area", "drillhole_summary"]
