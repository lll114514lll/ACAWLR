from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .connectivity import apply_observed_connectivity
from .figures import probability_isosurface_mesh, voxel_boundary_quads
from .run_gempy_modeling import _model_family
from .sources_voxel import extract_component_interfaces
from .voxel_grid import load_area_volume_from_excel, nearest_voxel_index
from ..voxel_output_contract import output_domains
from ..voxel_prediction_config import ENVELOPE_THRESHOLDS

LEVELS = ENVELOPE_THRESHOLDS
LEVEL_COLORS = {0.50: "#2ca25f", 0.70: "#fdae6b", 0.90: "#de2d26"}
UNASSIGNED_COLOR = "#9aa0a6"
GEMPY_COLOR = "#2a78d6"


def _face_group_labels(world, faces, labels, meta):
    if not len(faces):
        return np.zeros(0, dtype=np.int32)
    centers = world[faces].mean(axis=1)
    ix = nearest_voxel_index(np.asarray(meta["x_coords"]), centers[:, 0])
    iy = nearest_voxel_index(np.asarray(meta["y_coords"]), centers[:, 1])
    iz = nearest_voxel_index(np.asarray(meta["z_coords"]), centers[:, 2])
    return np.asarray(labels)[iz, iy, ix].astype(np.int32)


def _axis(ax, bounds, title):
    (x0, x1), (y0, y1), (z0, z1) = bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Elevation Z (m)")
    ax.ticklabel_format(style='plain', axis='both', useOffset=False)
    ax.set_title(title, fontsize=11)
    ax.view_init(elev=24, azim=-58)


def _all_bounds(meta, probability, valid):
    xyz = np.array(np.meshgrid(meta["x_coords"], meta["y_coords"], meta["z_coords"], indexing="xy"))
    finite = np.asarray(valid, dtype=bool)
    points = np.column_stack((
        xyz[0].transpose(2, 0, 1)[finite],
        xyz[1].transpose(2, 0, 1)[finite],
        xyz[2].transpose(2, 0, 1)[finite],
    ))
    if not len(points):
        points = np.column_stack((xyz[0].reshape(-1), xyz[1].reshape(-1), xyz[2].reshape(-1)))
    return tuple((float(points[:, i].min()), float(points[:, i].max())) for i in range(3))


def _run_gempy_models(area, probability, meta, valid, threshold, intersections):
    connectivity = apply_observed_connectivity(
        area_id=area,
        probability=probability,
        voxel_meta=meta,
        intersections=intersections,
        domain_mask=valid,
        threshold=threshold,
    )
    pairs, support_rows = extract_component_interfaces(
        probability,
        meta,
        kind="predicted_component",
        key_prefix=f"EXCEL:P{threshold:.2f}",
        label_prefix=f"Excel prediction P>={threshold:.2f}",
        threshold=threshold,
        domain_mask=valid,
        component_labels=connectivity["component_labels"],
        include_unsupported=True,
        extra_provenance={"source": "Excel voxel prediction + Sheet10/Sheet11 continuity"},
    )
    for pair in pairs:
        pair.provenance["_voxel_meta"] = meta
    label_volume, outcomes, _, _ = _model_family(pairs)
    return connectivity, label_volume, outcomes, support_rows


def _plot_isosurfaces(area, probability, meta, valid, records, output, role='prediction'):
    fig = plt.figure(figsize=(18, 6.8), facecolor="white")
    bounds = _all_bounds(meta, probability, valid)
    legend = [Patch(facecolor=LEVEL_COLORS[level], label=f"P >= {level:.2f}") for level in LEVELS]
    for index, level in enumerate(LEVELS, start=1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        world, faces = probability_isosurface_mesh(
            probability, meta, level=level, domain_mask=valid)
        ax.add_collection3d(Poly3DCollection(
            world[faces], facecolor=LEVEL_COLORS[level],
            edgecolor="none", alpha=0.88))
        if not len(faces):
            ax.text2D(0.1, 0.5, 'No voxels at this probability level', transform=ax.transAxes)
        _axis(ax, bounds, f"Area {area} | {role} | P >= {level:.2f}\n{len(faces):,} isosurface triangles")
    fig.suptitle(
        f"Area {area} {role} | probability isosurfaces",
        fontsize=15, fontweight="bold")
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_voxels(area, probability, meta, valid, records, output, role='prediction',
                 single_color=False):
    fig = plt.figure(figsize=(18, 7), facecolor="white")
    bounds = _all_bounds(meta, probability, valid)
    voxel_color = '#de2d26'
    for index, level in enumerate(LEVELS, start=1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        drawn = valid & (probability >= level)
        parts = [(drawn, voxel_color)] if single_color else [
            (drawn & (probability >= lower) &
             (probability < LEVELS[bin_index + 1] if bin_index + 1 < len(LEVELS) else True),
             LEVEL_COLORS[lower]) for bin_index, lower in enumerate(LEVELS)]
        for mask, color in parts:
            if np.any(mask):
                quads = voxel_boundary_quads(mask, meta)
                if len(quads):
                    ax.add_collection3d(Poly3DCollection(quads, facecolor=color,
                                                         edgecolor="none", alpha=0.84))
        _axis(ax, bounds, f"Area {area} | {role} voxels >= {level:.2f}\n{int(drawn.sum()):,} voxels")
        if not np.any(drawn):
            ax.text2D(0.1, 0.5, 'No voxels at this probability level', transform=ax.transAxes)
    fig.suptitle(
        f"Area {area} {role} | voxel orebody distribution",
        fontsize=15, fontweight="bold")
    if not single_color:
        legend = [Patch(facecolor=LEVEL_COLORS[level],
                        label=f'{level:.2f} <= P < {LEVELS[index + 1]:.2f}'
                        if index + 1 < len(LEVELS) else f'P >= {level:.2f}')
                  for index, level in enumerate(LEVELS)]
        fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .01),
                   ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_continuity_isosurfaces(area, probability, meta, valid, records, output):
    fig = plt.figure(figsize=(18, 6.8), facecolor="white")
    bounds = _all_bounds(meta, probability, valid)
    legend = [Patch(facecolor=LEVEL_COLORS[level], label=f"P >= {level:.2f}") for level in LEVELS]
    for index, level in enumerate(LEVELS, start=1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        world, faces = probability_isosurface_mesh(probability, meta, level=level, domain_mask=valid)
        group = _face_group_labels(world, faces, records[level]["connectivity"]["group_labels"], meta)
        selected = group > 0
        if np.any(selected):
            ax.add_collection3d(Poly3DCollection(
                world[faces[selected]], facecolor=LEVEL_COLORS[level], edgecolor="none", alpha=0.90))
        _axis(ax, bounds, f"Area {area} | continuity only | P >= {level:.2f}\n{int(selected.sum()):,} triangles")
    fig.suptitle(f"Section-result implicit model | Area {area} | Sheet10/Sheet11 continuity only", fontsize=15, fontweight="bold")
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_continuity_voxels(area, probability, meta, valid, records, output):
    fig = plt.figure(figsize=(18, 7), facecolor="white")
    bounds = _all_bounds(meta, probability, valid)
    legend = [Patch(facecolor=LEVEL_COLORS[level], label=f"{level:.2f} <= P < {LEVELS[i + 1]:.2f}" if i < len(LEVELS) - 1 else f"P >= {level:.2f}") for i, level in enumerate(LEVELS)]
    for index, level in enumerate(LEVELS, start=1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        assigned = records[level]["connectivity"]["group_labels"] > 0
        bins = [
            (probability >= 0.50) & (probability < 0.70),
            (probability >= 0.70) & (probability < 0.90),
            probability >= 0.90,
        ]
        drawn = np.zeros(probability.shape, dtype=bool)
        for bin_mask, color in zip(bins, (LEVEL_COLORS[0.50], LEVEL_COLORS[0.70], LEVEL_COLORS[0.90])):
            mask = bin_mask & valid & assigned & (probability >= level)
            if np.any(mask):
                quads = voxel_boundary_quads(mask, meta)
                if len(quads):
                    ax.add_collection3d(Poly3DCollection(quads, facecolor=color, edgecolor="none", alpha=0.88))
            drawn |= mask
        _axis(ax, bounds, f"Area {area} | continuity only | P >= {level:.2f}\n{int(drawn.sum()):,} voxels")
    fig.suptitle(f"Section-result implicit model | Area {area} | continuity-only voxels", fontsize=15, fontweight="bold")
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_continuity_isosurfaces(area, probability, meta, valid, records, output):
    fig = plt.figure(figsize=(18, 6.8), facecolor="white")
    bounds = _all_bounds(meta, probability, valid)
    legend = [Patch(facecolor=LEVEL_COLORS[level], label=f"P >= {level:.2f}") for level in LEVELS]
    for index, level in enumerate(LEVELS, start=1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        world, faces = probability_isosurface_mesh(probability, meta, level=level, domain_mask=valid)
        group = _face_group_labels(world, faces, records[level]["connectivity"]["group_labels"], meta)
        selected = group > 0
        if np.any(selected):
            ax.add_collection3d(Poly3DCollection(
                world[faces[selected]], facecolor=LEVEL_COLORS[level],
                edgecolor="none", alpha=0.90))
        _axis(ax, bounds, f"Area {area} | continuity only | P >= {level:.2f}\n{int(selected.sum()):,} triangles")
    fig.suptitle(f"Section-result implicit model | Area {area} | Sheet10/Sheet11 continuity only", fontsize=15, fontweight="bold")
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_continuity_voxels(area, probability, meta, valid, records, output):
    fig = plt.figure(figsize=(18, 7), facecolor="white")
    bounds = _all_bounds(meta, probability, valid)
    legend = [Patch(facecolor=LEVEL_COLORS[level], label=f"{level:.2f} <= P < {LEVELS[i + 1]:.2f}" if i < len(LEVELS) - 1 else f"P >= {level:.2f}") for i, level in enumerate(LEVELS)]
    for index, level in enumerate(LEVELS, start=1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        assigned = records[level]["connectivity"]["group_labels"] > 0
        bins = [
            (probability >= 0.50) & (probability < 0.70),
            (probability >= 0.70) & (probability < 0.90),
            probability >= 0.90,
        ]
        drawn = np.zeros(probability.shape, dtype=bool)
        for bin_mask, color in zip(bins, (LEVEL_COLORS[0.50], LEVEL_COLORS[0.70], LEVEL_COLORS[0.90])):
            mask = bin_mask & valid & assigned & (probability >= level)
            if np.any(mask):
                quads = voxel_boundary_quads(mask, meta)
                if len(quads):
                    ax.add_collection3d(Poly3DCollection(quads, facecolor=color, edgecolor="none", alpha=0.88))
            drawn |= mask
        _axis(ax, bounds, f"Area {area} | continuity only | P >= {level:.2f}\n{int(drawn.sum()):,} voxels")
    fig.suptitle(f"Section-result implicit model | Area {area} | continuity-only voxel result", fontsize=15, fontweight="bold")
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)

def render_area(area, excel_path, output_root):
    volume = load_area_volume_from_excel(area, excel_path)
    meta = volume["voxel_meta"]
    probability = np.asarray(volume["probability_raw"], dtype=np.float32)
    valid = output_domains(probability, meta)['prediction']
    intersections = pd.read_excel(excel_path, sheet_name=f"area{area}_observed_intersections")
    records = {}
    report = {"area_id": area, "source": {"excel": str(excel_path), "voxel_sheet": volume["sheet_name"], "continuity_sheet": f"Sheet{9 + area}"}, "levels": {}}
    for level in LEVELS:
        connectivity, gempy_labels, outcomes, support = _run_gempy_models(area, probability, meta, valid, level, intersections)
        records[level] = {"connectivity": connectivity, "gempy_label_volume": gempy_labels}
        assignment = connectivity["assignment"].copy()
        assignment.to_csv(output_root / f"area{area}_continuity_assignment_{level:.2f}.csv", index=False, encoding="utf-8-sig")
        report["levels"][f"{level:.2f}"] = {
            "n_prediction_components": int(connectivity["summary"]["n_components"]),
            "n_assigned_components": int(connectivity["summary"]["n_components_assigned"]),
            "assigned_fraction": float(connectivity["summary"]["assigned_fraction"]),
            "n_predicted_voxels": int(connectivity["summary"]["n_predicted_voxels"]),
            "n_assigned_voxels": int(connectivity["summary"]["n_voxels_assigned"]),
            "gempy_modelled_objects": int(sum(item.status == "computed" for item in outcomes)),
            "gempy_failed_objects": int(sum(item.status == "compute_failed" for item in outcomes)),
            "support_rows": support,
        }
    suffix = '_'.join(f'{int(round(level * 100)):03d}' for level in LEVELS)
    iso = output_root / f"gempy_excel_area{area}_probability_isosurfaces_{suffix}.png"
    vox = output_root / f"gempy_excel_area{area}_voxel_distribution_{suffix}.png"
    continuity_iso = output_root / f"剖面结果隐式建模图_area{area}_等值面_{suffix}.png"
    continuity_vox = output_root / f"剖面结果隐式建模图_area{area}_体素_{suffix}.png"
    _plot_isosurfaces(area, probability, meta, valid, records, iso)
    _plot_voxels(area, probability, meta, valid, records, vox)
    _plot_continuity_isosurfaces(area, probability, meta, valid, records, continuity_iso)
    _plot_continuity_voxels(area, probability, meta, valid, records, continuity_vox)
    report["figures"] = {
        "prediction_isosurfaces": str(iso),
        "prediction_voxels": str(vox),
        "continuity_only_isosurfaces": str(continuity_iso),
        "continuity_only_voxels": str(continuity_vox),
    }
    with (output_root / f"gempy_excel_area{area}_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
    print(json.dumps({"area": area, "figures": report["figures"], "levels": report["levels"]}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--excel", type=Path, default=Path("figure/acawlr_all_data_gempy.xlsx"))
    parser.add_argument("--out", type=Path, default=Path("ACAWLR/figure/gempy"))
    parser.add_argument("--areas", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for area in args.areas:
        render_area(area, args.excel, args.out)


if __name__ == "__main__":
    main()






