#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Create PPT-ready visualizations for the current area1/area2 geo masks.

The source artifact is ``gempy_stratiform_geo_mask.npz``. Model products are
read-only. The occupancy illustration renders all native exposed voxel faces,
without scatter sampling, interpolation or mask expansion. Use an isolated
``--output-root`` and back up existing figures before publishing replacements.
``--occupancy-only`` exports just the standalone PPT image and rendering audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


ROOT = Path(__file__).resolve().parent
DEFAULT_FIGURE_ROOT = ROOT / "figure" / "voxel"


def _edges(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5])
    edges = np.empty(values.size + 1, dtype=float)
    edges[1:-1] = (values[:-1] + values[1:]) / 2.0
    edges[0] = values[0] - (values[1] - values[0]) / 2.0
    edges[-1] = values[-1] + (values[-1] - values[-2]) / 2.0
    return edges


def _local_km(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return (values - values.min()) / 1000.0


def _load_area(area: int, figure_root: Path) -> dict:
    area_dir = figure_root / f"area{area}"
    mask_path = area_dir / "gempy_stratiform_geo_mask.npz"
    probability_path = area_dir / "asppn_probability_inference_raw.npz"
    if not mask_path.exists():
        raise FileNotFoundError(mask_path)
    data = np.load(mask_path, allow_pickle=True)
    mask = np.asarray(data["geo_mask"], dtype=bool)
    x = np.asarray(data["x_coords"], dtype=float)
    y = np.asarray(data["y_coords"], dtype=float)
    z = np.asarray(data["z_coords"], dtype=float)
    spacing = np.asarray(data["spacing"], dtype=float)
    metadata = json.loads(str(data["metadata_json"].item()))

    valid = None
    if probability_path.exists():
        probability = np.load(probability_path, allow_pickle=True)
        candidate = np.asarray(probability["valid_mask"], dtype=bool)
        if candidate.shape == mask.shape:
            valid = candidate

    footprint = mask.any(axis=0)
    thickness = np.where(footprint, mask.sum(axis=0) * spacing[2], np.nan)
    center_z = np.full(footprint.shape, np.nan, dtype=float)
    z3 = z[:, None, None]
    center_z[footprint] = (mask * z3).sum(axis=0)[footprint] / mask.sum(axis=0)[footprint]
    z_layers = mask.any(axis=(1, 2))
    stats = {
        "area": area,
        "mask_voxels": int(mask.sum()),
        "mask_xy_cells": int(footprint.sum()),
        "mask_layers": int(z_layers.sum()),
        "grid_shape_zyx": list(mask.shape),
        "grid_spacing_m_xyz": spacing.tolist(),
        "x_range_m": [float(x.min()), float(x.max())],
        "y_range_m": [float(y.min()), float(y.max())],
        "z_range_m": [float(z.min()), float(z.max())],
        "thickness_m": {
            "median": float(np.nanmedian(thickness)),
            "p90": float(np.nanquantile(thickness, 0.90)),
            "max": float(np.nanmax(thickness)),
        },
        "metadata": metadata,
    }
    if valid is not None:
        valid_footprint = valid.any(axis=0)
        stats["valid_support_xy_cells"] = int(valid_footprint.sum())
        stats["mask_xy_cells_over_valid_support"] = float(
            footprint.sum() / valid_footprint.sum()) if valid_footprint.any() else None

    return {
        "area": area,
        "mask": mask,
        "x": x,
        "y": y,
        "z": z,
        "spacing": spacing,
        "footprint": footprint,
        "thickness": thickness,
        "center_z": center_z,
        "valid": valid,
        "stats": stats,
        "source_mask": str(mask_path.resolve()),
        "source_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    }


def _style_axes(ax):
    ax.grid(color="#d9dee7", linewidth=0.6, alpha=0.8)
    ax.set_facecolor("#f7f9fc")
    for spine in ax.spines.values():
        spine.set_color("#b8c2d1")


def _mask_occupancy_points(item: dict) -> np.ndarray:
    """Return every occupied native voxel centre in local plotting coordinates."""
    mask = np.asarray(item['mask'], dtype=bool)
    spacing = np.asarray(item['spacing'], dtype=float)
    axes = [np.asarray(item[name], dtype=float) for name in 'xyz']
    if mask.ndim != 3 or not mask.any():
        raise ValueError('A nonempty three-dimensional mask is required')
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('Three finite positive voxel spacings are required')
    for axis, coords in enumerate(axes):
        if coords.ndim != 1 or len(coords) != mask.shape[2-axis] or not np.isfinite(coords).all():
            raise ValueError('Mask shape must match finite XYZ coordinate vectors')
        if len(coords) > 1 and not np.allclose(np.diff(coords), spacing[axis], rtol=0, atol=1e-7):
            raise ValueError('Coordinate intervals must match voxel spacing')
    iz, iy, ix = np.nonzero(mask)
    return np.column_stack(((axes[0][ix] - axes[0][0]) / 1000.,
                            (axes[1][iy] - axes[1][0]) / 1000.,
                            axes[2][iz]))


def _draw_mask_occupancy(ax, item: dict, focus_mask=False, *,
                         vertical_exaggeration=1., elevation=24., azimuth=-58.):
    if not np.isfinite([vertical_exaggeration, elevation, azimuth]).all() or vertical_exaggeration <= 0:
        raise ValueError('Camera angles must be finite and vertical exaggeration positive')
    points = _mask_occupancy_points(item)
    color_scale = colors.Normalize(vmin=float(points[:, 2].min()),
                                   vmax=float(points[:, 2].max()))
    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               c=points[:, 2], cmap='viridis', norm=color_scale,
               s=7.0, alpha=.82, linewidths=0, depthshade=False)
    spans = []
    for axis, name in enumerate('xyz'):
        coords = np.asarray(item[name], dtype=float)
        half = float(item['spacing'][axis]) / 2
        limits = np.array([coords[0]-half, coords[-1]+half])
        if axis < 2:
            limits = (limits - coords[0]) / 1000.
        if focus_mask:
            limits = np.array([points[:, axis].min(), points[:, axis].max()])
            padding = max(float(np.ptp(limits))*.06,
                          float(item['spacing'][axis])/(1000. if axis < 2 else 1.))
            limits += np.array([-padding, padding])
        getattr(ax, f'set_{name}lim')(*limits)
        spans.append(float(np.ptp(limits)) / (1000. if axis == 2 else 1.))
    spans[2] *= vertical_exaggeration
    ax.set_box_aspect(spans)
    ax.view_init(elev=elevation, azim=azimuth)
    return points


def _plot_occupancy(item: dict, output: Path, *,
                    vertical_exaggeration=1., elevation=24., azimuth=-58.):
    """Create the label-free PPT occupancy illustration without point sampling."""
    fig = plt.figure(figsize=(12, 9), facecolor='white')
    try:
        ax = fig.add_subplot(111, projection='3d')
        points = _draw_mask_occupancy(
            ax, item, focus_mask=True, vertical_exaggeration=vertical_exaggeration,
            elevation=elevation, azimuth=azimuth)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_ticklabels([])
            axis._axinfo['grid'].update(color=(.70, .74, .78, .50), linewidth=.6)
            axis.set_pane_color((.97, .98, .99, 1.))
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        fig.savefig(output, dpi=260, facecolor='white', bbox_inches='tight', pad_inches=.03)
    finally:
        plt.close(fig)
    return {
        'area': item['area'], 'renderer': 'all_native_voxel_centres_as_dense_opaque_scatter',
        'occupied_voxels': int(np.count_nonzero(item['mask'])),
        'footprint_cells': int(np.count_nonzero(np.any(item['mask'], axis=0))),
        'plotted_voxel_centres': len(points), 'point_subsampling': False,
        'mask_dilation': False, 'interpolation': False,
        'vertical_exaggeration': float(vertical_exaggeration),
        'camera_elevation_deg': float(elevation), 'camera_azimuth_deg': float(azimuth),
        'native_coordinates_unchanged': True,
        'color': 'viridis_by_voxel_elevation', 'marker_area_pt2': 7.0,
        'marker_alpha': .82,
        'coordinate_units': 'local_XY_km_elevation_Z_m',
        'camera_extent': 'occupied_mask_bounds_with_padding_not_full_inference_grid',
        'source_mask': item.get('source_mask'), 'source_sha256': item.get('source_sha256'),
        'note': 'All native occupied voxel centres are plotted. Axis aspect and camera changes affect display only; no gaps are filled or support added.',
    }


def _add_area_label(fig, area: int, stats: dict):
    fig.text(
        0.015,
        0.975,
        f"Area {area} | Geological mask from GemPy + observed mineralized intervals",
        ha="left",
        va="top",
        fontsize=17,
        fontweight="bold",
        color="#172033",
    )
    fig.text(
        0.985,
        0.975,
        f"{stats['mask_voxels']:,} voxels  |  {stats['mask_xy_cells']:,} XY cells  |  "
        f"median thickness {stats['thickness_m']['median']:.1f} m",
        ha="right",
        va="top",
        fontsize=9.5,
        color="#58657a",
    )


def _plot_overview(item: dict, output: Path):
    area = item["area"]
    mask, x, y, z = item["mask"], item["x"], item["y"], item["z"]
    footprint, thickness = item["footprint"], item["thickness"]
    valid = item["valid"]
    stats = item["stats"]
    x_local, y_local = _local_km(x), _local_km(y)
    xe, ye = _edges(x_local), _edges(y_local)

    layer_counts = mask.sum(axis=(1, 2))
    z_peak = int(np.argmax(layer_counts))
    y_counts = mask[:, :, :].sum(axis=(0, 2))
    x_counts = mask[:, :, :].sum(axis=(0, 1))
    yi = int(np.argmax(y_counts))
    xi = int(np.argmax(x_counts))

    fig = plt.figure(figsize=(16, 9), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.985, bottom=0.07, top=0.89,
                          wspace=0.27, hspace=0.34)
    _add_area_label(fig, area, stats)

    ax = fig.add_subplot(gs[0, 0])
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("white")
    mesh = ax.pcolormesh(xe, ye, thickness, cmap=cmap, shading="auto", vmin=0,
                         vmax=max(1.0, float(np.nanpercentile(thickness, 98))))
    if valid is not None:
        valid_footprint = valid.any(axis=0)
        ax.contour(x_local, y_local, valid_footprint, levels=[0.5], colors="#243447",
                   linewidths=1.0, linestyles="--")
    ax.set_title("Plan view: mask thickness", loc="left", fontweight="bold")
    ax.set_xlabel("Local X (km)")
    ax.set_ylabel("Local Y (km)")
    _style_axes(ax)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("Mask thickness (m)")
    handles = [Patch(facecolor="#e6782f", label="Geo mask footprint")]
    if valid is not None:
        handles.append(Line2D([0], [0], color="#243447", linestyle="--", label="Valid support footprint"))
    ax.legend(handles=handles, loc="upper right", fontsize=7.5, frameon=True)

    ax = fig.add_subplot(gs[0, 1])
    z_edges = _edges(z)
    section = mask[:, yi, :]
    section_data = np.where(section, 1.0, np.nan)
    ax.pcolormesh(xe, z_edges, section_data, cmap=colors.ListedColormap(["#d95f3d"]),
                  shading="auto", vmin=0, vmax=1)
    ax.axhline(z[z_peak], color="#394b63", linewidth=0.9, linestyle=":")
    ax.set_title(f"Longitudinal section at Y={y[yi]:.0f} m", loc="left", fontweight="bold")
    ax.set_xlabel("Local X (km)")
    ax.set_ylabel("Elevation Z (m)")
    _style_axes(ax)
    ax.text(0.02, 0.04, f"occupied voxels: {int(section.sum()):,}", transform=ax.transAxes,
            fontsize=8, color="#58657a", bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))

    ax = fig.add_subplot(gs[0, 2])
    section = mask[:, :, xi]
    section_data = np.where(section, 1.0, np.nan)
    ax.pcolormesh(ye, z_edges, section_data, cmap=colors.ListedColormap(["#4c78a8"]),
                  shading="auto", vmin=0, vmax=1)
    ax.axhline(z[z_peak], color="#394b63", linewidth=0.9, linestyle=":")
    ax.set_title(f"Transverse section at X={x[xi]:.0f} m", loc="left", fontweight="bold")
    ax.set_xlabel("Local Y (km)")
    ax.set_ylabel("Elevation Z (m)")
    _style_axes(ax)
    ax.text(0.02, 0.04, f"occupied voxels: {int(section.sum()):,}", transform=ax.transAxes,
            fontsize=8, color="#58657a", bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))

    ax = fig.add_subplot(gs[1, 0])
    valid_thickness = thickness[np.isfinite(thickness)]
    bins = np.arange(0, max(10, np.ceil(valid_thickness.max() / 10) * 10 + 10), 10)
    ax.hist(valid_thickness, bins=bins, color="#e6782f", edgecolor="white", linewidth=0.5)
    ax.axvline(np.nanmedian(thickness), color="#243447", linewidth=1.5, linestyle="--", label="median")
    ax.axvline(np.nanquantile(thickness, .9), color="#4c78a8", linewidth=1.5, linestyle=":", label="P90")
    ax.set_title("Thickness distribution", loc="left", fontweight="bold")
    ax.set_xlabel("Mask thickness (m)")
    ax.set_ylabel("XY cells")
    ax.legend(fontsize=8)
    _style_axes(ax)

    ax = fig.add_subplot(gs[1, 1], projection="3d")
    _draw_mask_occupancy(ax, item)
    ax.set_title("3D mask occupancy", loc="left", fontweight="bold", pad=10)
    ax.set_xlabel("X (km)", labelpad=1)
    ax.set_ylabel("Y (km)", labelpad=1)
    ax.set_zlabel("Z (m)", labelpad=1)
    ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    meta = stats["metadata"]
    lines = [
        "WHAT THE MASK MEANS",
        "",
        "�?Post-inference geological constraint",
        "�?GemPy Sheet10/11 layer positions",
        "  fused with Sheet1 observed intervals",
        "�?Boolean occupied voxel: inside the",
        "  interpreted stratiform mineralization domain",
        "",
        "PPT TAKEAWAY",
        "",
        f"�?footprint: {stats['mask_xy_cells']:,} XY cells",
        f"�?vertical coverage: {stats['mask_layers']} layers",
        f"�?thickness: {stats['thickness_m']['median']:.1f} / "
        f"{stats['thickness_m']['p90']:.1f} / {stats['thickness_m']['max']:.1f} m",
        "  (median / P90 / max)",
        "",
        f"�?source weights: Sheet10/11 {meta.get('source_weights', {}).get('Sheet10_11', 0):.1f}, "
        f"Sheet1 {meta.get('source_weights', {}).get('Sheet1', 0):.1f}",
    ]
    ax.text(0.02, 0.96, "\n".join(lines), va="top", ha="left", fontsize=10.5,
            color="#243447", linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.75", facecolor="#f3f6fa", edgecolor="#ccd5e2"))

    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def _plot_comparison(items: list[dict], output: Path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), dpi=180, facecolor="white")
    fig.subplots_adjust(left=.055, right=.96, bottom=.08, top=.88, wspace=.22, hspace=.3)
    fig.text(.015, .965, "Area 1 / Area 2 geological mask comparison", fontsize=18,
             fontweight="bold", color="#172033", ha="left", va="top")
    fig.text(.985, .965, "Same mask semantics; independent local coordinate origins",
             fontsize=9.5, color="#58657a", ha="right", va="top")

    vmax = max(float(np.nanpercentile(item["thickness"], 98)) for item in items)
    for row, item in enumerate(items):
        x_local, y_local = _local_km(item["x"]), _local_km(item["y"])
        xe, ye = _edges(x_local), _edges(y_local)
        ax = axes[row, 0]
        mesh = ax.pcolormesh(xe, ye, item["thickness"], cmap="YlOrRd", shading="auto", vmin=0, vmax=vmax)
        ax.set_title(f"Area {item['area']} �?plan thickness", loc="left", fontweight="bold")
        ax.set_xlabel("Local X (km)")
        ax.set_ylabel("Local Y (km)")
        _style_axes(ax)
        ax.text(.02, .93, f"{item['stats']['mask_xy_cells']:,} XY cells | "
                f"median {item['stats']['thickness_m']['median']:.1f} m",
                transform=ax.transAxes, fontsize=8.5, color="#243447",
                bbox=dict(facecolor="white", alpha=.85, edgecolor="none"))

        ax = axes[row, 1]
        mask = item["mask"]
        y_counts = mask.sum(axis=(0, 2))
        yi = int(np.argmax(y_counts))
        section = mask[:, yi, :]
        ax.pcolormesh(xe, _edges(item["z"]), np.where(section, 1, np.nan),
                      cmap=colors.ListedColormap(["#d95f3d"]), shading="auto", vmin=0, vmax=1)
        ax.set_title(f"Area {item['area']} �?representative section", loc="left", fontweight="bold")
        ax.set_xlabel("Local X (km)")
        ax.set_ylabel("Elevation Z (m)")
        _style_axes(ax)

    cbar = fig.colorbar(mesh, ax=axes[:, 0], pad=.02, fraction=.035)
    cbar.set_label("Mask thickness (m)")
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--areas", nargs="+", type=int, default=[1, 2], choices=[1, 2])
    parser.add_argument("--figure-root", type=Path, default=DEFAULT_FIGURE_ROOT)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--occupancy-only", action="store_true",
                        help="Write only the standalone voxel-centre PPT illustration and its audit")
    parser.add_argument("--vertical-exaggeration", type=float, default=1.,
                        help="Standalone occupancy Z/XY display-scale ratio; does not change coordinates")
    parser.add_argument("--elevation", type=float, default=24.)
    parser.add_argument("--azimuth", type=float, default=-58.)
    args = parser.parse_args()

    output_root = args.output_root or (args.figure_root / "mask_ppt")
    output_root.mkdir(parents=True, exist_ok=True)
    items = [_load_area(area, args.figure_root) for area in args.areas]

    for item in items:
        area_dir = output_root / f"area{item['area']}"
        area_dir.mkdir(parents=True, exist_ok=True)
        occupancy = _plot_occupancy(
            item, area_dir / f"area{item['area']}_mask_3d_occupancy.png",
            vertical_exaggeration=args.vertical_exaggeration,
            elevation=args.elevation, azimuth=args.azimuth)
        (area_dir / f"area{item['area']}_mask_3d_occupancy.json").write_text(
            json.dumps(occupancy, indent=2), encoding='utf-8')
        if args.occupancy_only:
            continue
        _plot_overview(item, area_dir / f"area{item['area']}_mask_overview.png")
        (area_dir / f"area{item['area']}_mask_stats.json").write_text(
            json.dumps(item["stats"], ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.occupancy_only and len(items) > 1:
        _plot_comparison(items, output_root / "area1_area2_mask_comparison.png")

    summary = [item["stats"] for item in items]
    if not args.occupancy_only:
        (output_root / "mask_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PPT mask figures written to: {output_root}")
    for item in items:
        stats = item["stats"]
        print(f"area{item['area']}: voxels={stats['mask_voxels']:,}, "
              f"xy_cells={stats['mask_xy_cells']:,}, layers={stats['mask_layers']}, "
              f"thickness median/p90/max={stats['thickness_m']['median']:.1f}/"
              f"{stats['thickness_m']['p90']:.1f}/{stats['thickness_m']['max']:.1f} m")


if __name__ == "__main__":
    main()
