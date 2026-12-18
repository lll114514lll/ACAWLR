from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--areas", nargs="+", type=int, choices=(1, 2), default=(1, 2))
    parser.add_argument("--figure-root", type=Path, default=ROOT / "figure" / "voxel")
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    output_root = args.output_root or args.figure_root / "mask_ppt"
    for area in args.areas:
        data = np.load(args.figure_root / f"area{area}" / "gempy_stratiform_geo_mask.npz")
        mask = np.asarray(data["geo_mask"], dtype=bool)
        x, y, z = (np.asarray(data[key], dtype=float) for key in ("x_coords", "y_coords", "z_coords"))
        spacing = np.asarray(data["spacing"], dtype=float)
        rows, cols = np.nonzero(mask.any(axis=0))
        count = mask.sum(axis=0)[rows, cols]
        height = count * spacing[2]
        center = (mask * z[:, None, None]).sum(axis=0)[rows, cols] / count
        stride = max(1, int(np.ceil(len(rows) / 2500)))
        x = (x - x.min()) / 1000
        y = (y - y.min()) / 1000
        dx = float(np.median(np.diff(x))) if len(x) > 1 else .1
        dy = float(np.median(np.diff(y))) if len(y) > 1 else .1
        fig = plt.figure(figsize=(10, 8), facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        ax.bar3d(x[cols][::stride] - dx / 2, y[rows][::stride] - dy / 2,
                 (center - height / 2)[::stride], dx, dy, height[::stride],
                 color="#e6782f", edgecolor="#9a4826", linewidth=.08, alpha=.9)
        ax.view_init(elev=28, azim=-55)
        ax.set_axis_off()
        ax.set_box_aspect((max(np.ptp(x), .1), max(np.ptp(y), .1), max(np.ptp(z) / 1000, .1)))
        output = output_root / f"area{area}" / f"area{area}_mask_3d.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=260, facecolor="white", bbox_inches="tight", pad_inches=.02)
        plt.close(fig)
        print(output)


if __name__ == "__main__":
    main()