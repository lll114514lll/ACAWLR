"""Standalone Excel-only triangle-integral and bundle-hash verification."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def verify(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text('utf-8'))
    for relative, expected in manifest['sha256'].items():
        path = (root / relative).resolve()
        if root.resolve() not in path.parents:
            raise ValueError('path outside bundle')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f'hash mismatch: {relative}')
    tables = pd.read_excel(root / 'calculation_chain.xlsx', sheet_name=None)
    for row in tables['scenarios'].itertuples():
        vertices = tables['vertices'][tables['vertices'].scenario.eq(row.scenario)].sort_values('vertex')
        faces = tables['triangles'][tables['triangles'].scenario.eq(row.scenario)]
        indices = faces[['vertex0', 'vertex1', 'vertex2']].to_numpy(int)
        points = vertices[['x_offset_m', 'y_offset_m']].to_numpy()[indices]
        first, second = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
        areas = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / 2
        heights = (vertices.top_z_m - vertices.bottom_z_m).to_numpy()[indices]
        grades = vertices.grade_pct.to_numpy()[indices]
        volume = (areas * heights.mean(axis=1)).sum()
        metal = (areas * (grades.sum(axis=1) * heights.sum(axis=1) +
                          (grades * heights).sum(axis=1)) / 12).sum() * manifest['density_t_m3'] / 100
        if not np.allclose([volume, metal], [row.volume_m3, row.contained_metal_t], rtol=1e-9, atol=1e-6):
            raise ValueError(f'integral mismatch: {row.scenario}')
        print(f'{row.scenario}: volume={volume:.6f} m3; metal={metal:.6f} t')
    totals = tables['area_totals']
    if not np.allclose(totals.baseline_metal_t + totals.supplemental_metal_t,
                       totals.combined_scenario_metal_t):
        raise ValueError('area total mismatch')
    print(f'Verified {len(manifest["sha256"])} file hashes and {len(tables["scenarios"])} surface integrals.')


if __name__ == '__main__':
    verify(Path(__file__).resolve().parent)
