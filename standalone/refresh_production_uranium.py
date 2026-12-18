"""Render connected interwell uranium maps within the saved production geometry."""

import argparse
import hashlib
from pathlib import Path

from ACAWLR.geo_modeling.projection_source import load_production_projection
from ACAWLR.hole_classification import load_sheet9_hole_classification
from ACAWLR.sheet7_reference import load_sheet7_reference
from ACAWLR.visual.style import apply_acawlr_style
from ACAWLR.visual.uranium_viz import write_uranium_comparison


def run(production, workbook, output, area=1):
    apply_acawlr_style()
    workbook = Path(workbook)
    values, grid_x, grid_y, info = load_production_projection(production, area)
    info['reference_workbook'] = str(workbook.resolve())
    info['reference_workbook_sha256'] = hashlib.sha256(workbook.read_bytes()).hexdigest()
    info['comparison_constraints'] = {'distance_scale_m': 500., 'max_distance_m': 2000.}
    info['projection_display'] = {'sigma_m': 75.}
    reference = load_sheet7_reference(workbook)
    holes = load_sheet9_hole_classification(workbook, area_ids=(area,))
    holes = holes.loc[holes.mining_area.eq(area)]
    result = write_uranium_comparison(
        area, values, grid_x, grid_y, reference, output, info,
        borehole_table=holes, constraint_borehole_table=holes)
    print('Production projection:', info['production_domain_voxels'], 'voxels,',
          info['projected_pixels'], 'XY cells')
    print('Native comparison:', result['full_common_domain'])
    print('Saved maps:', Path(output).resolve())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production', type=Path, required=True)
    parser.add_argument('--workbook', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--area', type=int, default=1)
    args = parser.parse_args()
    run(args.production, args.workbook, args.out, args.area)
