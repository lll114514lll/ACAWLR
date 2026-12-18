"""Render corrected uranium maps into a separate output from archived Excel."""
import argparse
import json
from pathlib import Path

from ACAWLR.geo_modeling.projection_source import load_geology_projection
from ACAWLR.hole_classification import load_sheet9_hole_classification
from ACAWLR.sheet7_reference import load_sheet7_reference
from ACAWLR.visual.style import apply_acawlr_style
from ACAWLR.visual.uranium_viz import write_uranium_comparison


def run(archive, workbook, output, areas=(1, 2)):
    archive, output = Path(archive), Path(output)
    apply_acawlr_style()
    reference = load_sheet7_reference(workbook)
    holes = load_sheet9_hole_classification(workbook, area_ids=areas)
    for area in areas:
        values, x, y, info = load_geology_projection(archive/'voxel'/f'area{area}')
        old = json.loads((archive/'uranium'/f'uranium_compare_{area}.json').read_text(encoding='utf-8'))
        constraint = old['constraint']
        info['comparison_constraints'] = {k: constraint[k] for k in ('distance_scale_m', 'max_distance_m')}
        points = holes[holes.mining_area.eq(area)]
        result = write_uranium_comparison(area, values, x, y, reference, output, info,
            borehole_table=points, constraint_borehole_table=points)
        print(area, result['full_common_domain'], result['standalone_projection'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--workbook', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.workbook, args.out)
