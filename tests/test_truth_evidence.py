import pandas as pd

from ACAWLR.truth_evidence import fuse_interval_truth


def test_three_source_union_preserves_conflict_and_thickness():
    intervals = pd.DataFrame([{
        'mining_area': 1, 'hole_id': 'H1', 'x': 1., 'y': 2., 'elevation': 100.,
        'depth_from': 0., 'depth_to': 10., 'mineralized': 0., 'target': 0.,
        'source_interval_id': 's1', 'z_top_absolute': 100., 'z_bottom_absolute': 90.,
    }])
    assays = pd.DataFrame([{
        'area_id': 1, 'hole_id_norm': 'h1', 'x': 1., 'y': 2.,
        'collar_elevation_m': 100., 'top_z_m': 98., 'bottom_z_m': 94.,
        'grade_pct': .01, 'source_sheet': 'Sheet10', 'source_row': 4,
        'qc_status': 'valid',
    }])
    output, audit = fuse_interval_truth(intervals, assays)
    assert abs((output.depth_to - output.depth_from).sum() - 10.) < 1e-9
    assert output.target.sum() == 1
    assert output.truth_conflict.any()
    assert audit['conflicting_intervals'] == 1
