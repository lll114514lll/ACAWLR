import numpy as np
import pandas as pd

from ACAWLR.voxel_prediction import build_voxel_from_intervals


def test_redox_target_is_interval_raster_without_smoothing_or_dilation():
    frame = pd.DataFrame([
        {'mining_area': 1, 'hole_id': 'H1', 'x': 0.0, 'y': 0.0,
         'depth_from': 0.0, 'depth_to': 10.0, 'elevation': 100.0,
         'z_center_absolute': 95.0, 'z_top_absolute': 100.0,
         'z_bottom_absolute': 90.0, 'reference_elevation': 100.0,
         'grain_size': '砂岩', 'target': 0.0,
         'redox_class_target': 1, 'redox_target_mask': True,
         'redox_conflict': False, 'redox_source_code': 2},
    ])
    _, _, meta = build_voxel_from_intervals(
        frame, feature_columns=[], target_column='target',
        voxel_size=(10.0, 10.0, 5.0), xy_bandwidth=10.0,
        z_bandwidth=5.0, pad_to=1, x_range=(-5.0, 5.0),
        y_range=(-5.0, 5.0))
    redox = meta['redox']
    assert not redox['target_smoothed']
    assert not redox['target_dilated']
    assert redox['observed_mask'].sum() > 0
    assert np.all(redox['target_grid'][redox['observed_mask']] == 1)
    assert np.all(redox['hole_code_grid'][redox['observed_mask']] == 0)


def test_conflicting_redox_evidence_is_removed_from_observed_mask():
    rows = []
    for target, source in [(0, 1), (1, 2)]:
        rows.append({
            'mining_area': 1, 'hole_id': f'H{target}', 'x': 0.0, 'y': 0.0,
            'depth_from': 0.0, 'depth_to': 10.0, 'elevation': 100.0,
            'z_center_absolute': 95.0, 'z_top_absolute': 100.0,
            'z_bottom_absolute': 90.0, 'reference_elevation': 100.0,
            'grain_size': '砂岩', 'target': 0.0,
            'redox_class_target': target, 'redox_target_mask': True,
            'redox_conflict': False, 'redox_source_code': source,
        })
    _, _, meta = build_voxel_from_intervals(
        pd.DataFrame(rows), feature_columns=[], target_column='target',
        voxel_size=(10.0, 10.0, 5.0), xy_bandwidth=10.0,
        z_bandwidth=5.0, pad_to=1, x_range=(-5.0, 5.0),
        y_range=(-5.0, 5.0))
    redox = meta['redox']
    assert redox['conflict_mask'].sum() > 0
    assert not np.any(redox['observed_mask'] & redox['conflict_mask'])
