import pandas as pd

from ACAWLR.data_utils import read_drillhole_data
from ACAWLR.run_example import compute_spatial_params


def test_read_drillhole_data_preserves_audited_coordinates(monkeypatch):
    source = pd.DataFrame([
        {'hole_id': 'A', 'x': 708000.0, 'y': 4671500.0,
         'depth_from': 0.0, 'depth_to': 5.0, 'rock_type': '砂岩'},
        {'hole_id': 'B', 'x': 708685.0, 'y': 4671600.0,
         'depth_from': 0.0, 'depth_to': 5.0, 'rock_type': '砂岩'},
    ])
    monkeypatch.setattr(pd, 'read_excel', lambda path: source.copy())

    loaded = read_drillhole_data('audited.xlsx')

    pd.testing.assert_frame_equal(
        loaded[['hole_id', 'x', 'y']], source[['hole_id', 'x', 'y']])
    assert 'coordinate_qc_audit' not in loaded.attrs


def test_spatial_params_use_full_audited_extent_without_outlier_warnings(capsys):
    frame = pd.DataFrame([
        {'mining_area': 2, 'hole_id': 'A', 'x': 708000.0,
         'y': 4671500.0, 'z_absolute': 100.0, 'target': 0},
        {'mining_area': 2, 'hole_id': 'B', 'x': 708685.0,
         'y': 4671600.0, 'z_absolute': 95.0, 'target': 1},
    ])

    params = compute_spatial_params(frame)

    assert params['x_min'] == 708000.0
    assert params['x_max'] == 708685.0
    assert len(params['hole_positions']) == 2
    assert '坐标异常' not in capsys.readouterr().out
