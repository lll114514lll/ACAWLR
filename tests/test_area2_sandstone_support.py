import numpy as np
import pandas as pd

from ACAWLR.visual.lithology_mapper import (
    _sandstone_influence_radius,
    draw_lithology_thickness_direct,
)


def _sp():
    gx = np.linspace(0.0, 2000.0, 81)
    gy = np.linspace(0.0, 2000.0, 81)
    xx, yy = np.meshgrid(gx, gy)
    return {
        'grid_x': gx, 'grid_y': gy, 'grid_xx': xx, 'grid_yy': yy,
        'x_min': 0.0, 'x_max': 2000.0, 'y_min': 0.0, 'y_max': 2000.0,
        'x_span': 2000.0, 'y_span': 2000.0,
        'fig_width': 8, 'fig_height': 8, 'marker_size': 10,
    }


def _sandstone():
    rows = []
    points = [(500, 500), (700, 500), (600, 700),
              (1300, 1300), (1500, 1300), (1400, 1500)]
    for i, (x, y) in enumerate(points):
        rows.append({
            'mining_area': np.int64(2), 'hole_id': f'H{i}', 'x': x, 'y': y,
            'depth_from': 0.0, 'depth_to': 10.0 + i,
            'rock_type': '红色砂岩' if i < 3 else '灰色砂岩',
        })
    return pd.DataFrame(rows)


def test_area2_radius_resolution_accepts_numpy_integer_and_string():
    df = _sandstone()
    for area in (2, '2', np.int64(2), None):
        assert _sandstone_influence_radius(df, 'sandstone', None, area) == 600.0
    assert _sandstone_influence_radius(df, 'mudstone', None, 2) is None
    assert _sandstone_influence_radius(df.assign(mining_area=1), 'sandstone', None, 1) is None


def test_area2_sandstone_support_is_strict_and_1000m_is_wider():
    df, sp = _sandstone(), _sp()
    grid600 = draw_lithology_thickness_direct(
        df, sp, 'sandstone', None, area_key=2, render=False)
    grid1000 = draw_lithology_thickness_direct(
        df, sp, 'sandstone', None, area_key=2,
        influence_radius_m=1000.0, render=False)

    qx, qy = np.meshgrid(sp['grid_x'], sp['grid_y'])
    pts = df[['x', 'y']].to_numpy()
    nearest = np.sqrt(np.min((qx[..., None] - pts[:, 0]) ** 2
                             + (qy[..., None] - pts[:, 1]) ** 2, axis=-1))
    assert np.all(grid600[nearest > 600.0] == 0.0)
    assert np.any(grid600[nearest < 600.0] > 0.0)
    assert np.count_nonzero(grid1000) > np.count_nonzero(grid600)
    assert grid600.shape == grid1000.shape == (81, 81)


def test_ore_idw_radius_override_limits_interpolation_support():
    df = _sandstone().assign(target=1, mineralized=1)
    sp = _sp()
    grid_50m = draw_lithology_thickness_direct(
        df, sp, 'ore', area_key=2, idw_radius_m=50.0, render=False)
    grid_500m = draw_lithology_thickness_direct(
        df, sp, 'ore', area_key=2, idw_radius_m=500.0, render=False)

    assert grid_50m[40, 40] == 0.0
    assert grid_500m[40, 40] > 0.0
    assert np.count_nonzero(grid_50m) < np.count_nonzero(grid_500m)
