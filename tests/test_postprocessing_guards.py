import numpy as np
import pandas as pd
import pytest

from ACAWLR.visual.shapley_viz import (
    compute_lith_thickness_shapley,
    plot_thickness_contribution,
)
from ACAWLR.visual.pv_curve import compute_pv_curve


def test_thickness_shapley_drops_nonfinite_rows():
    X = np.array([[1.0, 2.0, 0.0], [np.nan, 1.0, 2.0],
                  [3.0, 4.0, 1.0], [4.0, 5.0, 2.0]])
    y = np.array([0.1, 0.2, 0.8, 0.9])
    values, coef, names = compute_lith_thickness_shapley(
        X, y, ['mud', 'silt', 'sand'])
    assert values.shape == (3, 3)
    assert np.isfinite(values).all()
    assert np.isfinite(coef).all()


def test_thickness_wrapper_derives_missing_thickness(tmp_path):
    frame = pd.DataFrame({
        'depth_from': [0., 10., 20., 30.],
        'depth_to': [5., 20., 35., 55.],
        'target': [0, 1, 0, 1],
        'grain_size': ['泥岩', '泥岩', '粉砂岩', '砂岩'],
    })
    output = plot_thickness_contribution(frame, save_dir=str(tmp_path))
    assert output is not None
    assert (tmp_path / 'ore_thickness_mineralization.png').exists()


def test_pv_curve_rejects_empty_mineralized_target():
    with pytest.raises(ValueError, match='没有矿化样本'):
        compute_pv_curve(np.zeros(12), np.full(12, .5))
