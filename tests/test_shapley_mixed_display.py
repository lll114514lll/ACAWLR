import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from ACAWLR.visual.shapley_viz import (
    ShapleyExplainer,
    _display_column,
    plot_shapley_dependence,
    plot_shapley_spatial,
)


def _explainer():
    exp = ShapleyExplainer('ols')
    exp.X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]], dtype=np.float32)
    exp.shap_values = np.array([[.1, -.1], [.2, .1], [.3, -.2], [.4, .2]])
    exp.base_values = 0.5
    exp.feature_names = ['numeric_text', 'category']
    return exp


def test_display_column_converts_numeric_strings_and_stable_categories():
    exp = _explainer()
    display = pd.DataFrame({
        'category': ['beta', 'alpha', 'beta', 'gamma'],
        'numeric_text': ['1.0', '2.0', '3.0', '4.0'],
    })
    numeric, is_cat, _, _ = _display_column(exp, 0, display, 4)
    np.testing.assert_allclose(numeric, [1, 2, 3, 4])
    assert not is_cat
    codes, is_cat, labels, _ = _display_column(exp, 1, display, 4)
    assert is_cat
    assert labels == {0.0: 'alpha', 1.0: 'beta', 2.0: 'gamma'}
    np.testing.assert_allclose(codes, [1, 0, 1, 2])


def test_mixed_display_dependence_and_spatial_do_not_call_isfinite_on_objects(tmp_path):
    exp = _explainer()
    display = pd.DataFrame({
        'numeric_text': ['1.0', '2.0', '3.0', '4.0'],
        'category': ['beta', 'alpha', 'beta', 'gamma'],
    })
    dep = plot_shapley_dependence(
        exp, 0, interaction_idx=1, save_dir=tmp_path,
        display_values=display)
    assert dep.endswith('.png')

    spatial_data = pd.DataFrame({
        'mining_area': [2, 2, 2, 2], 'hole_id': ['A', 'A', 'B', 'B'],
        'x': [0, 0, 1, 1], 'y': [0, 0, 1, 1],
        'seg_thickness': [1, 2, 1, 2],
        'numeric_text': display.numeric_text,
        'category': display.category,
    })
    path = plot_shapley_spatial(
        exp, spatial_data[['x', 'y']].to_numpy(), feature_idx=1,
        save_dir=tmp_path, display_values=display, spatial_data=spatial_data)
    assert path.endswith('.png')


def test_shapley_fit_rejects_nonfinite_or_object_model_matrix():
    exp = ShapleyExplainer('ols')
    with pytest.raises(ValueError, match='二维且全部有限'):
        exp.fit(np.array([0.0, 1.0]), np.array([['bad'], ['2']]),
                feature_names=['x'])
    with pytest.raises(ValueError, match='二维且全部有限'):
        exp.fit(np.array([0.0, 1.0]), np.array([[1.0], [np.inf]]),
                feature_names=['x'])
