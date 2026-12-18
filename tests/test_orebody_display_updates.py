import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from ACAWLR.geo_modeling.render_excel_gempy_thresholds import _plot_voxels, LEVELS
from ACAWLR.visual.grade_viz import _sample_supported_grade_on_surface
from ACAWLR.geo_modeling.geology_products import plot_geology_projection


def test_unclassified_borehole_without_probability_remains_visible(tmp_path, monkeypatch):
    values = np.full((5, 5), .4)
    values[0, 0] = np.nan
    meta = {'x_coords': np.arange(5) * 50., 'y_coords': np.arange(5) * 50.,
            'spacing': (50., 50., 5.)}
    holes = pd.DataFrame({'hole_id': ['barren', 'mineralized'],
                          'x': [0., 100.], 'y': [0., 100.],
                          'probability': [np.nan, .4]})
    captured = []
    monkeypatch.setattr(Figure, 'savefig', lambda figure, *args, **kwargs: captured.append(figure))
    plot_geology_projection(values, meta, tmp_path / 'projection.png', 'Area1',
                            borehole_table=holes)
    offsets = [np.asarray(collection.get_offsets()) for collection in captured[0].axes[0].collections]
    assert any(np.array_equal(points, [[0., 0.]]) for points in offsets)
    assert any(np.array_equal(points, [[100., 100.]]) for points in offsets)
    assert np.isnan(values[0, 0])
    assert np.isnan(holes.loc[0, 'probability'])


def test_red_white_voxels_are_single_red_without_probability_legend(tmp_path, monkeypatch):
    probability = np.full((3, 3, 3), .8)
    probability[0, 0, 0] = .95
    valid = np.ones_like(probability, dtype=bool)
    valid[:, 2, 2] = False
    meta = {'x_coords': np.arange(3.), 'y_coords': np.arange(3.),
            'z_coords': np.arange(3.), 'spacing': (1., 1., 1.), 'origin': (0., 0., 0.)}
    captured = []
    original = Figure.savefig

    def save(figure, *args, **kwargs):
        captured.append(figure)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', save)
    path = tmp_path / 'voxel_red_white_3d.png'
    _plot_voxels(1, probability, meta, valid, {}, path, single_color=True)
    figure = captured[0]
    assert path.exists()
    assert not figure.legends
    assert len(figure.axes) == len(LEVELS)
    for axis in figure.axes:
        for collection in axis.collections:
            colors = np.asarray(collection.get_facecolor())
            np.testing.assert_allclose(colors[:, :3],
                                       np.tile(to_rgba('#de2d26')[:3], (len(colors), 1)))
    plt.close(figure)


def test_grade_surface_sampling_preserves_vertical_values_and_missing_support():
    body = np.zeros((12, 5, 5), dtype=bool)
    body[1:4, 1:4, 1:4] = True
    body[8:11, 1:4, 1:4] = True
    support = np.zeros_like(body)
    support[2, 2, 2] = True
    support[9, 2, 2] = True
    grade = np.full(body.shape, np.nan)
    grade[2, 2, 2] = .01
    grade[9, 2, 2] = .1
    vertices = np.array([[2, 2, 2], [9, 2, 2], [3, 2, 2], [10, 2, 2]])
    sampled = _sample_supported_grade_on_surface(grade, support, body, vertices, (50., 50., 5.))
    np.testing.assert_allclose(sampled, [.01, .1, .01, .1])
    support[9, 2, 2] = False
    sampled = _sample_supported_grade_on_surface(grade, support, body, vertices, (50., 50., 5.))
    assert np.isnan(sampled[1]) and np.isnan(sampled[3])
