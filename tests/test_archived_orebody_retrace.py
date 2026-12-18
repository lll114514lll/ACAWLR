import numpy as np
import pandas as pd
import pytest

from ACAWLR.standalone.retrace_archived_orebodies import integrate_saved_surface


def test_saved_surface_uses_integral_of_grade_times_thickness():
    vertices = pd.DataFrame({'vertex': [0, 1, 2], 'x_offset_m': [0., 2., 0.],
                             'y_offset_m': [0., 0., 2.], 'top_z_m': [2., 4., 6.],
                             'bottom_z_m': [0., 0., 0.], 'grade_pct': [.01, .02, .03]})
    expected = 2 * ((.01 + .02 + .03) * (2 + 4 + 6) + (.01 * 2 + .02 * 4 + .03 * 6)) / 12 * 2.1 / 100
    triangles = pd.DataFrame({'vertex0': [0], 'vertex1': [1], 'vertex2': [2],
                              'volume_m3': [8.], 'contained_metal_t': [expected]})
    result = integrate_saved_surface(vertices, triangles, 'grade_pct')
    assert result['volume_m3'] == 8.
    assert result['footprint_area_m2'] == 2.
    assert result['contained_metal_t'] == pytest.approx(expected)
    assert not np.isclose(expected, 8 * .02 * 2.1 / 100)
    vertices.loc[0, 'top_z_m'] = -1.
    with pytest.raises(ValueError, match='Invalid thickness'):
        integrate_saved_surface(vertices, triangles, 'grade_pct')
