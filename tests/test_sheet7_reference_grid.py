import numpy as np
import pandas as pd
import pytest

from ACAWLR.sheet7_reference import reference_from_points
from ACAWLR.visual.probability_display import resample_masked_xy


def test_native_reference_preserves_unobserved_gap_and_zero():
    points = pd.DataFrame([{'X': column * 15., 'Y': row * 15., 'grid_code': (column + row) / 20.}
                           for column in (0, 1, 2, 10, 11) for row in (0, 1, 2)])
    reference = reference_from_points(points)
    assert reference['native_spacing_m'] == [15., 15.]
    assert reference['grid'].shape == (3, 12)
    assert np.isnan(reference['grid'][:, 3:10]).all()
    assert reference['grid'][0, 0] == 0.
    sample = resample_masked_xy(reference['grid'], reference['grid_x'], reference['grid_y'], [75.], [15.])
    assert np.isnan(sample[0, 0])


def test_reference_rejects_duplicate_or_irregular_cells():
    points = pd.DataFrame({'X': [0., 15., 0., 15.], 'Y': [0., 0., 15., 15.], 'grid_code': [.1, .2, .3, .4]})
    with pytest.raises(ValueError, match='duplicate'):
        reference_from_points(pd.concat([points, points.iloc[:1]]))
    points.loc[0, 'X'] = 3.
    with pytest.raises(ValueError, match='regular'):
        reference_from_points(points)
