import pandas as pd
import pytest
from shapely.geometry import box

from ACAWLR.area1_gap_sensitivity import build_geometry, load_evidence


def test_disconnected_components_are_retained_without_global_fill():
    samples = pd.DataFrame(dict(x=[5., 25., 85.], y=[5.] * 3,
        layer_probability=[.8] * 3, negative_only_column=[False] * 3))
    geometry, additions, gaps = build_geometry(box(0, 0, 10, 10), samples,
                                              {'x': 10., 'y': 10.}, 30., .6, 0.)
    assert additions.area == pytest.approx(100.)
    assert geometry.area == pytest.approx(200.)
    assert gaps.is_empty
    assert not geometry.contains(box(11, 1, 19, 9))
    assert not geometry.intersects(box(81, 1, 89, 9))


def test_gap_fill_respects_domain_and_observed_negative_columns():
    samples = pd.DataFrame(dict(x=[5., 15., 25.], y=[5.] * 3,
        layer_probability=[.8, .4, .8], negative_only_column=[False] * 3))
    seed = box(0, 0, 10, 10)
    geometry, _, gap = build_geometry(seed, samples, {'x': 10., 'y': 10.}, 30., .6, 12.)
    assert gap.area == pytest.approx(100.)
    assert geometry.area == pytest.approx(300.)
    samples.loc[1, 'negative_only_column'] = True
    geometry, _, gap = build_geometry(seed, samples, {'x': 10., 'y': 10.}, 30., .6, 12.)
    assert gap.is_empty
    assert geometry.area == pytest.approx(200.)


def test_negative_predictions_do_not_override_seed_or_additions_barriers():
    samples = pd.DataFrame(dict(x=[5., 15.], y=[5., 5.],
        layer_probability=[.9, .9], negative_only_column=[True, True]))
    geometry, additions, _ = build_geometry(box(0, 0, 10, 10), samples,
                                            {'x': 10., 'y': 10.}, 20., .6, 0.)
    assert geometry.area == pytest.approx(100.)
    assert additions.is_empty


def test_labels_only_block_when_observed_and_without_positive_evidence(tmp_path):
    records = []
    for coord_z in (5., 15.):
        for coord_y in (5., 15.):
            for coord_x in (5., 15.):
                records.append(dict(x=coord_x, y=coord_y, z=coord_z,
                    probability_raw=.8, inference_domain_mask=1, padding_mask=0,
                    classification_observation_mask=coord_y == 5.,
                    target_raw_any_overlap=float(coord_x == 5. and coord_z == 15.)))
    path = tmp_path / 'predictions.xlsx'
    pd.DataFrame(records).to_excel(path, index=False)

    def field(points):
        import numpy as np
        return np.tile([20., 0., .01], (len(points), 1))

    samples, _ = load_evidence(path, field)
    assert samples.negative_only_column.sum() == 1
    assert samples.loc[samples.x.eq(15.) & samples.y.eq(5.), 'negative_only_column'].all()
