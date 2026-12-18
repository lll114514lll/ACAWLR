import numpy as np
import pandas as pd
import pytest

from ACAWLR.standalone.calibrate_outside_control_discount import (
    apply_discount, body_partition, solve_discount,
)


def sample_ledger():
    return pd.DataFrame({
        'threshold': [.6, .6, .6, .82], 'orebody_id': [1, 1, 0, 1],
        'included_in_primary_volume': [True, False, False, True],
        'inside_own_control_hull': [True, False, False, True],
        'metal_t': [100., 300., 100., 20.], 'volume_m3': [50., 150., 50., 10.],
        'grade_pct': [.1, .1, .1, .1], 'probability': [.9, .7, .75, .9],
    })


def test_historical_reference_coefficient():
    coefficient = solve_discount(841.8877734416285, 8723.538774932207, 5295.724280120339)
    assert coefficient == pytest.approx(.5105538728706256)
    assert 841.8877734416285 + coefficient * 8723.538774932207 == pytest.approx(5295.724280120339)


@pytest.mark.parametrize('inside,outside,target', [
    (100., 200., 99.), (100., 200., 301.), (100., 0., 100.),
    (-1., 10., 5.), (1., -1., 0.), (1., 2., -1.),
    (np.nan, 200., 100.), (100., np.inf, 200.), (100., 200., np.inf),
    (98.29040022182733, 161.54880879568174, 5295.724280120339),
])
def test_impossible_or_invalid_discount_rejected(inside, outside, target):
    with pytest.raises(ValueError):
        solve_discount(inside, outside, target)


def test_coefficient_endpoints():
    assert solve_discount(100., 200., 100.) == 0.
    assert solve_discount(100., 200., 300.) == 1.


def test_preserves_raw_values_and_counts_only_requested_threshold():
    ledger = sample_ledger()
    before = ledger.copy(deep=True)
    result = apply_discount(ledger, .6, .5)
    pd.testing.assert_frame_equal(ledger, before)
    pd.testing.assert_frame_equal(result[ledger.columns], ledger.iloc[:3])
    assert result.scenario_coefficient.tolist() == [1., .5, .5]
    assert result.scenario_metal_t.sum() == 300.
    assert result.discounted_out_metal_t.sum() + result.scenario_metal_t.sum() == 500.


@pytest.mark.parametrize('coefficient', [-.1, 1.1, np.nan, np.inf])
def test_bad_coefficient_rejected(coefficient):
    with pytest.raises(ValueError):
        apply_discount(sample_ledger(), .6, coefficient)


def test_missing_threshold_rejected():
    with pytest.raises(ValueError):
        apply_discount(sample_ledger(), .7, .5)


def test_bad_domain_flags_rejected():
    ledger = sample_ledger()
    ledger['inside_own_control_hull'] = 'False'
    with pytest.raises(ValueError, match='booleans'):
        apply_discount(ledger, .6, .5)
    ledger = sample_ledger()
    ledger.loc[0, 'inside_own_control_hull'] = False
    with pytest.raises(ValueError, match='partition'):
        apply_discount(ledger, .6, .5)


def test_body_sums_keep_unresolved_overlap_separate():
    result = apply_discount(sample_ledger(), .6, .5)
    metadata = pd.DataFrame({'orebody_id': [1], 'n_holes': [12],
                             'mae_pct': [.01], 'rmse_pct': [.02], 'cv_coverage': [1.]})
    bodies = body_partition(result, metadata).set_index('orebody_id')
    assert bodies.loc[0, 'identity'] == 'unresolved_overlap_not_scattered'
    assert bodies.loc[0, 'scenario_metal_t'] == 50.
    assert bodies.loc[1, 'inside_control_metal_t'] == 100.
    assert bodies.loc[1, 'outside_control_scenario_metal_t'] == 150.
    assert bodies.scenario_metal_t.sum() == result.scenario_metal_t.sum()
