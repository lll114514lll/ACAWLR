import numpy as np
import pandas as pd

from ACAWLR.standalone.audit_source_workbook import interval_relations, triplet_state


def test_missing_triplet_is_distinct_from_unobserved_body():
    assert triplet_state(pd.Series([np.nan, np.nan, np.nan])) == 'absent'
    assert triplet_state(pd.Series([7., .013, np.nan])) == 'incomplete'
    assert triplet_state(pd.Series([7., 0., 300.])) == 'complete'


def test_nested_interval_does_not_hide_later_overlap_or_invent_gap():
    rows = pd.DataFrame({'depth_from': [0., 2., 8., 11.],
                         'depth_to': [10., 3., 12., 13.], 'excel_row': [2, 3, 4, 5]})
    records = interval_relations(rows)
    assert [r['relation'] for r in records] == ['overlap'] * 3
    assert [r['delta_m'] for r in records] == [-8., -2., -1.]


def test_initial_unlogged_depth_and_float_noise_are_not_gaps():
    rows = pd.DataFrame({'depth_from': [50., 60.0000000001, 75.],
                         'depth_to': [60., 70., 80.], 'excel_row': [2, 3, 4]})
    records = interval_relations(rows)
    assert len(records) == 1
    assert records[0]['delta_m'] == 5.
    assert records[0]['relation'] == 'gap'
