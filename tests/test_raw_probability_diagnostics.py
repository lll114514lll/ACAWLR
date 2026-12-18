import numpy as np

from ACAWLR.voxel_prediction import compute_raw_probability_diagnostics


def test_raw_probability_diagnostics_use_valid_unanchored_map():
    raw = np.zeros((3, 4, 4), dtype=np.float32)
    raw[1, 1:4, 1:4] = 0.75
    raw[2, 0, 0] = 0.99
    valid = np.zeros_like(raw, dtype=bool)
    valid[:, 1:4, 1:4] = True
    meta = {'valid_mask': valid}

    row = compute_raw_probability_diagnostics(raw, meta, area_label='area1').iloc[0]
    assert row['map_source'] == 'raw_unanchored'
    assert row['prob_max'] == np.float32(0.75)
    assert row['n_ge_60'] == 9
    assert row['n_ge_70'] == 9
    assert row['n_ge_90'] == 0
    assert row['largest_component_ge_60'] == 9
    assert bool(row['has_supported_high_probability'])


def test_raw_probability_diagnostics_reject_mask_shape_mismatch():
    raw = np.zeros((2, 2, 2), dtype=np.float32)
    bad_meta = {'valid_mask': np.ones((2, 2), dtype=bool)}
    try:
        compute_raw_probability_diagnostics(raw, bad_meta)
    except ValueError as exc:
        assert 'valid_mask shape' in str(exc)
    else:
        raise AssertionError('shape mismatch should fail closed')
