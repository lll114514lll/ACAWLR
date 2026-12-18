import numpy as np

from ACAWLR.thickness_conservation import (
    nonnegative_normalize_proportions,
    reconstruct_lithology_thickness,
    softmax_normalize_proportions,
)


def test_real_sandstone_ratio_is_not_softmax_compressed():
    raw = {
        'mudstone': np.array([[0.044]], dtype=np.float32),
        'siltstone': np.array([[0.023]], dtype=np.float32),
        'sandstone': np.array([[0.933]], dtype=np.float32),
    }
    normalized = nonnegative_normalize_proportions(raw)

    assert np.isclose(normalized['mudstone'][0, 0], 0.044, atol=1e-6)
    assert np.isclose(normalized['siltstone'][0, 0], 0.023, atol=1e-6)
    assert np.isclose(normalized['sandstone'][0, 0], 0.933, atol=1e-6)
    assert np.isclose(sum(grid[0, 0] for grid in normalized.values()), 1.0)

    compressed = softmax_normalize_proportions(raw)
    assert compressed['sandstone'][0, 0] < 0.60


def test_nonnegative_normalization_preserves_relative_ratios():
    raw = {
        'mudstone': np.array([[0.2, 0.4]], dtype=np.float32),
        'siltstone': np.array([[0.1, 0.2]], dtype=np.float32),
        'sandstone': np.array([[0.7, 1.4]], dtype=np.float32),
    }
    normalized = nonnegative_normalize_proportions(raw)
    assert np.allclose(normalized['sandstone'], [[0.7, 0.7]])
    assert np.allclose(normalized['sandstone'] / normalized['mudstone'], 3.5)
    assert np.allclose(np.stack(list(normalized.values())).sum(axis=0), 1.0)


def test_invalid_negative_and_zero_sum_inputs_are_handled():
    raw = {
        'mudstone': np.array([[np.nan, -1.0, 0.0]], dtype=np.float32),
        'siltstone': np.array([[np.inf, 1.0, 0.0]], dtype=np.float32),
        'sandstone': np.array([[1.0, 1.0, 0.0]], dtype=np.float32),
    }
    normalized, diagnostics = nonnegative_normalize_proportions(
        raw, return_diagnostics=True)
    stack = np.stack(list(normalized.values()))

    assert np.all(np.isfinite(stack))
    assert np.all(stack >= 0)
    assert np.allclose(stack.sum(axis=0), 1.0)
    assert np.allclose(stack[:, 0, 2], 1.0 / 3.0)
    assert diagnostics['nonfinite_values'] == 2
    assert diagnostics['negative_values'] == 1
    assert diagnostics['uniform_fallback_pixels'] == 1


def test_reconstructed_thickness_keeps_true_sandstone_share():
    raw = {
        'mudstone': np.full((2, 2), 0.044, dtype=np.float32),
        'siltstone': np.full((2, 2), 0.023, dtype=np.float32),
        'sandstone': np.full((2, 2), 0.933, dtype=np.float32),
    }
    proportions = nonnegative_normalize_proportions(raw)
    total = np.full((2, 2), 100.0, dtype=np.float32)
    thickness = reconstruct_lithology_thickness(total, proportions)

    assert np.allclose(thickness['sandstone'], 93.3, atol=1e-4)
    assert np.allclose(np.stack(list(thickness.values())).sum(axis=0), total)
