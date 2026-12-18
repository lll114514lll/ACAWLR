import numpy as np
import pandas as pd
import pytest
import torch

from ACAWLR.export_to_excel import _write_df_sheet
from ACAWLR.hole_classification import build_classified_holes
from ACAWLR.hole_ids import normalize_hole_id
from ACAWLR.spatial_priors import compute_sandstone_mask
from ACAWLR.spatial_proximity import (
    PaperASPNN2D,
    WPCAProximityTransformer,
    fit_proximity_classifier,
)


def test_sandstone_smoothing_preserves_row_order_and_index():
    frame = pd.DataFrame({
        'hole_id': ['h1', 'h1', 'h1', 'h2', 'h2', 'h2'],
        'z': [30., 10., 20., 30., 10., 20.],
        'grain_size': ['泥岩', '砂岩', '泥岩', '泥岩', '砂岩', '泥岩'],
        'marker': list('abcdef'),
    }, index=[11, 7, 19, 31, 23, 47])
    result, _ = compute_sandstone_mask(frame, permeability_smoothing=True)
    assert result['marker'].tolist() == list('abcdef')
    assert result.index.tolist() == frame.index.tolist()


def test_wpca_state_round_trip_preserves_transform():
    points = np.array([[0., 0.], [2., 1.], [4., 2.], [6., 4.]])
    groups = np.array(['a', 'b', 'c', 'd'], dtype=object)
    query = np.array([[3., 1.5], [5., 2.5]])
    fitted = WPCAProximityTransformer(2).fit(points, groups=groups)
    restored = WPCAProximityTransformer.from_state_dict(fitted.state_dict())
    original = fitted.transform(query, groups=['a', 'd'], exclude_same_group=True)
    round_trip = restored.transform(query, groups=['a', 'd'], exclude_same_group=True)
    assert np.allclose(original.values, round_trip.values)
    assert np.allclose(original.nearest_distance, round_trip.nearest_distance)
    assert np.array_equal(original.support_count, round_trip.support_count)


def test_proximity_classifier_without_validation_does_not_self_validate():
    x = np.array([[0., 0.], [0.2, 0.1], [2., 2.], [2.2, 2.1]], dtype=np.float32)
    y = np.array([1, 1, 0, 0], dtype=np.float32)
    fitted = fit_proximity_classifier(
        PaperASPNN2D(seed=7), x, y, n_epochs=3, patience=1,
        batch_size=4, device=torch.device('cpu'), seed=7)
    assert len(fitted['history']) == 3
    assert all(item['valid_loss'] is None for item in fitted['history'])
    assert fitted['best_loss'] is None


def test_hole_id_normalization_is_shared_and_area_validation_is_explicit():
    assert normalize_hole_id(None) == ''
    assert normalize_hole_id(float('nan')) == ''
    assert normalize_hole_id(' 2.0 ') == '2'
    source = pd.DataFrame([{
        'hole_id': 'H1', 'x': 1., 'y': 2., 'mining_area': np.nan,
    }])
    classes = pd.DataFrame([{
        '閽诲瓟鍚?': 'H1', 'hole_class': '宸ヤ笟',
    }])
    with pytest.raises(ValueError):
        build_classified_holes(source, classes, area_ids=None)


def test_excel_writer_splits_rows_and_disambiguates_sheet_names(tmp_path):
    output = tmp_path / 'split.xlsx'
    frame = pd.DataFrame({'value': range(5)})
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        assert _write_df_sheet(writer, frame, 'a' * 40, max_rows=3)
        assert _write_df_sheet(writer, frame, 'a' * 40, max_rows=10)
    workbook = pd.ExcelFile(output)
    assert workbook.sheet_names == ['a' * 31, 'a' * 29 + '_2', 'a' * 29 + '_3']


def test_excel_sheet_name_sanitizes_excel_forbidden_characters(tmp_path):
    output = tmp_path / 'invalid.xlsx'
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        _write_df_sheet(writer, pd.DataFrame({'value': [1]}), 'a/b:c[1]')
    assert pd.ExcelFile(output).sheet_names == ['a_b_c_1_']
