import numpy as np
import pandas as pd
import pytest

from ACAWLR.geo_modeling.sheet1_evidence import rasterize_sheet1_mineralization
from ACAWLR.geo_modeling.stratiform_mask import build_stratiform_geo_mask


def metadata():
    return {'x_coords': np.arange(5) * 25. + 700000.,
            'y_coords': np.arange(4) * 25. + 4660000.,
            'z_coords': np.arange(12) * 5. + 100., 'spacing': [25., 25., 5.]}


def intervals():
    return pd.DataFrame({'hole_id': ['train', 'heldout', 'negative', 'other_area'],
                         'mining_area': [1, 1, 1, 2],
                         'x': [700025., 700100., 700050., 700000.],
                         'y': [4660025., 4660075., 4660050., 4660000.],
                         'elevation': [200.] * 4, 'depth_from': [72.5, 52., 60., 50.],
                         'depth_to': [77.5, 53., 65., 55.],
                         'mineralized': [.2, .1, 0., 1.],
                         'target': [0, 0, 1, 1], 'data_split': ['train', 'test', 'train', 'train']})


def test_sheet1_raster_uses_positive_records_not_targets_and_retains_thin_interval():
    result = rasterize_sheet1_mineralization(intervals(), metadata(), 1)
    assert result['mask'][5, 1, 1]
    assert result['mask'][9, 3, 4]
    assert result['mask'].sum() == 3
    assert result['details']['retained_holes'] == 2
    assert result['details']['uses_prediction_or_prior_as_label'] is False
    assert result['intervals'].hole_id.tolist() == ['train', 'heldout']


def test_sheet1_raster_keeps_vertical_gaps_and_does_not_dilate_xy():
    frame = pd.concat([intervals().iloc[[0]], intervals().iloc[[0]]], ignore_index=True)
    frame.loc[1, ['depth_from', 'depth_to']] = [52.5, 57.5]
    result = rasterize_sheet1_mineralization(frame, metadata(), 1)
    assert result['mask'][5, 1, 1] and result['mask'][9, 1, 1]
    assert not result['mask'][6:9].any()
    assert result['mask'].any(axis=0).sum() == 1


def test_sheet1_raster_rejects_invalid_and_reports_out_of_grid_without_clamping():
    frame = intervals().iloc[[0, 1]].copy()
    frame.loc[0, 'depth_to'] = 50.
    frame.loc[1, 'x'] = 800000.
    result = rasterize_sheet1_mineralization(frame, metadata(), 1)
    assert not result['mask'].any()
    assert result['details']['status_counts'] == {'invalid_interval_geometry': 1, 'outside_xy_grid': 1}


def test_source_collar_geometry_takes_precedence_over_stale_derived_coordinates():
    frame = intervals().iloc[[0]].copy()
    frame['z_top_absolute'] = 500.
    frame['z_bottom_absolute'] = 495.
    result = rasterize_sheet1_mineralization(frame, metadata(), 1)
    assert result['mask'][5, 1, 1]


def test_sheet1_fusion_keeps_missing_gempy_columns_and_reports_complete_geometry_maps():
    meta = metadata()
    evidence = rasterize_sheet1_mineralization(intervals(), meta, 1)
    labels = np.zeros_like(evidence['mask'], dtype=np.int32)
    labels[3:5, :2, :3] = 1
    result = build_stratiform_geo_mask(labels, evidence['mask'], meta, z_buffer_m=0.)
    assert result['mask'][9, 3, 4]
    assert not result['mask'][6:9, 3, 4].any()
    assert np.isfinite(result['band_thickness_m'][3, 4])
    assert result['centre_z_m'][3, 4] == 147.5
    assert result['details']['observed_only_columns'] == 1
    assert result['details']['source_weights'] == {'Sheet10_11': .6, 'Sheet1': .4}
    assert result['details']['source_weights_change_model_probabilities'] is False


def test_weighted_thickness_prior_prefers_gempy_without_dropping_sheet1_anchors():
    meta = metadata()
    labels = np.zeros((12, 4, 5), dtype=np.int32)
    labels[4:6] = 1
    observed = np.zeros_like(labels)
    observed[0:10, 1, 1] = 1
    preferred_gempy = build_stratiform_geo_mask(labels, observed, meta, z_buffer_m=0.)
    preferred_sheet1 = build_stratiform_geo_mask(labels, observed, meta, z_buffer_m=0.,
                                                sheet10_11_weight=.4, sheet1_weight=.6)
    assert preferred_gempy['mask'][:, 3, 4].sum() < preferred_sheet1['mask'][:, 3, 4].sum()
    assert (observed.astype(bool) & ~preferred_gempy['mask']).sum() == 0
    assert (labels.astype(bool) & ~preferred_gempy['mask']).sum() == 0


@pytest.mark.parametrize('weights', [(0., 1.), (1., 0.), (np.nan, .4), (-1., 1.)])
def test_fusion_cannot_disable_an_evidence_source(weights):
    with pytest.raises(ValueError, match='source weights'):
        build_stratiform_geo_mask(np.zeros((12, 4, 5)), None, metadata(),
                                  sheet10_11_weight=weights[0], sheet1_weight=weights[1])
