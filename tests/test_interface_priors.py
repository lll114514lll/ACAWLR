import numpy as np
import pandas as pd

from ACAWLR.spatial_priors import (
    add_interface_proximity,
    compute_channel_distances,
    fit_interface_half_life,
    interface_half_life_candidates,
)


def _intervals():
    return pd.DataFrame([
        {'mining_area': 1, 'hole_id': 'H1', 'depth_from': 0.0,
         'depth_to': 10.0, 'grain_size': '泥岩', 'target': 0},
        {'mining_area': 1, 'hole_id': 'H1', 'depth_from': 10.0,
         'depth_to': 20.0, 'grain_size': '砂岩', 'target': 1},
        {'mining_area': 1, 'hole_id': 'H1', 'depth_from': 20.0,
         'depth_to': 30.0, 'grain_size': '泥岩', 'target': 0},
        {'mining_area': 1, 'hole_id': 'H2', 'depth_from': 0.0,
         'depth_to': 10.0, 'grain_size': '泥岩', 'target': 0},
        {'mining_area': 1, 'hole_id': 'H2', 'depth_from': 10.0,
         'depth_to': 20.0, 'grain_size': '泥岩', 'target': 0},
    ])


def test_interface_distance_has_available_flag_and_no_fake_distance():
    result, columns = compute_channel_distances(
        _intervals(), grain_col='grain_size',
        depth_from_col='depth_from', depth_to_col='depth_to')
    assert 'dist_to_interface_log' in columns
    assert 'interface_available' in columns
    h1 = result[result['hole_id'] == 'H1']
    assert h1['interface_available'].all()
    assert np.allclose(h1['dist_to_interface'].to_numpy(), [5.0, 5.0, 5.0])
    assert 'dist_to_min_center' not in columns
    assert 'dist_to_min_center' not in result.columns
    h2 = result[result['hole_id'] == 'H2']
    assert not h2['interface_available'].any()
    assert h2['dist_to_interface'].isna().all()
    assert h2['dist_to_interface_log'].isna().all()


def test_exponential_transform_is_explicit_and_uses_available_mask():
    frame, _ = compute_channel_distances(
        _intervals(), grain_col='grain_size',
        depth_from_col='depth_from', depth_to_col='depth_to')
    transformed, columns = add_interface_proximity(frame, half_life_m=5.0)
    assert columns == ['proximity_to_interface']
    h1 = transformed[transformed['hole_id'] == 'H1']
    assert np.isclose(h1.iloc[1]['proximity_to_interface'], 0.5)
    assert np.isclose(h1.iloc[0]['proximity_to_interface'], 0.5)
    assert transformed.loc[transformed['hole_id'] == 'H2',
                           'proximity_to_interface'].isna().all()


def test_half_life_candidates_follow_resolution():
    assert interface_half_life_candidates(20.0) == [10.0, 20.0, 40.0]


def test_half_life_fit_uses_only_train_rows_and_records_source():
    frame, _ = compute_channel_distances(
        _intervals(), grain_col='grain_size',
        depth_from_col='depth_from', depth_to_col='depth_to')
    config = fit_interface_half_life(
        frame, vertical_resolution_m=5.0,
        candidates_m=[2.5, 5.0, 10.0], min_positive=1)
    assert config['fit_source'] == 'train_composite_holes'
    assert config['half_life_m'] in [2.5, 5.0, 10.0]
    assert config['n_positive_interface_rows'] == 1
    assert config['half_life_source'].startswith('train_positive')
