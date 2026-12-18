import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from ACAWLR.datasets import PriorAwareTabularDataset, VoxelProspectDataset
from ACAWLR.stratigraphy import (
    MiningAreaManager,
    StratigraphicColumn,
    StratigraphicModel,
)


def test_prior_availability_nan_is_not_available():
    frame = pd.DataFrame({
        'feature': [1.0, 2.0],
        'x': [0.0, 1.0], 'y': [0.0, 1.0], 'z': [0.0, 1.0],
        'target': [0.0, 1.0], 'prior': [0.2, 0.8],
        'available': [np.nan, 'true'],
    })
    dataset = PriorAwareTabularDataset(
        frame, ['feature'], 'target', prior_columns=['prior'],
        prior_available_columns=['available'])
    assert dataset.prior_available.tolist() == [[False], [True]]
    assert_allclose(dataset.prior_probability[:, 0], [0.5, 0.8])


def test_voxel_dataset_defaults_mask_without_npz_get(tmp_path):
    np.savez(tmp_path / 'sample.npz', geo_features=np.zeros((1, 2, 2, 2)),
             target=np.zeros((2, 2, 2)))
    _, _, mask, _ = VoxelProspectDataset(str(tmp_path), istest=True)[0]
    assert mask.shape == (2, 2, 2)
    assert bool(mask.all())


def test_stratigraphic_column_rejects_invalid_depth_order():
    column = StratigraphicColumn('H1', 0.0, 0.0, 100.0)
    with pytest.raises(ValueError):
        column.add_segment(10.0, 2.0, 'rock')
    with pytest.raises(ValueError):
        column.add_segment(np.nan, 2.0, 'rock')


def test_empty_columns_do_not_expand_model_z_bounds():
    model = StratigraphicModel()
    model.add_drillhole('empty', 0.0, 0.0, 100.0)
    model.add_drillhole('filled', 1.0, 1.0, 50.0).add_segment(
        10.0, 20.0, 'rock')
    bounds = model.get_all_spatial_bounds()
    assert bounds['z_min'] == 30.0
    assert bounds['z_max'] == 40.0


def test_area_names_are_not_shared_and_nan_groups_fail_closed():
    names = ['area1']
    manager = MiningAreaManager(names)
    manager.get_or_create_model('area2')
    assert names == ['area1']
    frame = pd.DataFrame([{
        'mining_area': np.nan, 'hole_id': 'H1', 'x': 0.0, 'y': 0.0,
        'elevation': 100.0, 'depth_from': 0.0, 'depth_to': 1.0,
        'rock_type': 'rock',
    }])
    with pytest.raises(ValueError):
        manager.build_from_dataframe(frame)
