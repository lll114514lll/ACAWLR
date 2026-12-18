import pandas as pd

from ACAWLR.voxel_prediction_config import (
    area_uses_loho_diagnostic,
    area_validation_support_kwargs,
)
from ACAWLR.voxel_prediction_pipeline import VoxelPredictionPipeline


def test_area3_uses_explicit_two_hole_loho_diagnostic_policy():
    assert area_uses_loho_diagnostic(3, 2)
    assert area_uses_loho_diagnostic('3', 2)
    assert not area_uses_loho_diagnostic(3, 1)
    assert not area_uses_loho_diagnostic(1, 2)


def test_area3_validation_support_policy_is_narrow_and_explicit():
    assert area_validation_support_kwargs(3) == {
        'min_holes': 1,
        'min_samples': 50,
        'min_positive': 5,
        'min_negative': 5,
    }


def test_area1_validation_support_allows_grouped_selection_without_test_leakage():
    assert area_validation_support_kwargs(1) == {
        'min_holes': 2,
        'min_samples': 150,
        'min_positive': 30,
        'min_negative': 30,
    }
    assert area_validation_support_kwargs(1, split_name='test') == {}
    assert area_validation_support_kwargs(2) == {}


def test_empty_grade_intersections_are_safe():
    result = VoxelPredictionPipeline._select_grade_intersections(
        pd.DataFrame(), area_id=3, allowed_holes={(3, 'zka0-1')})
    assert result.empty
