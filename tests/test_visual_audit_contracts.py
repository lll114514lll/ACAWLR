import os
import subprocess
import sys

import numpy as np
import pytest

from ACAWLR.visual.feature_metadata import build_feature_metadata, feature_schema_hash
from ACAWLR.visual.figure_registry import FigureRegistry
from ACAWLR.visual.pv_curve import compute_pv_curve
from ACAWLR.visual.style import get_probability_cmap
from ACAWLR.visual.volume_axes import canonicalize_volume_3d
from ACAWLR.voxel_prediction_bridge import order_aspnn_anisotropy_columns
from ACAWLR.voxel_prediction_visualization import _resolve_shap_feature_names


def test_visual_import_does_not_load_training_dependencies():
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    result = subprocess.run(
        [sys.executable, '-c',
         "import sys; import ACAWLR.visual; "
         "print([m for m in ('torch', 'sklearn', 'skimage') if m in sys.modules])"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.stdout.strip() == '[]'


def test_visual_exports_only_public_api_and_cmap_isolation():
    import ACAWLR.visual as visual

    assert not hasattr(visual, '_verify_and_report_conservation')
    first = get_probability_cmap()
    second = get_probability_cmap()
    first.set_bad('red')
    assert first is not second
    assert second(np.nan)[-1] != first(np.nan)[-1] or second(np.nan) != first(np.nan)


def test_feature_schema_hash_ignores_runtime_derived_fields():
    columns = ['seg_thickness', 'radon_value']
    first = build_feature_metadata(columns, dataframe=None)
    metadata = {name: dict(value) for name, value in first['metadata'].items()}
    altered = {name: dict(value) for name, value in metadata.items()}
    altered['seg_thickness']['n_unique'] = 999
    altered['seg_thickness']['dtype'] = 'float64'
    assert feature_schema_hash(columns, metadata) == feature_schema_hash(columns, altered)


def test_volume_axis_contract_rejects_non_singleton_batch_and_mismatch():
    meta = {'z_coords': range(2), 'y_coords': range(3), 'x_coords': range(1)}
    assert canonicalize_volume_3d(np.zeros((2, 3, 1)), voxel_meta=meta).shape == (2, 3, 1)
    assert canonicalize_volume_3d(np.zeros((1, 2, 3, 1)), voxel_meta=meta).shape == (2, 3, 1)
    with pytest.raises(ValueError):
        canonicalize_volume_3d(np.zeros((2, 2, 3, 1)), voxel_meta=meta)
    with pytest.raises(ValueError):
        canonicalize_volume_3d(np.zeros((2, 3, 2)), voxel_meta=meta)


def test_figure_registry_manifest_timestamp_is_stable(tmp_path):
    registry = FigureRegistry(tmp_path)
    created_at = registry.manifest()['created_at']
    assert registry.manifest()['created_at'] == created_at
    assert registry._relative('') == ''


def test_pv_curve_includes_zero_prediction_endpoint():
    result = compute_pv_curve(
        np.array([1, 0, 0], dtype=float),
        np.array([0.8, 0.2, 0.0], dtype=float),
        n_thresholds=8,
        min_vol_frac=0.0,
    )
    assert result['volume_fraction'][-1] == 1.0


def test_shapley_feature_names_have_none_and_short_input_fallbacks():
    assert _resolve_shap_feature_names(None, 3) == ['x0', 'x1', 'x2']
    assert _resolve_shap_feature_names(['grade'], 3) == ['grade', 'x1', 'x2']
    assert _resolve_shap_feature_names(['a', 'b', 'c'], 2) == ['a', 'b']


def test_aspnn_anisotropy_columns_use_explicit_numeric_channel_order():
    columns = [
        'aspnn_direction_2', 'aspnn_aniso_mag', 'aspnn_aniso_10',
        'aspnn_direction_0', 'aspnn_aniso_2', 'aspnn_aniso_0',
        'custom_field', 'aspnn_direction_1',
    ]
    assert order_aspnn_anisotropy_columns(columns) == [
        'aspnn_aniso_0', 'aspnn_aniso_2', 'aspnn_aniso_10',
        'aspnn_aniso_mag', 'aspnn_direction_0', 'aspnn_direction_1',
        'aspnn_direction_2', 'custom_field',
    ]
