import inspect

import numpy as np
import pandas as pd
import pytest
import torch

from ACAWLR.geo_modeling import rebuild_current_outputs as rebuild
from ACAWLR.geo_modeling.render_excel_gempy_thresholds import LEVELS
from ACAWLR.visual.prospect_mapper import plot_orebody_isosurface
from ACAWLR.voxel_diagnostics import (
    DEFAULT_THRESHOLDS, exploratory_component_labels_26n,
    build_governed_envelope_field, build_exploratory_envelope_components,
)
from ACAWLR.voxel_prediction_config import ENVELOPE_THRESHOLDS, resolve_training_config
from ACAWLR.voxel_prediction_pipeline import _build_fold_classification_criterion
from ACAWLR.voxel_prediction_visualization import _orebody_mask_audit
from ACAWLR.voxel_prediction_support import compute_raw_probability_diagnostics
from ACAWLR.utils import AdaptiveFocalLoss


def test_all_default_envelopes_use_requested_levels():
    assert DEFAULT_THRESHOLDS == LEVELS == ENVELOPE_THRESHOLDS == (.5, .7, .9)
    for function, argument in [
        (plot_orebody_isosurface, 'levels'),
        (exploratory_component_labels_26n, 'thresholds'),
        (build_governed_envelope_field, 'thresholds'),
        (build_exploratory_envelope_components, 'thresholds'),
        (_orebody_mask_audit, 'thresholds'),
        (compute_raw_probability_diagnostics, 'thresholds'),
    ]:
        assert inspect.signature(function).parameters[argument].default == ENVELOPE_THRESHOLDS


def test_manifest_uses_actual_default_levels_and_slice_threshold(tmp_path):
    report = {'source_excel': 'prediction.xlsx', 'voxel_sheet': 'area1_voxel_predictions',
              'model_role': 'diagnostic',
              'figures': {'orebody_isosurface_geology_constrained.png': 'iso.png',
                          'diagnostics/depth_slices.png': 'slices.png'}}
    rebuild.write_figure_manifest(tmp_path, report)
    records = pd.read_csv(tmp_path / 'figure_manifest.csv').set_index('figure')
    assert records.loc['orebody_isosurface_geology_constrained.png', 'display_levels'] == '0.50,0.70,0.90'
    assert records.loc['diagnostics/depth_slices.png', 'display_levels'] == '0.50'


def test_default_fold_loss_remains_observed_fold_pos_weight_bce():
    config = resolve_training_config()['aspnn_main']
    loss = _build_fold_classification_criterion(config, 3.125, torch.device('cpu'))
    assert isinstance(loss, torch.nn.BCEWithLogitsLoss)
    assert loss.pos_weight.item() == pytest.approx(3.125)


def test_explicit_focal_option_is_not_silently_ignored():
    config = resolve_training_config({'aspnn_main': {'classification_loss': 'adaptive_focal'}})['aspnn_main']
    loss = _build_fold_classification_criterion(config, 3.125, torch.device('cpu'))
    assert isinstance(loss, AdaptiveFocalLoss)
    assert loss.get_alpha() == pytest.approx(.65)
    assert loss.alpha_min == pytest.approx(.65)
    assert loss.alpha_max == pytest.approx(.75)
    assert torch.isfinite(loss(torch.tensor([0., 1.]), torch.tensor([0., 1.])))
