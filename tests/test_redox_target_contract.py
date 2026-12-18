import pandas as pd

from ACAWLR.data_utils import derive_redox_supervision


def test_color_proxy_redox_contract_masks_unknown_and_conflict():
    frame = pd.DataFrame({
        'color': ['红色', '灰色', '未识别', '红色灰色'],
        'rock_type': ['红色砂岩', '灰色砂岩', '砂岩', '红色灰色砂岩'],
        'grain_size': ['砂岩'] * 4,
    })
    result = derive_redox_supervision(frame, mode='color_proxy_binary_v1')
    assert result['redox_class_target'].tolist() == [1, 0, 0, 0]
    assert result['redox_target_mask'].tolist() == [True, True, False, False]
    assert result['redox_conflict'].tolist() == [False, False, False, True]
    assert result['redox_source_code'].tolist() == [2, 1, 0, 5]


def test_carbon_rule_is_explicit_sensitivity_mode():
    frame = pd.DataFrame({
        'color': ['未识别', '红色'],
        'rock_type': ['碳质泥岩', '红色碳质泥岩'],
        'grain_size': ['碳质泥岩', '碳质泥岩'],
    })
    baseline = derive_redox_supervision(frame, mode='color_proxy_binary_v1')
    sensitivity = derive_redox_supervision(
        frame, mode='color_plus_carbon_sensitivity_v1')
    assert baseline['redox_target_mask'].tolist() == [False, True]
    assert sensitivity['redox_target_mask'].tolist() == [True, False]
    assert sensitivity['redox_class_target'].tolist()[0] == 0
    assert sensitivity['redox_conflict'].tolist()[1]
