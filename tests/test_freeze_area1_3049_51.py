import json

import pandas as pd

from ACAWLR.freeze_area1_3049_51 import SCENARIO, freeze


def test_freeze_selected_scenario(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    pd.DataFrame([
        {'scenario': 'A1_O4_p50_extension400_gap0', 'baseline_metal_t': 756.5,
         'contained_metal_t': 2250.894, 'total_scenario_metal_t': 3007.394},
        {'scenario': SCENARIO, 'baseline_metal_t': 756.5,
         'contained_metal_t': 2293.012862648293,
         'total_scenario_metal_t': 3049.512862648293,
         'filled_gap_metal_t': 42.431492},
    ]).to_csv(
        source / 'sensitivity.csv', index=False)
    with pd.ExcelWriter(source / 'calculation_chain.xlsx') as writer:
        pd.DataFrame({'scenario': ['A1_O4_p50_extension400_gap0', SCENARIO]}).to_excel(
            writer, sheet_name='scenarios', index=False)
    for name in ('sensitivity.png', 'gap_example.png'):
        (source / name).write_bytes(b'test')
    (source / 'manifest.json').write_text('{}', encoding='utf-8')
    result = freeze(source, tmp_path / 'frozen')
    assert result['displayed_contained_metal_t'] == 3049.51
    assert result['selected_scenario'] == SCENARIO
    assert json.loads((tmp_path / 'frozen' / 'freeze_manifest.json').read_text())['files']
