"""Freeze the selected Area1 3049.51 t sensitivity scenario as a read-only bundle."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import shutil

import pandas as pd


SCENARIO = 'A1_O4_p50_extension400_gap50'
NO_GAP_SCENARIO = 'A1_O4_p50_extension400_gap0'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'will not overwrite existing freeze: {destination}')
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    scenarios = pd.read_csv(source / 'sensitivity.csv')
    selected = scenarios[scenarios.scenario.eq(SCENARIO)]
    if len(selected) != 1:
        raise ValueError(f'expected one selected scenario, got {len(selected)}')
    selected = selected.iloc[0]
    no_gap = scenarios[scenarios.scenario.eq(NO_GAP_SCENARIO)]
    if len(no_gap) != 1:
        raise ValueError(f'expected one no-gap comparison scenario, got {len(no_gap)}')
    no_gap = no_gap.iloc[0]
    destination.mkdir(parents=True)
    for name in ('calculation_chain.xlsx', 'sensitivity.csv', 'sensitivity.png',
                 'gap_example.png', 'manifest.json'):
        shutil.copy2(source / name, destination / name)
    selected.to_frame().T.to_csv(destination / 'selected_scenario.csv', index=False,
                                  encoding='utf-8-sig')
    gap_comparison = pd.DataFrame([{
        'no_gap_scenario': NO_GAP_SCENARIO,
        'selected_scenario': SCENARIO,
        'no_gap_total_metal_t': float(no_gap.total_scenario_metal_t),
        'selected_total_metal_t': float(selected.total_scenario_metal_t),
        'gap_increment_by_total_difference_t': float(selected.total_scenario_metal_t - no_gap.total_scenario_metal_t),
        'filled_gap_geometry_integral_t': float(selected.filled_gap_metal_t),
        'warning': 'The filled-gap geometry integral is independently triangulated; use total difference for the selected-scenario additive breakdown.',
    }])
    gap_comparison.to_csv(destination / 'gap_increment.csv', index=False, encoding='utf-8-sig')
    selected_book = pd.read_excel(source / 'calculation_chain.xlsx', sheet_name=None)
    with pd.ExcelWriter(destination / 'selected_scenario_chain.xlsx') as writer:
        for name, table in selected_book.items():
            if name in ('scenarios', 'vertices', 'triangles', 'boundaries'):
                table = table[table.scenario.eq(SCENARIO)].copy()
            table.to_excel(writer, sheet_name=name, index=False)
        gap_comparison.to_excel(writer, sheet_name='gap_increment', index=False)
    freeze_manifest = {
        'frozen_at': datetime.now().astimezone().isoformat(),
        'selected_scenario': SCENARIO,
        'displayed_contained_metal_t': round(float(selected.contained_metal_t + selected.baseline_metal_t), 2),
        'exact_contained_metal_t': float(selected.total_scenario_metal_t),
        'baseline_metal_t': float(selected.baseline_metal_t),
        'scenario_contained_metal_t': float(selected.contained_metal_t),
        'no_gap_total_metal_t': float(no_gap.total_scenario_metal_t),
        'gap_increment_by_total_difference_t': float(selected.total_scenario_metal_t - no_gap.total_scenario_metal_t),
        'filled_gap_geometry_integral_t': float(selected.filled_gap_metal_t),
        'gap_already_included_in_displayed_total': True,
        'role': 'frozen_unvalidated_gap_sensitivity_scenario_not_reserves',
        'source_bundle': str(source),
        'source_manifest_sha256': sha256(source / 'manifest.json'),
        'source_scenario_sha256': sha256(source / 'sensitivity.csv'),
        'files': {},
        'caveats': [
            'This preserves a scenario result; it does not turn the result into a reserve.',
            'The approximately 3500 t external measurement was not used as a target.',
            'O4 boundary coordinate repairs remain unconfirmed.',
            'Only three O4 holes control the extrapolated grade/interface field.',
            'A 50 m gap closure is a geometric hypothesis, not measured mineralization; its total-difference increment is already included in 3049.51 t.',
            'U/U3O8 grade-unit convention remains unconfirmed.',
        ],
    }
    for path in sorted(destination.iterdir()):
        if path.name != 'freeze_manifest.json':
            freeze_manifest['files'][path.name] = sha256(path)
    (destination / 'freeze_manifest.json').write_text(
        json.dumps(freeze_manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return freeze_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    result = freeze(args.source, args.destination)
    print(json.dumps({key: result[key] for key in ('selected_scenario', 'displayed_contained_metal_t', 'exact_contained_metal_t')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
