import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document

from ACAWLR.standalone.recompute_production_resources import fingerprint


def verify(output):
    output = Path(output).resolve()
    policy = json.loads((output / 'scenario_policy.json').read_text(encoding='utf-8'))
    records = policy['inputs'] + policy['upstream_inputs'] + policy['archived_inputs']
    for record in records:
        assert fingerprint(record['path'])['sha256'] == record['sha256'], record['path']
    assert policy['independent_resource_validation'] is False
    assert policy['geometry_probability_grade_modified'] is False
    assert policy['original_physical_volume_modified'] is False
    assert policy['training_performed'] is False
    assert 0 <= policy['outside_control_coefficient'] <= 1
    source_path = next(record['path'] for record in policy['inputs']
                       if Path(record['path']).name == 'segment_ledger.csv')
    original = pd.read_csv(source_path)
    original = original.loc[original.threshold.eq(policy['probability_threshold'])].reset_index(drop=True)
    ledger = pd.read_csv(output / 'scenario_segment_ledger.csv')
    pd.testing.assert_frame_equal(ledger[original.columns], original)
    expected = []
    for row in original.itertuples():
        assert row.inside_own_control_hull == row.included_in_primary_volume
        expected.append(row.metal_t if row.inside_own_control_hull
                        else row.metal_t * policy['outside_control_coefficient'])
    np.testing.assert_allclose(ledger.scenario_metal_t, expected, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(ledger.scenario_coefficient,
                               np.where(original.inside_own_control_hull,
                                        1., policy['outside_control_coefficient']), rtol=1e-12)
    np.testing.assert_allclose(ledger.discounted_out_metal_t,
                               original.metal_t - np.asarray(expected), rtol=1e-12, atol=1e-10)
    inside = original.inside_own_control_hull
    inside_t = math.fsum(original.loc[inside, 'metal_t'])
    outside_t = math.fsum(original.loc[~inside, 'metal_t'])
    expected_t = math.fsum(expected)
    np.testing.assert_allclose([inside_t, outside_t, expected_t],
                               [policy['inside_control_metal_t'], policy['outside_control_raw_metal_t'],
                                policy['target_t']], rtol=1e-12, atol=1e-8)
    bodies = pd.read_csv(output / 'per_body.csv')
    assert set(bodies.orebody_id) == set(ledger.orebody_id)
    for body in bodies.itertuples():
        selected = ledger.loc[ledger.orebody_id.eq(body.orebody_id)]
        own = selected.included_in_primary_volume
        np.testing.assert_allclose(
            [body.inside_control_metal_t, body.outside_control_raw_metal_t,
             body.outside_control_scenario_metal_t, body.scenario_metal_t],
            [math.fsum(selected.loc[own, 'metal_t']), math.fsum(selected.loc[~own, 'metal_t']),
             math.fsum(selected.loc[~own, 'scenario_metal_t']), math.fsum(selected.scenario_metal_t)],
            rtol=1e-12, atol=1e-8)
        if body.orebody_id == 0:
            assert body.identity == 'unresolved_overlap_not_scattered'
    np.testing.assert_allclose(math.fsum(bodies.scenario_metal_t), expected_t, rtol=1e-12)
    sensitivity = pd.read_csv(output / 'coefficient_sensitivity.csv')
    np.testing.assert_allclose(sensitivity.scenario_metal_t,
                               inside_t + sensitivity.outside_coefficient * outside_t, rtol=1e-12)
    area2 = pd.read_csv(output / 'area2_unchanged.csv')
    np.testing.assert_allclose(math.fsum(area2.archived_metal_t), 220.231938663348, atol=1e-8)
    workbook = output / 'Area1_域外折减目标校准情景.xlsx'
    for sheet, filename in [('summary', 'summary.csv'), ('per_body', 'per_body.csv'),
                            ('sensitivity', 'coefficient_sensitivity.csv'),
                            ('segment_ledger', 'scenario_segment_ledger.csv'),
                            ('area2_unchanged', 'area2_unchanged.csv')]:
        pd.testing.assert_frame_equal(pd.read_excel(workbook, sheet_name=sheet),
                                      pd.read_csv(output / filename), check_dtype=False,
                                      rtol=1e-12, atol=1e-8)
    document = output / '第5章_Area1域外折减目标校准情景.docx'
    tables = Document(document).tables
    assert len(tables) == 3
    assert len(tables[0].rows) == len(bodies) + 2
    for table_row, body in zip(tables[0].rows[1:-1], bodies.itertuples()):
        assert [cell.text for cell in table_row.cells[1:]] == [
            f'{value:.2f}' for value in (body.inside_control_metal_t, body.outside_control_raw_metal_t,
                                       body.outside_control_scenario_metal_t, body.scenario_metal_t)]
    assert tables[0].rows[-1].cells[-1].text == f'{expected_t:.2f}'
    supported_bodies = bodies.loc[bodies.orebody_id.ne(0)]
    assert len(tables[1].rows) == len(supported_bodies) + 1
    for table_row, body in zip(tables[1].rows[1:], supported_bodies.itertuples()):
        assert [cell.text for cell in table_row.cells[1:]] == [
            f'{body.n_holes:.0f}', f'{body.mae_pct:.5f}', f'{body.rmse_pct:.5f}',
            f'{body.cv_coverage:.1%}', f'{body.scenario_metal_t:.2f}']
    for table_row, scenario in zip(tables[2].rows[1:], sensitivity.itertuples()):
        assert table_row.cells[1].text == f'{scenario.scenario_metal_t:.2f}'
    if policy['external_new_document']:
        assert fingerprint(policy['external_new_document'])['sha256'] == fingerprint(document)['sha256']
    result = {'status': 'complete', 'input_hashes_verified': len(records),
              'raw_segment_columns_preserved': True, 'independent_segment_arithmetic_verified': True,
              'per_body_sensitivity_excel_and_word_tables_verified': True,
              'independent_geological_validation': False, 'word_visual_page_rendering_performed': False,
              'scenario_metal_t': expected_t, 'outside_control_coefficient': policy['outside_control_coefficient'],
              'area2_unchanged_metal_t': math.fsum(area2.archived_metal_t)}
    (output / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Independently verify outside-control discount accounting')
    parser.add_argument('--output', type=Path, required=True)
    verify(parser.parse_args().output)


if __name__ == '__main__':
    main()
