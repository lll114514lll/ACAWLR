import json

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

from ACAWLR.run_example import _area3_complement_products


def _area3_frame():
    rows = []
    points = [(706200.0, 4665000.0),
              (707400.0, 4666200.0),
              (708800.0, 4667400.0),
              (709600.0, 4667800.0)]
    for index, (x, y) in enumerate(points):
        rows.extend([
            {'hole_id': f'a3_{index}', 'mining_area': 3,
             'x': x, 'y': y, 'depth_from': 0.0, 'depth_to': 8.0,
             'rock_type': '砂岩', 'mineralized': 0},
            {'hole_id': f'a3_{index}', 'mining_area': 3,
             'x': x, 'y': y, 'depth_from': 8.0, 'depth_to': 13.0,
             'rock_type': '泥岩', 'mineralized': 0},
            {'hole_id': f'a3_{index}', 'mining_area': 3,
             'x': x, 'y': y, 'depth_from': 13.0, 'depth_to': 17.0,
             'rock_type': '粉砂岩', 'mineralized': 1},
        ])
    return pd.DataFrame(rows)


def test_area3_complement_outputs_thickness_data_and_audit(tmp_path):
    result = _area3_complement_products(
        _area3_frame(), {}, output_dir=str(tmp_path))

    assert result['status'] == 'generated'
    expected = {
        'area3_definition.json',
        'area3_bandwidth_selection.json',
        'area3_metrics.json',
        'area3_metrics.csv',
        'area3_thickness_data.npz',
        'area3_mudstone_thickness.png',
        'area3_siltstone_thickness.png',
        'area3_sandstone_thickness.png',
        'area3_mineralized_thickness.png',
        'area3_total_thickness.png',
    }
    assert expected.issubset({path.name for path in tmp_path.iterdir()})

    definition = json.loads(
        (tmp_path / 'area3_definition.json').read_text(encoding='utf-8'))
    assert definition['area3_definition'].startswith('global_complement')
    assert definition['complement_cells'] > 0
    assert definition['complement_fraction'] < 1.0

    bandwidth = json.loads(
        (tmp_path / 'area3_bandwidth_selection.json').read_text(encoding='utf-8'))
    assert bandwidth['selection_status'] == 'data_adaptive_initializer_only'
    assert bandwidth['formal_validation_selection'] == 'not_used_for_formal_metrics'

    data = np.load(tmp_path / 'area3_thickness_data.npz')
    assert data['complement_mask'].shape == data['mudstone_thickness'].shape
    assert data['complement_mask'].shape == (200, 200)
    assert np.all(data['mudstone_thickness'][~data['complement_mask']] == 0)
