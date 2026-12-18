import json

import numpy as np
import pandas as pd
import pytest

from ACAWLR.geo_modeling.voxel_grid import write_voxel_excel
from ACAWLR.standalone import audit_current_mineralization as audit_module


def test_isolated_audit_preserves_inputs_and_detects_stale_body(tmp_path, monkeypatch):
    directory = tmp_path / 'area1'
    directory.mkdir()
    probability = np.array([[[.2, .8], [.7, .9]], [[.1, .3], [.4, .5]]])
    observed = np.zeros_like(probability, dtype=bool)
    observed[:, 0, 0] = True
    meta = {'x_coords': np.array([5., 15.]), 'y_coords': np.array([5., 15.]),
            'z_coords': np.array([2.5, 7.5]), 'spacing': np.array([10., 10., 5.]),
            'valid_mask': np.ones_like(observed), 'classification_observation_mask': observed,
            'target_observed_raw': observed.astype(float),
            'inference_domain_mask': np.ones_like(observed)}
    write_voxel_excel(directory / 'voxel_predictions.xlsx', probability, meta, 1,
                       grade_result={'predicted_conditional_grade_pct': np.full_like(probability, .02)})
    geology = np.ones_like(observed)
    np.savez_compressed(directory / 'gempy_stratiform_geo_mask.npz', geo_mask=geology,
                        **{axis: meta[axis] for axis in ('x_coords', 'y_coords', 'z_coords')})
    np.savez_compressed(directory / 'current_interpretation_masks.npz',
                        effective_geo_mask=geology, body_mask=np.zeros_like(observed))
    pd.DataFrame({'x': [5., 15., 5., 15.], 'y': [5., 5., 15., 15.],
                  'geology_max_probability': [.12, .48, .42, .54]}).to_excel(
                      directory / 'geology_projection_values.xlsx', index=False)
    workbook = tmp_path / 'source.xlsx'
    workbook.write_bytes(b'fixed source fixture')
    intervals = pd.DataFrame({'hole_id': ['western'], 'mining_area': [1], 'x': [5.],
                              'y': [5.], 'mineralized': [1.],
                              'z_top_absolute': [9.], 'z_bottom_absolute': [1.]})
    monkeypatch.setattr(audit_module, 'load_drillhole_frames', lambda path: (intervals, {}))
    paths = list(directory.iterdir()) + [workbook]
    before = {path: path.read_bytes() for path in paths}
    output = tmp_path / 'audit'
    report = audit_module.audit(1, directory, workbook, output)
    assert report['population']['observed_voxels'] == 2
    assert report['population']['unknown_support_voxels'] == 6
    assert report['source_positive_outside_geology'] == 0
    assert not report['historical_snapshot']['matches_current_probability']
    assert report['historical_snapshot']['current_raw_same_mask_p60_voxels'] == 3
    assert not report['probabilities_modified']
    assert not report['labels_modified']
    assert all(path.read_bytes() == contents for path, contents in before.items())
    assert (output / 'western_domain_comparison.png').exists()
    assert json.loads((output / 'audit.json').read_text('utf-8'))['area'] == 1
    with pytest.raises(FileExistsError):
        audit_module.audit(1, directory, workbook, output)
