import numpy as np
import pandas as pd

from ACAWLR.geo_modeling import current_geo_mask as current
from ACAWLR.standalone.rebuild_current_source_masks import source_support


def grid():
    return dict(x_coords=np.arange(8)*50.+25., y_coords=np.arange(8)*50.+25.,
                z_coords=np.arange(12)*5.+2.5, spacing=np.array([50., 50., 5.]),
                inference_domain_mask=np.ones((12, 8, 8), bool),
                padding_mask=np.zeros((12, 8, 8), bool))


def test_moving_hole_rebuilds_support_and_excludes_padding():
    meta = grid()
    meta['padding_mask'][:, :, -1] = True
    rows = pd.DataFrame(dict(mining_area=[1], x=[25.], y=[175.],
                             elevation=[40.], depth_from=[10.], depth_to=[20.]))
    before = source_support(rows, meta, 1)
    rows['x'] = 325.
    after = source_support(rows, meta, 1)
    assert before[:, :, 0].any() and not after[:, :, 0].any()
    assert after[:, :, 6].any() and not before[:, :, 6].any()
    assert not after[:, :, 7].any()
    assert not source_support(rows, meta, 2).any()


def test_disjoint_logged_intervals_do_not_fill_unsampled_gap():
    meta = grid()
    meta['z_coords'] = np.arange(80)*5.+2.5
    meta['inference_domain_mask'] = np.ones((80, 8, 8), bool)
    meta['padding_mask'] = np.zeros((80, 8, 8), bool)
    rows = pd.DataFrame(dict(mining_area=[1, 1], x=[175., 175.], y=[175., 175.],
        elevation=[400., 400.], depth_from=[0., 350.], depth_to=[10., 360.]))
    mask = source_support(rows, meta, 1)
    assert mask[-1, 3, 3] and mask[8, 3, 3]
    assert not mask[30:50].any()


def observations():
    return pd.DataFrame(dict(area_id=[1, 1, 1, 2], qc_status=['valid', 'valid', 'invalid', 'valid'],
        hole_id_norm=['thin', 'other_depth', 'invalid', 'other_area'],
        x=[175.]*4, y=[175.]*4, top_z_m=[11.2, 41.2, 26., 31.],
        bottom_z_m=[11., 41., 25., 30.]))


def test_exact_grade_intervals_preserve_thin_separate_layers_and_domain():
    meta = grid()
    gd = dict(intersections=observations())
    mask = current.rasterize_grade_intersections(gd, meta, 1)['mask']
    assert mask.sum() == 2 and mask[2, 3, 3] and mask[8, 3, 3]
    assert not mask[3:8].any()
    meta['inference_domain_mask'][8] = False
    assert current.rasterize_grade_intersections(gd, meta, 1)['mask'].sum() == 1


def test_grade_evidence_is_audited_without_overriding_sheet1_barren_hole(tmp_path, monkeypatch):
    meta = grid()
    workbook = tmp_path/'source.xlsx'
    workbook.write_bytes(b'observation fixture')
    intervals = pd.DataFrame(dict(hole_id=['thin'], mining_area=[1], x=[175.], y=[175.],
        mineralized=[0.], elevation=[60.], depth_from=[0.], depth_to=[60.]))
    monkeypatch.setattr(current, 'load_drillhole_frames', lambda _: (intervals, dict(intersections=observations())))
    monkeypatch.setattr(current, 'load_observed_orebody_pairs', lambda **_: ([], pd.DataFrame()))
    monkeypatch.setattr(current, '_model_family', lambda _: (None, [], {}, {}))
    mask, details = current.build_current_geo_mask(1, meta, tmp_path/'out', workbook)
    assert mask.sum() == 0
    assert details['grade_intersection_evidence']['added_cells'] == 0
    assert details['production_evidence']['grade_vs_Sheet1_conflict_cells'] == 2
    assert details['grade_intersection_evidence']['overlaps_sheet1_nonmineralized_cells'] == 2
    assert (tmp_path/'out/grade_intersection_observation_mask.npz').exists()
    with np.load(tmp_path/'out/grade_intersection_observation_mask.npz') as data:
        assert data['observed_mask'].sum() == 2
        assert not data['added_mask'].any()
