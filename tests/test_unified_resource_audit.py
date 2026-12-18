import hashlib

import numpy as np
import pytest
from docx import Document

from ACAWLR.standalone.audit_unified_resources import (
    chapter_inventory, largest_component, occupied_space, slice_statistics, write_material, xy_bounds)
from ACAWLR.standalone.publish_production_thresholds import calculate_thresholds
from ACAWLR.tests.test_production_resource_recompute import inputs


def metadata(shape):
    return {'area_id': 1, 'shape': shape, 'spacing': [50., 100., 5.],
            'x_coords': 1000. + np.arange(shape[2]) * 50.,
            'y_coords': 2000. + np.arange(shape[1]) * 100.,
            'z_coords': 10. + np.arange(shape[0]) * 5.}


def test_largest_xy_component_uses_diagonal_neighbours_and_real_cells():
    mask = np.eye(4, dtype=bool)
    component = largest_component(mask)
    np.testing.assert_array_equal(component, mask)
    bounds = xy_bounds(component, metadata((1, 4, 4)))
    assert bounds['x_min'] == 975. and bounds['x_max'] == 1175.
    assert bounds['y_min'] == 1950. and bounds['y_max'] == 2350.
    assert component.sum() * 50. * 100. == 20000.
    assert bounds['x_span_m'] * bounds['y_span_m'] == 80000.
    assert not largest_component(np.zeros((4, 4), bool)).any()


def test_slice_fraction_denominators_and_global_maximum():
    shape = (3, 4, 5)
    body = np.zeros(shape, bool)
    body[1, 0, 0] = body[1, 1, 1] = body[1, 2, 2] = True
    body[1, 3, 0] = True
    prediction = np.ones(shape, bool)
    prediction[:, :, -1] = False
    geometry = body.copy()
    original = body.copy()
    rows, maximum = slice_statistics(body, prediction, geometry, metadata(shape), [1])
    assert maximum['index'] == 1 and maximum['z'] == 15.
    assert maximum['largest_component_cells'] == 3 and maximum['ore_cells'] == 4
    assert maximum['whole_plane_cells'] == 20
    assert maximum['ore_fraction_whole_plane'] == .2
    assert maximum['largest_fraction_whole_plane'] == .15
    assert maximum['ore_fraction_valid_xy'] == .25
    assert maximum['ore_fraction_geometry_slice'] == 1.
    assert maximum['bbox_fraction_whole_plane'] == .45
    assert rows[1]['selected_for_figure']
    np.testing.assert_array_equal(body, original)


def test_slice_body_outside_geometry_is_refused():
    body = np.ones((2, 3, 4), bool)
    with pytest.raises(ValueError, match='outside'):
        slice_statistics(body, body, np.zeros_like(body), metadata(body.shape))


def test_space_ratio_separates_volume_from_xy_projection_and_triangle_count():
    shape = (3, 4, 5)
    probability = np.full(shape, .2)
    probability[:, 0, 0] = .8
    geometry = np.zeros(shape, bool)
    geometry[:, 0, :2] = True
    meta = metadata(shape)
    meta['padding_mask'] = np.zeros(shape, bool)
    meta['padding_mask'][:, :, -1] = True
    row = occupied_space(probability, meta, geometry, .5)
    assert row['body_voxels'] == 3
    assert row['fraction_inference_volume'] == 3 / 48
    assert row['fraction_production_geometry'] == .5
    assert row['fraction_full_grid_volume'] == .05
    assert row['projected_ore_cells'] == 1
    assert row['projected_fraction_whole_plane'] == .05
    assert row['projected_fraction_valid_xy'] == 1 / 16
    assert row['body_volume_m3'] == 3 * 50 * 100 * 5


def test_common_resource_calculation_keeps_area2_identity():
    volume, geometry, excluded, _ = inputs()
    volume['voxel_meta']['area_id'] = 2
    rows, masks, projections = calculate_thresholds(volume, geometry, excluded, 2.1, (.82, .6))
    assert all(row['area'] == 2 for row in rows)
    assert not (masks['production_p820'] & ~masks['production_p600']).any()
    assert not projections.empty


def test_separate_word_material_does_not_modify_original(tmp_path):
    original = tmp_path / 'original.docx'
    document = Document()
    document.add_paragraph('第五章 原始地质说明')
    document.save(original)
    before = hashlib.sha256(original.read_bytes()).hexdigest()
    inventory = chapter_inventory(original)
    assert not any(inventory['resource_term_matches'].values())
    output, markdown = tmp_path / 'new.docx', tmp_path / 'new.md'
    write_material([('title', '资源量更新材料'), ('paragraph', 'P≥0.82，非经济储量'),
                    ('table', ('表A', ['矿区', '金属量/t'], [['1', '5295.72'], ['2', '3340.09']]))],
                   output, markdown)
    updated = Document(output)
    assert len(updated.tables) == 1
    assert updated.tables[0].cell(2, 1).text == '3340.09'
    assert 'P≥0.82' in markdown.read_text(encoding='utf-8')
    assert hashlib.sha256(original.read_bytes()).hexdigest() == before
