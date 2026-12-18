import numpy as np
import pandas as pd
import pytest

from ACAWLR.geo_modeling.display_support import expand_source_display_support
from ACAWLR.standalone.source_voxel_comparison import (
    partition_shell, source_block_cells, source_block_quads,
)


def test_solid_blocks_keep_thin_source_and_equal_per_body_extents():
    # This layer lies between coarse Z centres and must not disappear.
    top = np.array([[.2, .3, 1.3], [8.2, .3, 1.3], [.2, 7.3, 1.3]])
    bottom = top.copy()
    bottom[:, 2] = 1.1
    part = dict(vertices=np.vstack((top, bottom)), top_faces=np.array([[0, 1, 2]]))
    counts = []
    for spacing in ((6., 6., 6.), (1., 1., .1)):
        quads, audit = source_block_quads([(4, part)], spacing, np.zeros(3))
        np.testing.assert_allclose(quads.min((0, 1)), [.2, .3, 1.1])
        np.testing.assert_allclose(quads.max((0, 1)), [8.2, 7.3, 1.3])
        counts.append(audit[0]['display_block_count'])
    assert counts[1] > counts[0] > 0


def test_solid_blocks_fill_interior_and_do_not_bridge_separate_source_layers():
    top = np.array([[0., 0., 5.], [5., 0., 5.], [0., 5., 5.]])
    bottom = top.copy()
    bottom[:, 2] = 0.
    part = dict(vertices=np.vstack((top, bottom)), top_faces=np.array([[0, 1, 2]]))
    cells = source_block_cells(part, np.ones(3), np.zeros(3))
    assert (1, 1, 2) in cells  # internal cell, not just surface intersections
    assert (4, 4, 2) not in cells  # outside triangular source footprint
    shifted = dict(vertices=part['vertices']+[0., 0., 10.], top_faces=part['top_faces'])
    combined = cells | source_block_cells(shifted, np.ones(3), np.zeros(3))
    assert (1, 1, 7) not in combined


def area3d(points):
    return sum(np.linalg.norm(np.cross(points[i]-points[0], points[i+1]-points[0]))/2
               for i in range(1, len(points)-1))


def test_partition_preserves_sloped_surface_area_and_exact_extents():
    vertices = np.array([[0., 0., 1.], [8., 0., 4.], [0., 7., 3.]])
    counts = []
    for spacing in ((6., 6., 6.), (1., 1., 1.)):
        pieces, _, cells = partition_shell(vertices, [[0, 1, 2]], spacing, np.zeros(3))
        assert sum(area3d(p) for p, _ in pieces) == pytest.approx(area3d(vertices))
        points = np.vstack([p for p, _ in pieces])
        np.testing.assert_allclose(points.min(0), vertices.min(0))
        np.testing.assert_allclose(points.max(0), vertices.max(0))
        counts.append(len(cells))
    assert counts[1] > counts[0]


def test_source_expansion_covers_holes_without_mutating_training_support_or_padding():
    shape = (3, 8, 8)
    base = np.zeros(shape, bool)
    base[1, 2, 2] = True
    before = base.copy()
    domain = np.ones(shape, bool)
    domain[:, :, -1] = False
    meta = dict(x_coords=np.arange(8)*10., y_coords=np.arange(8)*10.,
                z_coords=np.array([0., 5., 10.]), spacing=(10., 10., 5.),
                inference_domain_mask=domain)
    rows = pd.DataFrame(dict(area_id=[1]*3, orebody_id=[4]*3, qc_status=['valid']*3,
        hole_id_norm=['a', 'b', 'c'], x=[10., 50., 10.], y=[10., 10., 50.],
        top_z_m=[6.]*3, bottom_z_m=[4.]*3))
    vertices = pd.DataFrame(dict(area_id=[1]*4, orebody_id=[4]*4,
        qc_status=['valid']*3+['quarantined'], x_clean=[10., 50., 10., 1e8],
        y_clean=[10., 10., 50., 1e8]))
    mask, audit = expand_source_display_support(base, meta,
        dict(intersections=rows, vertices=vertices), xy_margin_m=10., z_margin_m=0.)
    np.testing.assert_array_equal(base, before)
    assert mask[1, 1, 1] and mask[1, 1, 5] and mask[1, 5, 1]
    assert not mask[:, :, -1].any()
    assert not mask[0].any() and not mask[2].any()
    assert audit['ignored_invalid_vertices'] == 1
    assert audit['added_cells'] > 0


def test_complete_source_boundary_preserves_concave_gap():
    shape = (3, 9, 9)
    base = np.zeros(shape, bool)
    meta = dict(x_coords=np.arange(9)*10., y_coords=np.arange(9)*10.,
                z_coords=np.array([0., 5., 10.]), spacing=(10., 10., 5.))
    ring = np.array([[0., 0.], [80., 0.], [80., 20.], [20., 20.], [20., 80.], [0., 80.]])
    rows = pd.DataFrame(dict(area_id=[1]*3, orebody_id=[4]*3, qc_status=['valid']*3,
        hole_id_norm=['a', 'b', 'c'], x=[10., 70., 10.], y=[10., 10., 70.],
        top_z_m=[6.]*3, bottom_z_m=[4.]*3))
    vertices = pd.DataFrame(dict(area_id=[1]*6, orebody_id=[4]*6, qc_status=['valid']*6,
                                 x_clean=ring[:, 0], y_clean=ring[:, 1]))
    data = dict(intersections=rows, vertices=vertices,
                polygons=[dict(area_id=1, orebody_id=4, vertices=ring)])
    mask, audit = expand_source_display_support(base, meta, data, xy_margin_m=0, z_margin_m=0)
    assert audit['uses_complete_source_boundary']
    assert mask[1, 1, 5] and mask[1, 5, 1]
    assert not mask[1, 4, 4]  # inside convex hull, outside actual L-shaped source boundary
    assert audit['ignored_invalid_vertices'] == 0
