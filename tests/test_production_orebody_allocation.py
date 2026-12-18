import numpy as np
import pytest

from ACAWLR.production_orebody_allocation import (
    assign_connected_production_voxels, assign_production_voxels, prism_cell_overlap_volume,
)
from ACAWLR.orebody_resources import integrate_layer_part


def test_continuity_does_not_turn_remote_connected_body_into_scatter():
    morphology = np.ones((1, 1, 12), bool)
    selected = morphology.copy()
    reference = np.zeros_like(morphology)
    reference[0, 0, 0] = True
    result = assign_connected_production_voxels(selected, morphology, {1: reference}, [50., 50., 5.])
    assert (result['orebody_id'] == 1).all()
    assert result['geodesic_distance_m'][0, 0, -1] == pytest.approx(550.)
    assert not result['unanchored'].any()


def test_continuity_uses_display_morphology_without_adding_resource_cells():
    morphology = np.ones((1, 1, 7), bool)
    selected = morphology.copy()
    selected[0, 0, 2:5] = False
    reference = np.zeros_like(selected)
    reference[0, 0, 0] = True
    result = assign_connected_production_voxels(selected, morphology, {1: reference}, [50., 50., 5.])
    assert (result['orebody_id'][selected] == 1).all()
    assert not result['orebody_id'][~selected].any()


def test_continuity_preserves_unanchored_and_ambiguous_separately():
    morphology = np.ones((1, 1, 9), bool)
    morphology[0, 0, 5:7] = False
    first, second = np.zeros_like(morphology), np.zeros_like(morphology)
    first[0, 0, 0] = second[0, 0, 4] = True
    result = assign_connected_production_voxels(morphology, morphology, {1: first, 2: second}, [50., 50., 5.])
    np.testing.assert_array_equal(result['orebody_id'].ravel(), [1, 1, 0, 2, 2, 0, 0, 0, 0])
    assert result['unresolved'][0, 0, 2]
    assert result['unanchored'][0, 0, 7:].all()
    assert not (result['unresolved'] & result['unanchored']).any()


def test_conflicting_source_labels_are_not_arbitrarily_resolved():
    morphology = np.ones((1, 1, 3), bool)
    reference = np.zeros_like(morphology)
    reference[0, 0, 1] = True
    result = assign_connected_production_voxels(morphology, morphology, {1: reference, 2: reference}, [1., 1., 1.])
    assert not result['orebody_id'].any()
    assert result['source_conflict'][0, 0, 1]


def test_continuity_handles_empty_domain_and_rejects_selection_outside_it():
    empty = np.zeros((1, 1, 1), bool)
    result = assign_connected_production_voxels(empty, empty, {}, [1., 1., 1.])
    assert result['morphology_components'] == 0
    with pytest.raises(ValueError, match='contained'):
        assign_connected_production_voxels(~empty, empty, {}, [1., 1., 1.])


def test_unique_bounded_allocation_ties_and_supplement_conserve_cells():
    body = np.ones((1, 1, 8), dtype=bool)
    first, second = np.zeros_like(body), np.zeros_like(body)
    first[0, 0, 0] = second[0, 0, 4] = True
    result = assign_production_voxels(body, {1: first, 2: second}, [50., 50., 5.], 100., 5.)
    np.testing.assert_array_equal(result['orebody_id'].ravel(), [1, 1, 0, 2, 2, 2, 2, 0])
    assert result['ambiguous'][0, 0, 2]
    assert sum(row['cells'] for row in result['supplement_components']) == 2
    assert int((result['orebody_id'] > 0).sum()) + int((result['supplement_component'] > 0).sum()) == body.sum()


def test_vertical_limit_prevents_remote_layer_assignment():
    body = np.ones((4, 1, 1), dtype=bool)
    seed = np.zeros_like(body)
    seed[0] = True
    result = assign_production_voxels(body, {1: seed}, [50., 50., 5.], 100., 5.)
    np.testing.assert_array_equal(result['orebody_id'].ravel(), [1, 1, 0, 0])


def test_physical_overlap_is_fractional_and_conserves_sloping_prism_volume():
    top = np.array([[0., 0., 3.], [2., 0., 5.], [0., 2., 4.]])
    bottom = top.copy()
    bottom[:, 2] -= 1.
    part = {'status': 'ok', 'vertices': np.vstack([top, bottom]), 'top_vertex_count': 3,
            'top_faces': np.array([[0, 1, 2]])}
    meta = {'x_coords': np.array([.5, 1.5]), 'y_coords': np.array([.5, 1.5]),
            'z_coords': np.arange(.5, 5., 1.), 'spacing': [1., 1., 1.]}
    overlap = prism_cell_overlap_volume([part], meta)
    assert overlap.sum() == pytest.approx(integrate_layer_part(part)['volume_m3'])
    assert overlap.sum() == pytest.approx(2.)
    assert overlap.max() <= 1.
    assert (overlap > 0).sum() > 2


def test_reference_overlaps_remain_ambiguous_instead_of_double_counted():
    body = np.ones((1, 1, 1), bool)
    result = assign_production_voxels(body, {1: body, 2: body}, [50., 50., 5.])
    assert result['orebody_id'].item() == 0
    assert result['ambiguous'].item()
    assert result['supplement_component'].item() == 1


def test_flat_prism_on_cell_boundaries_is_not_counted_four_times():
    top = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
    bottom = top.copy()
    bottom[:, 2] = 0.
    part = {'status': 'ok', 'vertices': np.vstack([top, bottom]), 'top_vertex_count': 3,
            'top_faces': np.array([[0, 1, 2]])}
    meta = {'x_coords': [.5], 'y_coords': [.5], 'z_coords': [.5], 'spacing': [1., 1., 1.]}
    assert prism_cell_overlap_volume([part], meta).item() == pytest.approx(.5)


@pytest.mark.parametrize('seed', [1, 2, 3, 4])
def test_fractional_overlap_volume_conserves_random_linear_prisms(seed):
    generator = np.random.default_rng(seed)
    top = np.column_stack([np.array([[0., 0.], [2., 0.], [0., 2.]]), generator.uniform(1.5, 4.5, 3)])
    bottom = top.copy()
    bottom[:, 2] -= generator.uniform(.1, 1., 3)
    part = {'status': 'ok', 'vertices': np.vstack([top, bottom]), 'top_vertex_count': 3,
            'top_faces': np.array([[0, 1, 2]])}
    meta = {'x_coords': [.5, 1.5], 'y_coords': [.5, 1.5],
            'z_coords': np.arange(.5, 5., 1.), 'spacing': [1., 1., 1.]}
    overlap = prism_cell_overlap_volume([part], meta)
    assert overlap.sum() == pytest.approx(integrate_layer_part(part)['volume_m3'], rel=1e-10)
    assert (overlap >= 0).all() and (overlap <= 1. + 1e-10).all()


def test_supplement_preserves_arbitrary_cell_metal_and_reference_order():
    body = np.ones((1, 1, 8), dtype=bool)
    first, second = np.zeros_like(body), np.zeros_like(body)
    first[0, 0, 0] = second[0, 0, 4] = True
    forward = assign_production_voxels(body, {1: first, 2: second}, [50., 50., 5.])
    reverse = assign_production_voxels(body, {2: second, 1: first}, [50., 50., 5.])
    np.testing.assert_array_equal(forward['orebody_id'], reverse['orebody_id'])
    cell_metal = np.arange(1., 9.).reshape(body.shape)
    amounts = [cell_metal[forward['orebody_id'] == orebody].sum() for orebody in (0, 1, 2)]
    assert sum(amounts) == cell_metal[body].sum()
