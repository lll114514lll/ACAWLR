import numpy as np
import pytest

from ACAWLR.geo_modeling.figures import probability_isosurface_mesh
from ACAWLR.standalone.render_production_isosurfaces import selected_domains


def test_reference_thresholds_keep_raw_scores_and_current_geometry():
    probability = np.full((4, 4, 4), .85, dtype=np.float32)
    probability[1, 1, 1] = .65
    meta = {'inference_domain_mask': np.ones_like(probability, bool),
            'padding_mask': np.zeros_like(probability, bool)}
    meta['padding_mask'][:, :, -1] = True
    geometry = np.ones_like(probability, bool)
    excluded = np.zeros_like(probability, bool)
    excluded[:, 0, :] = True
    original = probability.copy()
    domain, masks = selected_domains(probability, meta, geometry, excluded)
    assert not (domain & excluded).any()
    assert not domain[:, :, -1].any()
    assert masks['p500'][1, 1, 1] and not masks['p700'][1, 1, 1]
    assert not masks['p900'].any()
    assert not (masks['p700'] & ~masks['p500']).any()
    np.testing.assert_array_equal(probability, original)
    coordinates = {'x_coords': np.arange(4) * 50., 'y_coords': np.arange(4) * 50.,
                   'z_coords': np.arange(4) * 5., 'spacing': [50., 50., 5.]}
    _, faces = probability_isosurface_mesh(probability, coordinates, level=.7, domain_mask=domain)
    assert len(faces) > 0
    _, faces = probability_isosurface_mesh(probability, coordinates, level=.9, domain_mask=domain)
    assert len(faces) == 0


def test_incompatible_geometry_refused():
    with pytest.raises(ValueError, match='shape mismatch'):
        selected_domains(np.zeros((2, 2, 2)), {}, np.ones((1, 2, 2)), np.zeros((2, 2, 2)))
