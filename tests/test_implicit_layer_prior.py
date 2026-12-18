import numpy as np
import pytest
import torch

from ACAWLR.implicit_layer_prior import (
    CHANNEL, _affinity, implicit_layer_config, insert_affinity_channel,
    layer_prior_loss, soft_mapping_probability)


def _settings(**overrides):
    return implicit_layer_config({'vertical_scale_m': 10., 'lateral_scale_m': 100., **overrides})


def test_affinity_is_one_inside_and_decays_anisotropically():
    labels = np.zeros((20, 5, 5), int)
    labels[10, 2, 2] = 1
    affinity = _affinity(labels, (50., 50., 5.), _settings())
    assert affinity[10, 2, 2] == pytest.approx(1.)
    # 2 cells = 10 m vertically -> exp(-1); 2 cells = 100 m laterally -> exp(-1)
    assert affinity[12, 2, 2] == pytest.approx(np.exp(-1.), rel=1e-5)
    assert affinity[10, 2, 4] == pytest.approx(np.exp(-1.), rel=1e-5)
    assert affinity.min() >= 0 and affinity.max() <= 1
    assert _affinity(None, (50., 50., 5.), _settings()) is None


def _grid(n_core=3, n_derived=1, n_thick=2, n_lith=1, shape=(4, 3, 2)):
    names = ([f'c{i}' for i in range(n_core)] + [f'd{i}' for i in range(n_derived)] +
             [f't{i}' for i in range(n_thick)] + [f'l{i}' for i in range(n_lith)])
    geo = np.stack([np.full(shape, index, np.float32) for index in range(len(names))])
    edges = np.cumsum([0, n_core, n_derived, n_thick, n_lith])
    meta = {'all_channel_names': names, 'derived_channel_names': names[edges[1]:edges[2]],
            'channel_slices': {'core': slice(edges[0], edges[1]), 'derived': slice(edges[1], edges[2]),
                               'thickness': slice(edges[2], edges[3]), 'lith_thick': slice(edges[3], edges[4])},
            'padding_mask': np.zeros(shape, bool)}
    meta['padding_mask'][-1] = True
    return geo, np.zeros(shape), meta


@pytest.mark.parametrize('n_derived', [0, 1])
def test_insert_channel_keeps_every_group_addressable(n_derived):
    geo, target, meta = _grid(n_derived=n_derived)
    affinity = np.full(geo.shape[1:], .5, np.float32)
    new_geo, _, new_meta = insert_affinity_channel((geo, target, meta), affinity, {'available': True})
    assert new_geo.shape[0] == geo.shape[0] + 1
    assert new_meta['all_channel_names'][new_meta['channel_slices']['derived'].stop - 1] == CHANNEL
    for group in ('core', 'thickness', 'lith_thick'):
        old, new = meta['channel_slices'][group], new_meta['channel_slices'][group]
        assert np.array_equal(geo[old], new_geo[new])
    layer = new_geo[new_meta['name_to_idx'][CHANNEL]]
    assert np.all(layer[-1] == 0) and np.all(layer[:-1] == .5)  # padding zeroed


def test_soft_mapping_downweights_but_never_zeroes():
    p = np.array([.9, .9, .9], np.float32)
    affinity = np.array([1., .5, 0.], np.float32)
    q = soft_mapping_probability(p, affinity, floor=.6)
    assert q[0] == pytest.approx(.9) and q[2] == pytest.approx(.54) and q[1] == pytest.approx(.72)
    assert np.all(q > 0)


def test_layer_loss_only_penalises_unobserved_excess():
    logits = torch.full((1, 1, 1, 1, 3), 3., requires_grad=True)  # p ~= 0.953
    affinity = torch.tensor([[[[1., 0., 0.]]]])
    unobserved = torch.tensor([[[[True, True, False]]]])
    loss = layer_prior_loss(logits, affinity, unobserved, floor=.6)
    assert loss.item() == pytest.approx((torch.sigmoid(torch.tensor(3.)) - .6).item() / 2, rel=1e-5)
    loss.backward()
    assert logits.grad[..., 2].abs().item() == 0 and logits.grad[..., 0].abs().item() == 0
    assert logits.grad[..., 1].item() > 0
    assert layer_prior_loss(logits, affinity, torch.zeros_like(unobserved), .6).item() == 0


def test_config_validation():
    with pytest.raises(ValueError):
        implicit_layer_config({'mapping_floor': 1.5})
    with pytest.raises(ValueError):
        implicit_layer_config({'vertical_scale_m': 0.})
