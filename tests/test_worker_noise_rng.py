import pandas as pd

from ACAWLR import datasets as datasets_module


class _WorkerInfo:
    def __init__(self, worker_id, seed):
        self.id = worker_id
        self.seed = seed


def test_worker_noise_rngs_are_distinct_and_stable(monkeypatch):
    frame = pd.DataFrame({
        'feature': [0.1, 0.2],
        'x': [1.0, 2.0],
        'y': [3.0, 4.0],
        'z': [5.0, 6.0],
        'target': [0.0, 1.0],
    })
    dataset = datasets_module.TabularProspectDataset(
        frame, ['feature'], 'target', scale_fn=None, enable_noise=True)

    monkeypatch.setattr(
        datasets_module, 'get_worker_info',
        lambda: _WorkerInfo(0, 1000))
    first = datasets_module._worker_noise_rng(dataset, dataset._noise_seed)
    assert first is datasets_module._worker_noise_rng(
        dataset, dataset._noise_seed)
    first_value = first.normal()

    monkeypatch.setattr(
        datasets_module, 'get_worker_info',
        lambda: _WorkerInfo(1, 1000))
    second = datasets_module._worker_noise_rng(dataset, dataset._noise_seed)
    assert second is not first
    assert second.normal() != first_value
