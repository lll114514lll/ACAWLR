#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Run-level visual normalization cache."""

from __future__ import annotations

import numpy as np


class VisualScaleCache:
    def __init__(self):
        self._entries = {}

    def fit(self, scale_key, values, *, kind, unit=None, quantile=0.99,
            symmetric=False, minimum=1e-6, members=None):
        values = np.asarray(values, dtype=float)
        finite = values[np.isfinite(values)]
        if symmetric:
            magnitude = np.abs(finite)
            limit = max(float(np.quantile(magnitude, quantile)) if magnitude.size else 0.0,
                        float(minimum))
            vmin, vmax = -limit, limit
        else:
            positive = finite[finite >= 0]
            vmax = max(float(np.quantile(positive, quantile)) if positive.size else 0.0,
                       float(minimum))
            vmin = 0.0
        entry = {'scale_key': str(scale_key), 'kind': kind, 'unit': unit,
                 'vmin': vmin, 'vmax': vmax, 'quantile': float(quantile),
                 'symmetric': bool(symmetric), 'minimum': float(minimum),
                 'members': sorted(set(map(str, members or []))),
                 'n_values': int(finite.size),
                 'n_clipped': int(np.sum((finite < vmin) | (finite > vmax)))}
        self._entries[str(scale_key)] = entry
        return entry

    def fit_max(self, scale_key, raw_max, *, kind, unit=None, round_to=None,
                members=None, minimum=1e-6):
        vmax = max(float(raw_max), float(minimum))
        if round_to:
            vmax = float(np.ceil(vmax / round_to) * round_to)
        entry = {'scale_key': str(scale_key), 'kind': kind, 'unit': unit,
                 'vmin': 0.0, 'vmax': vmax, 'symmetric': False,
                 'policy': 'global_max', 'round_to': round_to,
                 'members': sorted(set(map(str, members or [])))}
        self._entries[str(scale_key)] = entry
        return entry

    def get(self, scale_key, default=None):
        return self._entries.get(str(scale_key), default)

    def require(self, scale_key):
        key = str(scale_key)
        if key not in self._entries:
            raise KeyError(f'visual scale not fitted: {key}')
        return self._entries[key]

    def export(self):
        return dict(sorted((key, dict(value)) for key, value in self._entries.items()))
