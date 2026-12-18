#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Global anisotropic spatial-proximity priors.

This module deliberately separates the paper-style proximity network from the
3-D voxel backbone in :mod:`ACAWLR.networks`.  Coordinates are supplied in a
local Cartesian frame.  For the 3-D extension, z is absolute elevation after
collar elevation minus depth; it is not a depth coordinate with the opposite
sign.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


SPATIAL_PROXIMITY_SCHEMA_VERSION = 2
PAPER_ASPNN_2D_SCHEMA = "paper-aspnn-proximity-2d-v1"
EXTENDED_ASPNN_3D_SCHEMA = "extended-wpca-aspnn-proximity-3d-v1"


def _as_points(points, ndim: int) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != ndim:
        raise ValueError(f"points must have shape (N,{ndim}), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("points must contain only finite values")
    return arr


def _stable_sign(axis: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64).copy()
    pivot = int(np.argmax(np.abs(axis)))
    if axis[pivot] < 0:
        axis *= -1.0
    return axis


def _stable_hash(value) -> str:
    def safe(obj):
        if isinstance(obj, dict):
            return {str(k): safe(v) for k, v in sorted(obj.items(), key=lambda x: str(x[0]))}
        if isinstance(obj, (tuple, list)):
            return [safe(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return safe(obj.tolist())
        if isinstance(obj, np.generic):
            return safe(obj.item())
        if isinstance(obj, float) and not np.isfinite(obj):
            return str(obj)
        return obj
    payload = json.dumps(safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProximityReferenceSet:
    """Positive interval centers used to fit one fold-local proximity field."""

    row_ids: tuple
    group_keys: tuple
    centers: np.ndarray

    def __post_init__(self):
        centers = np.asarray(self.centers, dtype=np.float64)
        if centers.ndim != 2 or centers.shape[0] != len(self.row_ids):
            raise ValueError("reference centers and row_ids have incompatible shapes")
        if centers.shape[0] != len(self.group_keys):
            raise ValueError("reference centers and group_keys have incompatible shapes")
        if not np.isfinite(centers).all():
            raise ValueError("reference centers must be finite")
        centers.setflags(write=False)
        object.__setattr__(self, "centers", centers)

    @property
    def ndim(self):
        return int(self.centers.shape[1])


@dataclass
class ProximityEncoding:
    """Fold-local distance channels and diagnostics for query intervals."""

    values: np.ndarray
    nearest_distance: np.ndarray
    support_count: np.ndarray
    available: np.ndarray
    origin: np.ndarray
    scales: np.ndarray
    schema_version: int = SPATIAL_PROXIMITY_SCHEMA_VERSION

    def __post_init__(self):
        n = len(self.values)
        for name in ("nearest_distance", "support_count", "available"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} does not match encoding row count")


class WPCAProximityTransformer:
    """Fit a deterministic global WPCA coordinate frame and encode proximity.

    The transformer does not use the neural network or target values during
    ``transform``.  A query point is represented by absolute coordinates in
    the fitted principal frame to its nearest *eligible* positive interval.
    The nearest-positive representation is a fixed-width reduction of the
    paper's sample-to-grid proximity matrix and is suitable for tabular GNNWR.
    """

    def __init__(self, ndim=2, robust_scale=True, origin_mode="fit_min", physical_bandwidths=None):
        if ndim not in (2, 3):
            raise ValueError("ndim must be 2 or 3")
        self.ndim = int(ndim)
        self.robust_scale = bool(robust_scale)
        self.origin_mode = str(origin_mode)
        self.physical_bandwidths = (None if physical_bandwidths is None else
                                    np.asarray(physical_bandwidths, dtype=float))
        if self.physical_bandwidths is not None and (
                self.physical_bandwidths.shape != (self.ndim,) or
                not np.isfinite(self.physical_bandwidths).all() or
                np.any(self.physical_bandwidths <= 0)):
            raise ValueError('physical bandwidths must be finite positive per-axis metres')
        self.fitted = False

    def fit(self, points, *, groups=None, weights=None, origin=None):
        points = _as_points(points, self.ndim)
        n = len(points)
        if n == 0:
            raise ValueError("at least one reference point is required")
        if groups is None:
            groups = np.arange(n, dtype=object)
        groups = np.asarray(groups, dtype=object)
        if len(groups) != n:
            raise ValueError("groups must have one entry per reference point")
        if weights is None:
            weights = np.ones(n, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(weights) != n or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("weights must be finite and non-negative")
        if weights.sum() <= 0:
            weights = np.ones(n, dtype=np.float64)

        if origin is None:
            if self.origin_mode == "fit_min":
                origin = points.min(axis=0)
            elif self.origin_mode == "fit_median":
                origin = np.median(points, axis=0)
            else:
                raise ValueError(f"unsupported origin_mode: {self.origin_mode}")
        origin = _as_points(np.asarray(origin, dtype=np.float64).reshape(1, -1), self.ndim)[0]
        local = points - origin
        # Coordinates are first expressed relative to the study-area origin,
        # then standardized using fit-fold axis scales.  This is essential in
        # 3-D: projected x/y and absolute elevation z share a spatial model but
        # must not be mixed by raw numeric magnitude.
        if self.robust_scale:
            coordinate_center = np.median(local, axis=0)
            coordinate_scales = np.median(
                np.abs(local - coordinate_center), axis=0) * 1.4826
        else:
            coordinate_center = np.average(local, axis=0, weights=weights)
            coordinate_scales = np.std(local, axis=0)
        fallback_scales = np.std(local, axis=0)
        coordinate_scales = np.where(coordinate_scales > 1e-9,
                                     coordinate_scales, fallback_scales)
        coordinate_scales = np.where(coordinate_scales > 1e-9,
                                     coordinate_scales, 1.0)
        standardized = (local - coordinate_center) / coordinate_scales
        mean = np.average(standardized, axis=0, weights=weights)
        centered = standardized - mean
        covariance = (centered * weights[:, None]).T @ centered / max(weights.sum(), 1e-12)
        covariance = (covariance + covariance.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(-eigenvalues, kind='stable')
        eigenvalues = np.asarray(eigenvalues[order], dtype=np.float64)
        axes = np.asarray(eigenvectors[:, order], dtype=np.float64)
        axes = np.column_stack([_stable_sign(axes[:, i]) for i in range(self.ndim)])

        # Axis-wise scales are a coordinate contract, not learned target data.
        if self.robust_scale:
            scales = np.median(np.abs(centered @ axes), axis=0) * 1.4826
        else:
            scales = np.sqrt(np.maximum(eigenvalues, 0.0))
        fallback = np.std(centered, axis=0) * 1.4826
        scales = np.where(scales > 1e-9, scales, fallback)
        scales = np.where(scales > 1e-9, scales, 1.0)

        self.origin_ = origin
        self.coordinate_center_ = coordinate_center
        self.coordinate_scales_ = coordinate_scales
        self.mean_ = mean
        self.axes_ = axes
        self.eigenvalues_ = eigenvalues
        self.scales_ = scales
        self.reference_points_ = points.copy()
        self.reference_groups_ = groups.copy()
        self.reference_transformed_ = (centered @ axes) / scales
        self.reference_hash_ = _stable_hash({
            "schema": self.schema,
            "points": points,
            "groups": groups.tolist(),
            "origin": origin,
            "weights": weights,
        })
        self.fitted = True
        return self

    @property
    def schema(self):
        return PAPER_ASPNN_2D_SCHEMA if self.ndim == 2 else EXTENDED_ASPNN_3D_SCHEMA

    def _transform_coordinates(self, points):
        if not self.fitted:
            raise RuntimeError("fit must be called before transform")
        points = _as_points(points, self.ndim)
        local = points - self.origin_
        standardized = (local - self.coordinate_center_) / self.coordinate_scales_
        return ((standardized - self.mean_) @ self.axes_) / self.scales_

    def transform(self, points, *, groups=None, exclude_same_group=False):
        query = _as_points(points, self.ndim)
        n = len(query)
        if groups is None:
            groups = np.full(n, None, dtype=object)
        groups = np.asarray(groups, dtype=object)
        if len(groups) != n:
            raise ValueError("query groups must have one entry per point")
        q = self._transform_coordinates(query)
        values = np.zeros((n, self.ndim), dtype=np.float32)
        nearest = np.full(n, np.inf, dtype=np.float32)
        support = np.zeros(n, dtype=np.int32)
        available = np.zeros(n, dtype=bool)
        for i in range(n):
            keep = np.ones(len(self.reference_groups_), dtype=bool)
            if exclude_same_group and groups[i] is not None:
                keep &= self.reference_groups_ != groups[i]
            idx = np.flatnonzero(keep)
            if len(idx) == 0:
                continue
            delta = self.reference_transformed_[idx] - q[i]
            if self.physical_bandwidths is not None:
                delta = (self.reference_points_[idx] - query[i]) / self.physical_bandwidths
            dist = np.linalg.norm(delta, axis=1)
            j = int(np.argmin(dist))
            values[i] = (np.abs(delta[j]) if self.physical_bandwidths is None else
                         1. - np.exp(-.5 * delta[j] ** 2)).astype(np.float32)
            nearest[i] = float(dist[j])
            support[i] = int(len(idx))
            available[i] = True
        return ProximityEncoding(values, nearest, support, available,
                                 self.origin_.copy(), self.scales_.copy())

    def state_dict(self):
        if not self.fitted:
            raise RuntimeError("cannot serialize an unfitted transformer")
        return {
            "schema_version": SPATIAL_PROXIMITY_SCHEMA_VERSION,
            "schema": self.schema,
            "ndim": self.ndim,
            "robust_scale": self.robust_scale,
            "origin_mode": self.origin_mode,
            "physical_bandwidths": (None if self.physical_bandwidths is None else
                                     self.physical_bandwidths.copy()),
            "encoding_mode": ('wpca' if self.physical_bandwidths is None else 'separate_physical_xyz'),
            "origin": self.origin_.copy(),
            "coordinate_center": self.coordinate_center_.copy(),
            "coordinate_scales": self.coordinate_scales_.copy(),
            "mean": self.mean_.copy(),
            "axes": self.axes_.copy(),
            "eigenvalues": self.eigenvalues_.copy(),
            "scales": self.scales_.copy(),
            "reference_points": self.reference_points_.copy(),
            "reference_groups": self.reference_groups_.copy(),
            "reference_transformed": self.reference_transformed_.copy(),
            "reference_hash": self.reference_hash_,
        }

    @classmethod
    def from_state_dict(cls, state):
        if not isinstance(state, dict):
            raise TypeError('transformer state must be a dictionary')
        if int(state.get('schema_version', -1)) != SPATIAL_PROXIMITY_SCHEMA_VERSION:
            raise ValueError('unsupported spatial proximity state schema')
        transformer = cls(
            ndim=int(state['ndim']),
            robust_scale=bool(state.get('robust_scale', True)),
            origin_mode=str(state.get('origin_mode', 'fit_min')),
            physical_bandwidths=state.get('physical_bandwidths'),
        )
        if state.get('schema') != transformer.schema:
            raise ValueError('spatial proximity state schema does not match ndim')
        required = (
            'origin', 'coordinate_center', 'coordinate_scales', 'mean',
            'axes', 'eigenvalues', 'scales', 'reference_points',
            'reference_groups', 'reference_transformed', 'reference_hash',
        )
        missing = [key for key in required if key not in state]
        if missing:
            raise ValueError(f'spatial proximity state missing fields: {missing}')
        reference_points = _as_points(state['reference_points'], transformer.ndim)
        reference_groups = np.asarray(state['reference_groups'], dtype=object).reshape(-1)
        reference_transformed = np.asarray(state['reference_transformed'], dtype=np.float64)
        if len(reference_groups) != len(reference_points):
            raise ValueError('reference groups do not match reference points')
        if reference_transformed.shape != reference_points.shape:
            raise ValueError('reference transformed coordinates have invalid shape')
        transformer.origin_ = _as_points(
            np.asarray(state['origin'], dtype=np.float64).reshape(1, -1),
            transformer.ndim)[0]
        transformer.coordinate_center_ = _as_points(
            np.asarray(state['coordinate_center'], dtype=np.float64).reshape(1, -1),
            transformer.ndim)[0]
        transformer.coordinate_scales_ = _as_points(
            np.asarray(state['coordinate_scales'], dtype=np.float64).reshape(1, -1),
            transformer.ndim)[0]
        transformer.mean_ = _as_points(
            np.asarray(state['mean'], dtype=np.float64).reshape(1, -1),
            transformer.ndim)[0]
        transformer.axes_ = np.asarray(state['axes'], dtype=np.float64)
        transformer.eigenvalues_ = np.asarray(state['eigenvalues'], dtype=np.float64)
        transformer.scales_ = np.asarray(state['scales'], dtype=np.float64)
        if transformer.axes_.shape != (transformer.ndim, transformer.ndim):
            raise ValueError('axes have invalid shape')
        for name in ('coordinate_scales_', 'mean_', 'eigenvalues_', 'scales_'):
            if getattr(transformer, name).shape != (transformer.ndim,):
                raise ValueError(f'{name} has invalid shape')
        if not all(np.isfinite(value).all() for value in (
                transformer.origin_, transformer.coordinate_center_,
                transformer.coordinate_scales_, transformer.mean_,
                transformer.axes_, transformer.eigenvalues_,
                transformer.scales_, reference_transformed)):
            raise ValueError('spatial proximity state contains non-finite values')
        transformer.reference_points_ = reference_points.copy()
        transformer.reference_groups_ = reference_groups.copy()
        transformer.reference_transformed_ = reference_transformed.copy()
        transformer.reference_hash_ = str(state['reference_hash'])
        transformer.fitted = True
        return transformer


class _SWNNStyleProximityMLP(nn.Module):
    """The explicit hidden-layer convention borrowed from GNNWR's SWNN."""

    def __init__(self, ndim, seed=None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(int(seed))
        layers = []
        last = int(ndim)
        for index, width in enumerate((16, 8, 4)):
            layers.extend([
                nn.Linear(last, width),
                nn.BatchNorm1d(width),
                nn.PReLU(init=0.1),
                nn.Dropout(0.2),
            ])
            last = width
        layers.append(nn.Linear(last, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x.float())


class PaperASPNN2D(_SWNNStyleProximityMLP):
    """Paper-shaped 2-D ASPNN: 2→16→8→4→1.

    The supplementary table specifies widths but not activations.  The
    SWNN-style hidden encoding is therefore an explicit implementation choice,
    recorded here rather than presented as a fact about the paper source.
    """

    architecture_kind = "paper_aspnn_proximity_2d"
    input_dim = 2

    def __init__(self, **kwargs):
        super().__init__(2, **kwargs)

    @property
    def metadata(self):
        return {"architecture_kind": self.architecture_kind,
                "input_dim": 2, "hidden_widths": (16, 8, 4),
                "hidden_encoding": "Linear-BatchNorm1d-PReLU0.1-Dropout0.2",
                "activation_source": "GNNWR_SWNN_reference_assumption"}


class GeologicalProximityASPNN(_SWNNStyleProximityMLP):
    """Opt-in 3D proximity plus confidence-weighted sedimentary geometry."""

    input_dim = 11
    architecture_kind = 'experimental_wpca3d_sedimentary_geometry'

    def __init__(self, **kwargs):
        super().__init__(self.input_dim, **kwargs)


class ExtendedWPCAASPNN3D(_SWNNStyleProximityMLP):
    """Explicit 3-D WPCA extension: 3→16→8→4→1."""

    architecture_kind = "extended_wpca_aspnn_proximity_3d"
    input_dim = 3

    def __init__(self, **kwargs):
        super().__init__(3, **kwargs)

    @property
    def metadata(self):
        return {"architecture_kind": self.architecture_kind,
                "input_dim": 3, "hidden_widths": (16, 8, 4),
                "hidden_encoding": "Linear-BatchNorm1d-PReLU0.1-Dropout0.2",
                "extension_of": PAPER_ASPNN_2D_SCHEMA}


def fit_proximity_classifier(model, train_encoding, train_target,
                             valid_encoding=None, valid_target=None,
                             *, n_epochs=40, lr=1e-3, patience=10,
                             batch_size=32, device=None, seed=42):
    """Fit one fold-local ASPNN probability prior.

    The caller owns fold construction. ``train_encoding`` must already have
    same-composite-hole references excluded; validation encodings must come
    from a transformer fitted without validation holes.
    """
    x = np.asarray(train_encoding, dtype=np.float32)
    y = np.asarray(train_target, dtype=np.float32).reshape(-1, 1)
    if x.ndim != 2 or x.shape[1] != model.input_dim or len(x) != len(y):
        raise ValueError('training encoding/target shape mismatch')
    if len(np.unique(y)) != 2:
        raise ValueError('fold-local ASPNN requires both interval classes')
    if (valid_encoding is None) != (valid_target is None):
        raise ValueError('validation encoding and target must be provided together')
    has_validation = valid_encoding is not None
    if has_validation:
        vx = np.asarray(valid_encoding, dtype=np.float32)
        vy = np.asarray(valid_target, dtype=np.float32).reshape(-1, 1)
        if vx.ndim != 2 or vx.shape[1] != model.input_dim or len(vx) != len(vy):
            raise ValueError('validation encoding/target shape mismatch')

    torch.manual_seed(int(seed))
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                        batch_size=min(int(batch_size), len(x)), shuffle=True,
                        drop_last=len(x) % int(batch_size) == 1,
                        generator=torch.Generator().manual_seed(int(seed)))
    positives = float(y.sum()); negatives = float(len(y) - positives)
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    valid_x = (torch.as_tensor(vx, dtype=torch.float32, device=device)
               if has_validation else None)
    valid_y = (torch.as_tensor(vy, dtype=torch.float32, device=device)
               if has_validation else None)
    best_loss = float('inf') if has_validation else None
    best_state, wait, history = None, 0, []
    for epoch in range(int(n_epochs)):
        model.train()
        train_total = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            train_total += float(loss.detach()) * len(batch_x)
        val_loss = None
        if has_validation:
            model.eval()
            with torch.no_grad():
                val_loss = float(criterion(model(valid_x), valid_y).detach())
        history.append({'epoch': epoch + 1,
                        'train_loss': train_total / max(len(x), 1),
                        'valid_loss': val_loss})
        if not has_validation:
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        elif val_loss < best_loss - 1e-8:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= int(patience):
                break
    if best_state is None:
        raise RuntimeError('fold-local ASPNN failed to produce a finite state')
    model.load_state_dict(best_state)
    model.to(device).eval()
    return {'model': model, 'history': history, 'best_loss': best_loss,
            'best_state': best_state}


def predict_proximity_probability(model, encoding, device=None):
    values = np.asarray(encoding, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != model.input_dim:
        raise ValueError('encoding shape does not match ASPNN input')
    device = device or next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(values, dtype=torch.float32, device=device))
        probability = torch.sigmoid(logits)
    return probability.cpu().numpy().reshape(-1).astype(np.float32)


def build_proximity_reference_set(points, groups, row_ids=None):
    points = np.asarray(points, dtype=np.float64)
    if row_ids is None:
        row_ids = tuple(range(len(points)))
    return ProximityReferenceSet(tuple(row_ids), tuple(groups), points)
