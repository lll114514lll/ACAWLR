#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Internal implementation module extracted from :mod:`voxel_prediction`."""

import numpy as np
import pandas as pd
import torch


def order_aspnn_anisotropy_columns(columns):
    """Return ASPNN anisotropy columns in the model's canonical order.

    The bridge exposes eight learned anisotropy channels, one magnitude
    channel, and three direction-bias channels.  Numeric suffixes are sorted
    numerically rather than lexicographically so the order remains correct if
    the channel width changes.
    """
    names = [str(column) for column in columns]
    known = []
    used = set()

    def _indexed(prefix):
        indexed = []
        for name in names:
            if not name.startswith(prefix):
                continue
            suffix = name[len(prefix):]
            if suffix.isdigit():
                indexed.append((int(suffix), name))
        return sorted(indexed)

    for _, name in _indexed('aspnn_aniso_'):
        known.append(name)
        used.add(name)
    if 'aspnn_aniso_mag' in names:
        known.append('aspnn_aniso_mag')
        used.add('aspnn_aniso_mag')
    for _, name in _indexed('aspnn_direction_'):
        known.append(name)
        used.add(name)

    # Preserve unsupported extension fields deterministically after the
    # documented channels instead of letting dictionary insertion order leak
    # into the model input contract.
    known.extend(sorted(name for name in names if name not in used))
    return known
import warnings
from scipy.interpolate import RegularGridInterpolator

from .voxel_prediction_config import *
from .voxel_prediction_config import _voxel_fingerprint
from .voxel_prediction_support import *

class VoxelToTabularBridge:
    """
    Bridges ASPNN 3D voxel outputs to tabular point features.

    Extracts anisotropy fields, prospect values, and geological context
    from the trained ASPNN model at arbitrary (x, y, z) point locations
    using tri-linear interpolation.

    Used by Step2/Step3 to inject ASPNN's geological understanding
    into the downstream GNNWR models.

    Parameters
    ----------
    voxel_pipeline : VoxelPredictionPipeline
        Trained voxel pipeline with area_results.
    device : torch.device
        Device for ASPNN inference.
    """

    def __init__(self, voxel_pipeline, device=None):
        self.pipeline = voxel_pipeline
        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        # Cache identity includes the spatial artifact contract.
        self._cache = {}
        self.prospect_projection_info = {}

    def get_area_fingerprint(self, area_key):
        result = self._get_area_result(area_key)
        return None if result is None else result.get('voxel_fingerprint')

    @property
    def bridge_fingerprint(self):
        payload = {
            str(key): result.get('voxel_fingerprint')
            for key, result in sorted(self.pipeline.area_results.items(), key=lambda item: str(item[0]))
            if result and not result.get('failed') and not result.get('skipped')
        }
        if self.pipeline.total_result and not self.pipeline.total_result.get('skipped'):
            payload['__ALL__'] = self.pipeline.total_result.get('voxel_fingerprint')
        return _voxel_fingerprint(payload) if payload else None

    def _get_area_result(self, area_key):
        """Retrieve area result from pipeline, with fallback."""
        r = self.pipeline.area_results.get(area_key)
        if r is None:
            r = self.pipeline.total_result
        if r is None or r.get('failed') or r.get('skipped'):
            return None
        return r

    def _extract_aniso_fields(self, area_key):
        """
        Run trained ASPNN forward pass on full geo_features grid
        to extract anisotropy magnitude, features, and direction bias.

        Caches results per area_key.
        """
        r = self._get_area_result(area_key)
        if r is None:
            return None
        fingerprint = r.get('voxel_fingerprint')
        if fingerprint is None:
            print(f'  [WARN] 矿区 {area_key} 缺少 voxel fingerprint，不缓存 bridge field')
        cache_key = (area_key, fingerprint)
        if fingerprint is not None and cache_key in self._cache:
            return self._cache[cache_key]

        trainer = r.get('trainer')
        geo_features = r.get('geo_features')
        if trainer is None or geo_features is None:
            return None

        model = trainer.model
        model.eval()

        geo_t = torch.as_tensor(geo_features, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            aniso_mag, struct_features, direction_bias, aniso_feat = \
                model.aniso_estimator(geo_t)

        fields = {
            'aniso_mag': aniso_mag[0, 0].cpu().numpy(),      # (D, H, W)
            'aniso_feat': aniso_feat[0].cpu().numpy(),      # (8, D, H, W)
            'direction_bias': direction_bias[0].cpu().numpy(),  # (3, D, H, W)
            'struct_features': struct_features[0].cpu().numpy(),  # (6, D, H, W)
        }
        if fingerprint is not None:
            self._cache[cache_key] = fields
        return fields

    def _get_voxel_grid_bounds(self, area_key):
        """Get voxel grid coordinate arrays for an area."""
        r = self._get_area_result(area_key)
        if r is None:
            return None
        meta = r.get('voxel_meta')
        if meta is None:
            return None
        return {
            'x_coords': np.asarray(meta['x_coords']),
            'y_coords': np.asarray(meta['y_coords']),
            'z_coords': np.asarray(meta['z_coords']),
            'shape': meta.get('shape'),
        }

    def _trilinear_sample(self, field, x_coords, y_coords, z_coords, points):
        """
        Tri-linear interpolation of a 3D field at arbitrary points.

        Parameters
        ----------
        field : (D, H, W) or (C, D, H, W) ndarray
        x_coords, y_coords, z_coords : 1D ndarrays
            Voxel center coordinates.
        points : (N, 3) ndarray
            Query points in (x, y, z) world coordinates.

        Returns
        -------
        values : (N,) or (N, C) ndarray
        """
        from scipy.interpolate import RegularGridInterpolator

        multi_channel = (field.ndim == 4)
        if multi_channel:
            C, D, H, W = field.shape
        else:
            D, H, W = field.shape

        # Build interpolator: RegularGridInterpolator expects (z, y, x) order
        # Field is stored as (D, H, W) = (z, y, x), so no transpose needed
        if multi_channel:
            # (C, D, H, W) → (D, H, W, C) matching (z, y, x, channel)
            values = field.transpose(1, 2, 3, 0)
        else:
            # (D, H, W) already matches (z, y, x) ordering
            values = field
        interp = RegularGridInterpolator(
            (z_coords, y_coords, x_coords),
            values,
            bounds_error=False, fill_value=np.nan)
        # Query at (z, y, x) order
        q = points[:, [2, 1, 0]]  # (x,y,z) → (z,y,x)
        return interp(q)

    def sample_aniso_at_points(self, spatial_coords_utm, area_key):
        """
        Sample ASPNN anisotropy features at tabular point locations.

        Parameters
        ----------
        spatial_coords_utm : (N, 3) ndarray
            Points in UTM meters (x, y, z).
        area_key : int or str
            Which area's ASPNN model to query.

        Returns
        -------
        dict with keys:
          'aspnn_aniso_mag': (N,) anisotropy magnitude [0,1]
          'aspnn_aniso_0'..'aspnn_aniso_7': (N,) anisotropy feature channels
          'aspnn_direction_0'..'aspnn_direction_2': (N,) direction bias channels
        """
        fields = self._extract_aniso_fields(area_key)
        bounds = self._get_voxel_grid_bounds(area_key)
        if fields is None or bounds is None:
            n = len(spatial_coords_utm)
            result = {'aspnn_aniso_mag': np.zeros(n, dtype=np.float32)}
            for i in range(8):
                result[f'aspnn_aniso_{i}'] = np.zeros(n, dtype=np.float32)
            for i in range(3):
                result[f'aspnn_direction_{i}'] = np.zeros(n, dtype=np.float32)
            return result

        xc, yc, zc = bounds['x_coords'], bounds['y_coords'], bounds['z_coords']
        pts = np.asarray(spatial_coords_utm, dtype=np.float64)

        result = {}

        # Anisotropy magnitude
        mag = self._trilinear_sample(fields['aniso_mag'], xc, yc, zc, pts)
        result['aspnn_aniso_mag'] = mag.astype(np.float32)

        # Anisotropy features (8 channels)
        aniso = self._trilinear_sample(fields['aniso_feat'], xc, yc, zc, pts)
        for i in range(aniso.shape[1] if aniso.ndim > 1 else 8):
            result[f'aspnn_aniso_{i}'] = (aniso[:, i] if aniso.ndim > 1
                                          else np.zeros(len(pts), dtype=np.float32))

        # Direction bias (3 channels)
        direc = self._trilinear_sample(fields['direction_bias'], xc, yc, zc, pts)
        for i in range(direc.shape[1] if direc.ndim > 1 else 3):
            result[f'aspnn_direction_{i}'] = (direc[:, i] if direc.ndim > 1
                                              else np.zeros(len(pts), dtype=np.float32))

        return result

    def sample_prospect_at_points(self, spatial_coords_utm, area_key):
        """
        Sample ASPNN prospect volume at tabular point locations.

        Returns
        -------
        aspnn_prospect : (N,) float32 values in [0, 1]
        """
        r = self._get_area_result(area_key)
        bounds = self._get_voxel_grid_bounds(area_key)
        if r is None or bounds is None:
            return np.zeros(len(spatial_coords_utm), dtype=np.float32)

        # Formal point sampling follows the continuous raw probability contract.
        # Binary predictions are intentionally not a silent substitute.
        volume = r.get('prospect_volume_raw')
        if volume is None:
            return np.full(len(spatial_coords_utm), np.nan, dtype=np.float32)

        xc, yc, zc = bounds['x_coords'], bounds['y_coords'], bounds['z_coords']
        pts = np.asarray(spatial_coords_utm, dtype=np.float64)

        val = self._trilinear_sample(np.asarray(volume).squeeze(), xc, yc, zc, pts)
        return val.astype(np.float32)

    def project_prospect_2d(self, area_key):
        """Project full inference probability within its explicit inference domain.

        Used for uranium reference comparison. The formal path requires
        ``probability_inference_raw`` and never substitutes a support-clipped field.

        Returns
        -------
        prospect_2d : (H, W) ndarray
        grid_x : (W,) ndarray  — X coordinates (UTM meters)
        grid_y : (H,) ndarray  — Y coordinates (UTM meters)
        """
        r = self._get_area_result(area_key)
        if r is None:
            return None, None, None

        volume = r.get('probability_inference_raw')
        bounds = self._get_voxel_grid_bounds(area_key)
        if volume is None or bounds is None:
            return None, None, None

        meta = r.get('voxel_meta')
        vol = np.asarray(volume)
        if vol.ndim != 3:
            raise ValueError(f'probability_inference_raw must be 3-D, got {vol.shape}')
        domain_value = (meta or {}).get('inference_domain_mask')
        if domain_value is None:
            raise ValueError('uranium comparison requires inference_domain_mask')
        domain = np.asarray(domain_value, dtype=bool).copy()
        if domain.shape != vol.shape:
            raise ValueError(f'inference_domain_mask shape {domain.shape} != {vol.shape}')
        padding_value = (meta or {}).get('padding_mask')
        if padding_value is not None:
            padding = np.asarray(padding_value, dtype=bool)
            if padding.shape != domain.shape:
                raise ValueError(f'padding_mask shape {padding.shape} != {domain.shape}')
            domain &= ~padding
        support_value = (meta or {}).get('valid_mask')
        if support_value is not None and np.asarray(support_value).shape != vol.shape:
            raise ValueError('valid_mask shape does not match probability shape')
        if not domain.any():
            raise ValueError('inference_domain_mask contains no non-padding voxels')
        prospect_2d = self.pipeline.project_to_2d(
            vol, method='connected_area_weighted', voxel_meta=meta,
            domain_mask=domain)
        prospect_2d = np.asarray(prospect_2d, dtype=np.float32)
        if prospect_2d.ndim != 2:
            raise ValueError(f'projected ASPNN field must be 2-D, got {prospect_2d.shape}')
        x_coords = np.asarray(bounds['x_coords'])
        y_coords = np.asarray(bounds['y_coords'])
        if prospect_2d.shape != (len(y_coords), len(x_coords)):
            raise ValueError(
                'projected ASPNN shape does not match voxel coordinates: '
                f'{prospect_2d.shape} != {(len(y_coords), len(x_coords))}')

        finite_domain = domain & np.isfinite(vol)
        supported = (finite_domain & np.asarray(support_value, dtype=bool)
                     if support_value is not None else np.zeros_like(domain))
        self.prospect_projection_info[area_key] = {
            'source': 'probability_inference_raw',
            'method': 'connected_area_weighted',
            'mask': 'inference_domain_mask_non_padding',
            'mask_strategy': 'inference_domain_non_padding',
            'mask_version': PROJECTION_MASK_VERSION,
            'distance_metric': (meta or {}).get(
                'distance_to_nearest_hole_semantics',
                '3d_euclidean_to_nearest_hole_interval_m'),
            'buffer_basis': 'nearest_hole_interval',
            'data_version': DATA_VERSION,
            'exclusion_list_hash': EXCLUSION_LIST_HASH,
            'domain_voxels': int(domain.sum()),
            'finite_voxels': int(finite_domain.sum()),
            'supported_voxels': int(supported.sum()),
            'extrapolated_voxels': int((finite_domain & ~supported).sum()),
            'projected_pixels': int(np.isfinite(prospect_2d).sum()),
        }

        return (prospect_2d, x_coords.copy(), y_coords.copy())

    def project_all_fields_2d(self, area_key):
        """
        Extract ALL ASPNN 2D field projections for the SpatialFieldRefiner.

        Runs the full ASPNN forward pass with return_proportions=True
        and return_redox=True, then applies valid Z-max to prospect and
        keeps Z-mean semantics for lithology/redox fields.

        Returns
        -------
        fields : dict with keys:
            'prospect_2d':      (H, W) float32 — valid-depth Z-max prospect volume
            'lith_mudstone_2d': (H, W) float32 — Z-mean softmax proportion
            'lith_siltstone_2d':(H, W) float32
            'lith_sandstone_2d':(H, W) float32
            'redox_2d':         (H, W) float32 — Z-mean redox prediction
            'grid_x':           (W,)  float64
            'grid_y':           (H,)  float64
        or None if no trained model for area_key.
        """
        r = self._get_area_result(area_key)
        if r is None:
            return None

        trainer = r.get('trainer')
        geo_features = r.get('geo_features')
        if trainer is None or geo_features is None:
            return None

        model = trainer.model
        model.eval()

        geo_t = torch.as_tensor(geo_features, dtype=torch.float32).unsqueeze(0).to(self.device)
        sc = getattr(trainer, 'spatial_coords', None)
        if sc is not None:
            sc = sc.to(self.device)

        with torch.no_grad():
            result = model(geo_t, spatial_coords=sc,
                          return_proportions=True, return_redox=True)
            if isinstance(result, tuple):
                prospect, prop_logits, redox_pred = result
            else:
                prospect = result
                prop_logits = None
                redox_pred = None

            # Formal raw field uses the same connected-area weighting as all
            # production 2D projections; Z-max remains a diagnostic only.
            prospect_np = prospect.squeeze().cpu().numpy()
            prospect_2d = self.pipeline.project_to_2d(
                prospect_np, method='connected_area_weighted',
                voxel_meta=r.get('voxel_meta'))

            # Lithology proportions: softmax then Z-mean
            lith_fields = {}
            if prop_logits is not None:
                prop_np = prop_logits.squeeze(0).cpu().numpy()  # (n_lith, D, H, W)
                prop_soft = np.exp(prop_np - prop_np.max(axis=0, keepdims=True))
                prop_soft = prop_soft / (prop_soft.sum(axis=0, keepdims=True) + 1e-8)

                lith_names = ['mudstone', 'siltstone', 'sandstone']
                for i, name in enumerate(lith_names):
                    if i < prop_soft.shape[0]:
                        lith_fields[f'lith_{name}_2d'] = prop_soft[i].mean(axis=0).astype(np.float32)

            # Redox: Z-mean
            redox_2d = None
            if redox_pred is not None:
                redox_np = redox_pred.squeeze().cpu().numpy()
                if redox_np.ndim == 3:
                    redox_2d = redox_np.mean(axis=0).astype(np.float32)
                else:
                    redox_2d = redox_np.astype(np.float32)

        bounds = self._get_voxel_grid_bounds(area_key)
        if bounds is None:
            return None
        fields = {
            'prospect_2d': prospect_2d.astype(np.float32),
            'grid_x': bounds['x_coords'].copy(),
            'grid_y': bounds['y_coords'].copy(),
        }
        fields.update(lith_fields)
        if redox_2d is not None:
            fields['redox_2d'] = redox_2d

        print(f"  [Bridge] ASPNN 全场投影: prospect={prospect_2d.shape}, "
              f"lith={list(lith_fields.keys())}, "
              f"range=[{prospect_2d.min():.3f}, {prospect_2d.max():.3f}]")
        return fields

    def sample_fields_at_points(self, points_xy, area_key):
        """
        Sample all ASPNN 2D fields at arbitrary (x, y) points.

        Parameters
        ----------
        points_xy : (N, 2) ndarray — (x, y) UTM coordinates
        area_key : int or str

        Returns
        -------
        fields : (N, n_fields) ndarray float32
            [prospect, lith_mudstone, lith_siltstone, lith_sandstone, redox]
        or None if fields not available.
        """
        fields_all = self.project_all_fields_2d(area_key)
        if fields_all is None:
            return None

        from scipy.interpolate import RegularGridInterpolator

        field_keys = ['prospect_2d', 'lith_mudstone_2d', 'lith_siltstone_2d',
                      'lith_sandstone_2d', 'redox_2d']
        stack = []
        for key in field_keys:
            if key in fields_all:
                stack.append(np.asarray(fields_all[key], dtype=np.float32))
        if not stack:
            return None
        field_stack = np.stack(stack, axis=0)  # (n_fields, H, W)

        gy = np.asarray(fields_all['grid_y'], dtype=np.float64)
        gx = np.asarray(fields_all['grid_x'], dtype=np.float64)

        interp = RegularGridInterpolator(
            (gy, gx),
            field_stack.transpose(1, 2, 0),  # (H, W, n_fields)
            bounds_error=False, fill_value=0.0)

        pts = np.asarray(points_xy, dtype=np.float64)
        result = interp(pts[:, [1, 0]]).astype(np.float32)  # (y, x) order
        return result

    def build_tabular_dataset(self, df, area_key,
                               spatial_columns=('x', 'y', 'z')):
        """
        Augment a tabular DataFrame with ASPNN per-point features.

        For each row, samples the ASPNN anisotropy field and prospect
        volume at the point's (x,y,z) location, adding new columns:
          aspnn_prospect, aspnn_aniso_0..7, aspnn_direction_0..2

        Parameters
        ----------
        df : DataFrame
            Tabular data with spatial columns.
        area_key : int or str
            Which area's ASPNN model to query.
        spatial_columns : tuple
            (x_col, y_col, z_col) names.

        Returns
        -------
        df_aug : DataFrame with added ASPNN feature columns.
        feature_cols_added : list of new column names.
        """
        x_col, y_col, z_col = spatial_columns[:3]
        if z_col not in df.columns:
            z_col = 'z_absolute' if 'z_absolute' in df.columns else 'z'

        pts = df[[x_col, y_col, z_col]].values.astype(np.float64)
        n = len(df)
        print(f"  [Bridge] 采样 ASPNN 特征: {n} 点 @ 矿区{area_key}")

        # Sample anisotropy
        aniso = self.sample_aniso_at_points(pts, area_key)
        # Sample prospect
        prospect = self.sample_prospect_at_points(pts, area_key)

        df_aug = df.copy()
        feature_cols_added = []

        df_aug['aspnn_prospect'] = prospect
        feature_cols_added.append('aspnn_prospect')

        for k in order_aspnn_anisotropy_columns(aniso.keys()):
            df_aug[k] = aniso[k]
            feature_cols_added.append(k)

        valid = np.isfinite(prospect)
        df_aug['aspnn_prior_available'] = valid.astype(bool)
        feature_cols_added.append('aspnn_prior_available')
        n_valid = int(valid.sum())
        print(f"  [Bridge] ASPNN 特征已添加: {len(feature_cols_added)} 列, "
              f"有效先验={n_valid}/{n}")

        return df_aug, feature_cols_added


class FoldLocalVoxelPrior:
    """Strict bridge for a voxel artifact fitted on one fold's holes only.

    It never falls back to ``total_result`` and rejects query holes that occur
    in the fit manifest.
    """

    def __init__(self, area_result, fit_group_keys):
        if area_result is None or area_result.get('failed') or area_result.get('skipped'):
            raise ValueError('a valid fold-local area_result is required')
        self.area_result = area_result
        self.fit_group_keys = frozenset(fit_group_keys)
        if not self.fit_group_keys:
            raise ValueError('fit_group_keys must not be empty')
        self.artifact_fingerprint = area_result.get('voxel_fingerprint')
        if self.artifact_fingerprint is None:
            raise ValueError('fold-local voxel artifact requires voxel_fingerprint')

    def predict_intervals(self, query_df, spatial_columns=('x', 'y', 'z'),
                          area_col='mining_area', hole_col='hole_id'):
        normalized_holes = query_df[hole_col].astype(str).str.strip().str.casefold()
        if area_col in query_df.columns:
            query_keys = set(zip(query_df[area_col], normalized_holes))
        else:
            query_keys = set(normalized_holes)
        overlap = self.fit_group_keys.intersection(query_keys)
        if overlap:
            raise ValueError(f'OOF query groups overlap voxel fit groups: {sorted(overlap, key=str)[:3]}')

        meta = self.area_result.get('voxel_meta') or {}
        volume = self.area_result.get('prospect_volume_raw')
        if volume is None:
            raise ValueError('fold-local artifact requires prospect_volume_raw')
        x_col, y_col, z_col = spatial_columns[:3]
        if z_col not in query_df.columns:
            z_col = ('z_center_absolute' if 'z_center_absolute' in query_df.columns
                     else 'z_absolute')
        points = query_df[[x_col, y_col, z_col]].to_numpy(np.float64)
        bridge = object.__new__(VoxelToTabularBridge)
        probability = bridge._trilinear_sample(
            np.asarray(volume).squeeze(), np.asarray(meta['x_coords']),
            np.asarray(meta['y_coords']), np.asarray(meta['z_coords']), points)
        available = np.isfinite(probability)
        return {
            'prior_probability': probability.astype(np.float32),
            'prior_available': available,
            'prior_kind': 'voxel_3d_oof',
            'model_fingerprint': self.artifact_fingerprint,
            'fit_group_hash': _voxel_fingerprint(sorted(map(str, self.fit_group_keys))),
        }


# Include private helpers because sibling implementation modules import them
# through this module's compatibility namespace.
__all__ = [name for name in globals() if not name.startswith('__')]
