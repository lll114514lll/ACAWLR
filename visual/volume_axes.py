#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
3D volume axis convention helpers.

ACAWLR canonical voxel volume order is:

    (D, H, W) == (z, y, x)

where D matches voxel_meta['z_coords'], H matches voxel_meta['y_coords'],
and W matches voxel_meta['x_coords']. 2D slice-panel functions may still render
in plotting order (H, W, D), but conversion must be explicit through this module.
"""

import numpy as np


_CANONICAL_ORDER = 'DHW'
_ORDER_ALIASES = {
    'DHW': 'DHW',
    'ZYX': 'DHW',
    'Z,Y,X': 'DHW',
    'HWD': 'HWD',
    'YXD': 'HWD',
    'Y,X,Z': 'HWD',
    'WHD': 'WHD',
    'XYZ': 'WHD',
    'X,Y,Z': 'WHD',
}


def _norm_order(order):
    if order is None:
        return _CANONICAL_ORDER
    key = str(order).upper().replace(' ', '')
    return _ORDER_ALIASES.get(key, key)


def meta_shape_dhw(voxel_meta):
    """Return expected (D,H,W) from voxel_meta coordinate arrays when available."""
    if voxel_meta is None:
        return None
    try:
        z = voxel_meta.get('z_coords')
        y = voxel_meta.get('y_coords')
        x = voxel_meta.get('x_coords')
        if z is None or y is None or x is None:
            return None
        return (len(z), len(y), len(x))
    except Exception:
        return None


def canonicalize_volume_3d(volume, input_order='DHW', voxel_meta=None,
                           caller='volume', allow_padding=False):
    """
    Return a 3D volume in canonical (D,H,W) == (z,y,x) order.

    Parameters
    ----------
    volume : array-like
        3D volume, optionally wrapped by leading singleton/model dimensions.
    input_order : {'DHW','HWD','WHD','auto'}
        Declared axis order of the final 3D array. Use 'auto' only when
        voxel_meta is supplied and one of the supported shapes matches exactly.
    voxel_meta : dict or None
        Optional metadata with x_coords/y_coords/z_coords for validation.
    caller : str
        Name used in error messages.
    """
    arr = np.asarray(volume)
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim > 3:
        raise ValueError('volume has more than three non-singleton dimensions')
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    if arr.ndim != 3:
        raise ValueError(f"{caller}: expected 3D volume after squeeze, got shape={arr.shape}")

    order = _norm_order(input_order)
    expected = meta_shape_dhw(voxel_meta)

    if order == 'AUTO':
        if expected is None:
            order = 'DHW'
        elif arr.shape == expected:
            order = 'DHW'
        elif arr.shape == (expected[1], expected[2], expected[0]):
            order = 'HWD'
        elif arr.shape == (expected[2], expected[1], expected[0]):
            order = 'WHD'
        else:
            raise ValueError(
                f"{caller}: cannot infer 3D axis order from shape={arr.shape}; "
                f"expected DHW={expected} or HWD={(expected[1], expected[2], expected[0])}")

    if order == 'DHW':
        out = arr
    elif order == 'HWD':
        out = np.transpose(arr, (2, 0, 1))
    elif order == 'WHD':
        out = np.transpose(arr, (2, 1, 0))
    else:
        raise ValueError(f"{caller}: unsupported input_order={input_order!r}")

    if expected is not None and out.shape != expected:
        if not allow_padding or any(actual < wanted
                                    for actual, wanted in zip(out.shape, expected)):
            axis_names = ('z_coords', 'y_coords', 'x_coords')
            mismatch = next(
                (f'{axis_names[index]} length={wanted} does not match '
                 f'volume axis length={actual}'
                 for index, (actual, wanted) in enumerate(zip(out.shape, expected))
                 if actual != wanted),
                f'invalid canonical shape={out.shape}',
            )
            raise ValueError(f'{caller}: {mismatch}')
    return out


def volume_dhw_to_hwd(volume_dhw, caller='volume'):
    """Convert canonical (D,H,W) volume to plotting slice order (H,W,D)."""
    arr = canonicalize_volume_3d(volume_dhw, input_order='DHW', caller=caller)
    return np.transpose(arr, (1, 2, 0))


def describe_volume_order():
    return 'canonical 3D volume order is (D,H,W) == (z,y,x); plotting slices use (H,W,D) only after explicit conversion'
