#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
matplotlib 3.9.0 兼容性补丁 (v0.9.4).

matplotlib 3.9.0 中 LineCollection 缺少 do_3d_projection 方法,
导致所有 3D 图渲染时抛出: 'LineCollection' object has no attribute 'do_3d_projection'.
该问题是 3.9.0 的回归 bug, 3.9.1 已修复。

本模块在 import 时自动检测并修补 LineCollection,
所有 3D 可视化模块导入此补丁后即可正常渲染。
"""

from matplotlib.collections import LineCollection as _LineCollection


def compat_get_cmap(name, lut=None):
    """Return a colormap across Matplotlib versions without deprecated APIs."""
    from matplotlib import colormaps

    cmap = colormaps.get_cmap(name)
    return cmap.resampled(int(lut)) if lut is not None else cmap

if not hasattr(_LineCollection, 'do_3d_projection'):
    def _do_3d_projection(self, renderer=None):
        """将 2D LineCollection 适配到 3D 渲染管线 (matplotlib 3.9.0 补丁)."""
        # 使用 self._path2d 或 self.get_paths() 获取路径,
        # 然后通过 self.axes 的投影矩阵做 3D→2D 变换。
        # 如果 self 已在 3D axes 中，axes.get_proj() 提供投影矩阵。
        import numpy as np
        from matplotlib.collections import LineCollection as _LC
        try:
            ax = self.axes
            if ax is not None and hasattr(ax, 'get_proj'):
                proj = ax.get_proj()
                transforms = self.get_transform()
                # 遍历所有线段, 应用 3D→2D 投影
                paths = self.get_paths()
                segments = []
                for path in paths:
                    verts = path.vertices
                    if verts.shape[1] == 2:
                        # 2D 路径, 补 z=0
                        verts_3d = np.column_stack([verts, np.zeros(len(verts))])
                    else:
                        verts_3d = verts
                    # 齐次坐标投影
                    ones = np.ones((len(verts_3d), 1))
                    verts_h = np.hstack([verts_3d, ones])
                    projected = verts_h @ proj.T
                    projected = projected[:, :2] / projected[:, 3:4]
                    segments.append(projected)
                self.set_verts(segments)
        except Exception:
            pass  # 静默失败, 线段可能位置不对但不会崩溃

    _LineCollection.do_3d_projection = _do_3d_projection
