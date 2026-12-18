"""
地层模型模块 (ACAWLR)

通过标高 (elevation) 构建钻井在空间中的三维位置，
将岩性段从深度域转换为绝对高程域，支持地层概念的空间建模。

核心功能:
  - 标高 → 绝对 Z 坐标转换 (z_absolute = elevation - depth)
  - 钻井地层柱状构建 (StratigraphicColumn)
  - 矿区空间组织 (StratigraphicModel, MiningAreaManager)
  - 地层可视化数据生成
"""

import numpy as np
import pandas as pd
from collections import defaultdict


class StratigraphicColumn:
    """
    单口钻井的地层柱状 — 从深度域到绝对高程域的空间映射。

    elevation 是钻井孔口的地面标高 (绝对高程)。
    depth_from/depth_to 是从孔口向下的深度。
    absolute_z = elevation - depth (绝对高程)。
    """

    def __init__(self, hole_id, x, y, elevation):
        self.hole_id = hole_id
        self.x = x
        self.y = y
        self.elevation = elevation
        self.segments = []

    def add_segment(self, depth_from, depth_to, lithology, mineralized=0,
                    color=None, grain_size=None, metadata=None):
        if not np.isfinite(depth_from) or not np.isfinite(depth_to):
            raise ValueError('segment depths must be finite')
        if depth_from > depth_to:
            raise ValueError('depth_from must be less than or equal to depth_to')
        seg = {
            'depth_from': depth_from,
            'depth_to': depth_to,
            'z_top': self.elevation - depth_from,
            'z_bottom': self.elevation - depth_to,
            'z_center': self.elevation - (depth_from + depth_to) / 2.0,
            'thickness': depth_to - depth_from,
            'lithology': lithology,
            'mineralized': mineralized,
            'color': color,
            'grain_size': grain_size,
        }
        if metadata:
            seg.update(metadata)
        self.segments.append(seg)

    @property
    def z_range(self):
        if not self.segments:
            return (self.elevation, self.elevation)
        z_bots = [s['z_bottom'] for s in self.segments]
        z_tops = [s['z_top'] for s in self.segments]
        return (min(z_bots), max(z_tops))

    @property
    def total_depth(self):
        if not self.segments:
            return 0.0
        return max(s['depth_to'] for s in self.segments)

    def sample_at_depth(self, depth, depth_interval=5.0):
        for seg in self.segments:
            if seg['depth_from'] <= depth < seg['depth_to']:
                return {
                    'hole_id': self.hole_id,
                    'x': self.x, 'y': self.y,
                    'z': depth,
                    'z_absolute': self.elevation - depth,
                    'elevation': self.elevation,
                    'lithology': seg['lithology'],
                    'color': seg.get('color'),
                    'grain_size': seg.get('grain_size'),
                    'mineralized': seg['mineralized'],
                    'seg_from': seg['depth_from'],
                    'seg_to': seg['depth_to'],
                }
        return None

    def sample_grid(self, depth_interval=5.0):
        samples = []
        d = depth_interval / 2
        while d < self.total_depth:
            s = self.sample_at_depth(d, depth_interval)
            if s is not None:
                samples.append(s)
            d += depth_interval
        return pd.DataFrame(samples) if samples else pd.DataFrame()

    def to_dataframe(self):
        return pd.DataFrame(self.segments)

    def __repr__(self):
        return (f"StratigraphicColumn({self.hole_id}: "
                f"elev={self.elevation:.1f}m, "
                f"{len(self.segments)} segments, "
                f"depth={self.total_depth:.1f}m)")

    def __len__(self):
        return len(self.segments)


class StratigraphicModel:
    """
    矿区地层模型 — 管理所有钻井的地层柱状。

    每个矿区独立维护一个 StratigraphicModel，
    不同矿区之间不构建连续的矿床模型。
    """

    def __init__(self, mining_area=None):
        self.mining_area = mining_area
        self.columns = {}

    def add_drillhole(self, hole_id, x, y, elevation):
        col = StratigraphicColumn(hole_id, x, y, elevation)
        self.columns[hole_id] = col
        return col

    def get_column(self, hole_id):
        return self.columns.get(hole_id)

    @property
    def hole_ids(self):
        return list(self.columns.keys())

    def get_all_spatial_bounds(self):
        if not self.columns:
            return {'x_min': 0, 'x_max': 0, 'y_min': 0, 'y_max': 0,
                    'z_min': 0, 'z_max': 0}
        xs = [c.x for c in self.columns.values()]
        ys = [c.y for c in self.columns.values()]
        populated_columns = [c for c in self.columns.values() if c.segments]
        z_ranges = [c.z_range for c in populated_columns]
        return {
            'x_min': min(xs), 'x_max': max(xs),
            'y_min': min(ys), 'y_max': max(ys),
            'z_min': min(z[0] for z in z_ranges) if z_ranges else 0,
            'z_max': max(z[1] for z in z_ranges) if z_ranges else 0,
        }

    def get_all_samples(self, depth_interval=5.0):
        frames = []
        for col in self.columns.values():
            df = col.sample_grid(depth_interval)
            if not df.empty:
                frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def get_all_segments_df(self):
        rows = []
        for col in self.columns.values():
            for seg in col.segments:
                row = {
                    'hole_id': col.hole_id,
                    'x': col.x, 'y': col.y,
                    'elevation': col.elevation,
                    'depth_from': seg['depth_from'],
                    'depth_to': seg['depth_to'],
                    'z_top': seg['z_top'],
                    'z_bottom': seg['z_bottom'],
                    'z_center': seg['z_center'],
                    'thickness': seg['thickness'],
                    'lithology': seg['lithology'],
                    'mineralized': seg['mineralized'],
                    'color': seg.get('color'),
                    'grain_size': seg.get('grain_size'),
                }
                rows.append(row)
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def __repr__(self):
        area = self.mining_area or "unnamed"
        return (f"StratigraphicModel(area='{area}': "
                f"{len(self.columns)} drillholes)")

    def __len__(self):
        return len(self.columns)


class MiningAreaManager:
    """
    矿区管理器 — 管理多个矿区的地层模型。

    三个矿区各自独立，不构建跨矿区的连续矿床模型。
    """

    def __init__(self, area_names=None):
        self.area_names = list(area_names) if area_names is not None else []
        self.models = {}
        for name in self.area_names:
            self.models[name] = StratigraphicModel(mining_area=name)

    def get_or_create_model(self, area_name):
        if area_name not in self.models:
            self.models[area_name] = StratigraphicModel(mining_area=area_name)
            if area_name not in self.area_names:
                self.area_names.append(area_name)
        return self.models[area_name]

    def build_from_dataframe(self, df, hole_id_col='hole_id',
                              x_col='x', y_col='y',
                              elevation_col='elevation',
                              mining_area_col='mining_area',
                              depth_from_col='depth_from',
                              depth_to_col='depth_to',
                              lithology_col='rock_type',
                              mineralized_col='mineralized',
                              color_col='color',
                              grain_size_col='grain_size'):
        grouping_columns = [mining_area_col, hole_id_col]
        if df[grouping_columns].isna().any().any():
            raise ValueError('mining area and hole identifiers must be non-null')
        grouped = df.groupby(grouping_columns, dropna=False)
        for (area_name, hole_id), group in grouped:
            model = self.get_or_create_model(area_name)
            first = group.iloc[0]
            col = model.add_drillhole(
                hole_id,
                first[x_col],
                first[y_col],
                first[elevation_col]
            )
            for _, row in group.iterrows():
                col.add_segment(
                    depth_from=row[depth_from_col],
                    depth_to=row[depth_to_col],
                    lithology=row.get(lithology_col, ''),
                    mineralized=row.get(mineralized_col, 0),
                    color=row.get(color_col),
                    grain_size=row.get(grain_size_col),
                )
        return self

    def get_model(self, area_name):
        return self.models.get(area_name)

    def __repr__(self):
        return (f"MiningAreaManager({len(self.models)} areas: "
                f"{self.area_names})")

    def __iter__(self):
        return iter(self.models.items())
