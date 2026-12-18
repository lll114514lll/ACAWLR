#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
体素预测公共兼容门面。

实现按职责拆分到 config/support/data/bridge/pipeline 模块；本文件只
重新导出历史符号，确保既有 ``from ACAWLR.voxel_prediction import ...``
调用和旧模型产物保持兼容。
"""

from .voxel_prediction_config import *
from .voxel_prediction_config import _estimate_voxel_geometry
from .voxel_prediction_support import *
from .voxel_prediction_data import *
from .voxel_prediction_bridge import *
from .voxel_prediction_visualization import *
from .voxel_prediction_pipeline import *

# Keep private helpers importable for the existing test and diagnostic API.
__all__ = [name for name in globals() if not name.startswith('__')]
