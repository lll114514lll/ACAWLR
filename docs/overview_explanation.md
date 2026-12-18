# __init__.py — 包入口总览

## ⚠ 调用状态

**作为包入口，管理所有子模块的导入和导出。**

---

## 模块状态分类

### ✅ 活跃使用（核心流程依赖）：
```python
from .models import ACAWLR_Tabular, ACAWLR_Voxel, make_acawlr
from .networks import (AnisotropicConv3d, SpatialWeightNetwork, GeologicalEncoder3D,
    AnisotropyEstimator, ASPPDecoder, ASPNN, ...)
from .datasets import (TabularProspectDataset, split_data, split_data_stratified,
    load_split_config, apply_split_config)
from .utils import ProspectMetrics, ACAWLR_TabularTrainer, ACAWLR_VoxelTrainer
from .data_pipeline import (build_samples_from_drillholes, feature_engineering,
    build_acawlr_dataset, load_iron_staining_from_excel, compute_iron_distance,
    load_radon_from_excel, compute_radon_distance, load_fault_from_excel,
    compute_fault_distance, encode_redox_color, PROVENANCE_CONFIG, ...)
from .voxel_prediction import (VoxelPredictionPipeline, run_voxel_prediction,
    build_voxel_from_tabular)
from .voxel_interp import (build_voxel_grid, voxel_anisotropic_kde, ...)
from .stratigraphy import (StratigraphicColumn, StratigraphicModel, MiningAreaManager)
```

### ⚠ 部分使用：
```python
from .buffer_analysis import (multi_ring_buffer, idw_interpolate, build_gaspg_grid,
    rasterize_positive_labels)  # idw_interpolate 被引用, 其余未用
```

### ❌ v0.5.0 已废弃（注释中明确标注）：
```python
# ── 栅格要素提取已移除 (v0.5.0) ──
# from .raster_features import (...)  # 已废弃

# ── 断层模块已移除 (v0.5.0) ──
# from .fault_plane import (...)  # 已废弃
```

---

## 版本历史

### v0.5.0 变化：
- 移除: 水系/铁染/氡气/铀接受量栅格提取
- 移除: 断层网络自动识别 (FaultNetwork)
- 新增: 铁染/氡气/断层 Excel 数据导入
- 新增: 氧化还原色编码 (encode_redox_color)
- 新增: 物源方向配置 (PROVENANCE_CONFIG)
- 新增: GeologicalAttentionFusion 方向约束支持
- 降低: 模型复杂度 (base_channels=6, dense_layers=[8,4], n_coefficients=4)

### v0.4.0 变化：
- Deepwise Separable 各向异性卷积
- 结构张量替代特征值分解 (AnisotropyEstimator)
- 3D邻域卷积注意力融合 (GeologicalAttentionFusion)

### v0.3.0 变化：
- 标高感知 (elevation, z_absolute)
- 断层网络 (FaultNetwork, 3D距离)
- 矿区独立管理 (MiningAreaManager)

---

## __all__ 导出列表

共 60+ 个导出项，分为以下类别：
- Models (3): ACAWLR_Tabular, ACAWLR_Voxel, ACAWLR_Hybrid + make_acawlr
- Networks (8): 各网络组件
- Datasets (6): 数据集类 + 拆分函数
- Utils (2): Metrics + Trainer
- Buffer Analysis (4): 缓冲区分析
- Voxel Interp (4): 体素插值
- Voxel Prediction (3): 体素预测管道
- Stratigraphy (3): 地层模型
- Data Pipeline (14): 数据构建函数 + 配置
