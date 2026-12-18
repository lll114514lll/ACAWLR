# ACAWLR 代码文件解释索引

本目录保存 ACAWLR 当前代码的模块说明、调用边界和历史审计资料。当前正式入口和调用关系以源码为准；旧版说明只作为迁移参考，不代表仍存在的文件或生产路径。

## 当前正式调用链

```text
run_example.py
  -> data_utils.read_drillhole_data / redox / interval geometry
  -> voxel_prediction.run_voxel_prediction
       -> build_voxel_from_intervals (正式区间路径)
       -> build_voxel_from_tabular (显式兼容路径)
       -> ASPNN / ACAWLR_VoxelTrainer
       -> raw probability + split metrics + projection
  -> VoxelToTabularBridge / spatial_proximity OOF prior
  -> GeologicalGNNWR / DrillholeGNNWR
  -> visual/* 图件、Shapley、P-V、岩性厚度
  -> export_to_excel.export_from_main
```

### 核心模块

| 模块 | 责任 |
|---|---|
| `run_example.py` | 数据划分、主流程、表格模型、体素模型编排 |
| `data_utils.py` | 钻孔区间读取、几何字段、岩性/颜色/redox 编码 |
| `datasets.py` | 表格、体素、混合数据集及复合钻孔 split |
| `models.py` / `networks.py` | ACAWLR、GeologicalGNNWR、ASPNN 和网络组件 |
| `utils.py` | 损失、训练器、masked loss、checkpoint 和指标 |
| `voxel_prediction.py` | 体素构建、ASPNN 训练、raw 预测、split 评价、投影和精化 |
| `spatial_proximity.py` / `model_comparison.py` | OOF 先验与模型/优化器比较 |
| `conservation_layer.py` / `thickness_conservation.py` | 总厚度、岩性比例和守恒重建 |
| `drillhole_gnnwr.py` | 钻孔级空间模型 |
| `orebody_continuity.py` / `grade_data.py` | 观测矿体关系和条件品位数据 |
| `visual/` | 前景图、深度切片、3D、评价、厚度、Shapley 和输出元数据 |
| `export_to_excel.py` | 预测概率、投影、语义和诊断结果导出 |

## 重要语义边界

- `prospect_volume_raw` 是连续模型概率，优先用于排序、投影和高值体素筛选。
- `prospect_volume` 是二值决策结果，只能作为显式兼容回退或二值展示。
- `target`、`mineralized` 及其派生厚度评价字段不得进入 ASPNN 输入或正式投影调权。
- `target_grid` 只能在显式 `calibration_only=True` 且 `tune_from_target=True` 的实验中用于目标调权。
- `z_axis_mode` 必须区分 `depth_positive_down`、`absolute_elevation`、`negative_depth` 和 `ambiguous_z`；不明确坐标不会套用 160–320 m 深度先验。
- **矿体层状连接命名空间**：Sheet10 对应矿区1、Sheet11 对应矿区2；列名后缀 N 的 `thickness_N/grade_N/z_N` 同属 N 号矿体。`observed_orebody_key=A{area}:O{id}` 是观测身份；模型 `predicted_component_key` 是指定 raw 阈值/邻域下的临时拓扑身份，二者不得直接 join。观测层状网格只表示 ID 约束的解释性上下表面，`model_prediction_continuity=False`。
- `val_meta`、`test_meta` 与对应网格必须成对传递；最终指标优先报告独立测试 split。

## 兼容接口与独立工具

以下符号虽然不一定由 `run_example.py` 直接调用，但仍是公开 API、旧 checkpoint 或动态路径的一部分，不能按表面未使用删除：

- `build_voxel_from_tabular()`、`ASPNN` 兼容别名、`ACAWLR_Hybrid` 和数据集兼容类；
- `visual/shapley_viz.py` 的 legacy Shapley adapter；
- `visual/lithology_mapper.py` 的 legacy dashboard 分支；
- `thickness_mineralization_analysis.py`，由 `plot_thickness_contribution()` 动态委托；
- `visual/beautified_output.py`，作为外部脚本兼容层保留。

根目录的 `draw_*`、`plot_*`、统计和一次性报告脚本属于独立工具，不是主流程依赖。它们应在确认外部手工使用和历史产物迁移后再归档或删除；不能用旧文档中的 import 图替代当前源码依赖分析。

## 文档索引

| 文件 | 状态 |
|---|---|
| `run_example_explanation.md` | 主入口说明 |
| `voxel_prediction_explanation.md` | 体素构建、训练和投影 |
| `datasets_explanation.md` | 数据集与 split |
| `models_explanation.md` / `networks_explanation.md` | 模型和网络 |
| `utils_explanation.md` | 训练器和损失 |
| `visual_*.md` | 可视化模块说明 |
| `ACAWLR_main_code_static_audit_2026-07-14.md` | 历史静态审计，需结合当前源码复核 |
| `ACAWLR_logic_audit_issues.md` | 历史逻辑审计，部分问题已修复 |

## 测试

从 `B:\code\code` 运行：

```bash
python -m pytest -q ACAWLR/tests
```

测试使用合成数据为主；需要真实 Excel 的测试在文件不存在时会跳过。当前仓库没有依赖锁定文件，运行环境应自行确保 `pytest`、`numpy`、`pandas`、`torch` 和 `matplotlib` 可用。
