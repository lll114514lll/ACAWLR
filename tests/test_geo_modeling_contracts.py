"""``ACAWLR.geo_modeling`` 的契约测试。

全部用合成数据：不读真实钻孔工作簿，也不依赖某采区是否已有体素产物。
涉及 GemPy 本身的用例在缺依赖时跳过，其余用例只依赖 numpy/scipy。
"""

import numpy as np
import pandas as pd
import pytest

from ACAWLR.geo_modeling import config
from ACAWLR.geo_modeling.compare import (
    binary_metrics,
    confusion_counts,
    interval_hit_rate,
    volume_summary,
)
from ACAWLR.geo_modeling.detection import detect_data_sources
from ACAWLR.geo_modeling.extent import (
    decimate_surface_points,
    plan_local_extent,
    rasterize_local_result,
    select_sample_points,
)
from ACAWLR.geo_modeling.orientations import (
    fit_global_orientation,
    resolve_orientation,
)
from ACAWLR.geo_modeling.schema import InterfacePair, SupportPolicy
from ACAWLR.geo_modeling.sources_lithology import load_lithology_indicator_pairs
from ACAWLR.geo_modeling.sources_voxel import extract_component_interfaces
from ACAWLR.geo_modeling.support import assess_support
from ACAWLR.geo_modeling.voxel_grid import (
    VoxelArtifactMissing,
    build_fallback_voxel_meta,
    load_area_voxel_meta,
    nearest_voxel_index,
)

# ---------------------------------------------------------------- 合成网格


def _meta(shape=(8, 6, 5), spacing=(50.0, 50.0, 5.0), origin=(0.0, 0.0, -10.0)):
    nz, ny, nx = shape
    dx, dy, dz = spacing
    ox, oy, oz = origin
    return {
        "shape": shape,
        "spacing": np.array(spacing),
        "origin": np.array(origin),
        "x_coords": ox + dx * (np.arange(nx) + 0.5),
        "y_coords": oy + dy * (np.arange(ny) + 0.5),
        "z_coords": oz + dz * (np.arange(nz) + 0.5),
    }


def _pair(n=9, kind="observed_orebody", top_z=100.0, thickness=10.0):
    rng = np.random.default_rng(0)
    x = rng.uniform(100.0, 900.0, n)
    y = rng.uniform(100.0, 900.0, n)
    top = np.column_stack([x, y, np.full(n, top_z)])
    bottom = np.column_stack([x, y, np.full(n, top_z - thickness)])
    return InterfacePair(kind, "A1:O1", "synthetic", top, bottom)


# ---------------------------------------------------------------- 支撑度


def test_duplicate_xy_does_not_inflate_support():
    """同一孔的顶界点与底界点同 XY 堆叠，只增加垂向信息，不该算作横向支撑。"""
    x = np.array([0.0, 100.0, 200.0])
    y = np.array([0.0, 0.0, 0.0])
    stacked = np.vstack([np.column_stack([x, y]), np.column_stack([x, y])])
    assert len(stacked) == 6
    # 6 个点但只有 3 个不同 XY -> 达不到默认的 4 点门限。
    assert assess_support(stacked).status == "unsupported"
    assert "insufficient_points" in assess_support(stacked).failure_reasons


def test_collinear_and_degenerate_points_fail_closed():
    collinear = np.column_stack([np.full(6, 10.0), np.linspace(0.0, 500.0, 6)])
    assessment = assess_support(collinear)
    assert assessment.status == "unsupported"
    assert "collinear_or_duplicate_xy" in assessment.failure_reasons

    assert assess_support(np.empty((0, 2))).status == "unsupported"


def test_support_thresholds_are_overridable():
    xy = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
    strict = SupportPolicy(min_points=4)
    lenient = SupportPolicy(min_points=3)
    assert assess_support(xy, policy=strict).status == "unsupported"
    assert assess_support(xy, policy=lenient).status in ("supported", "minimal_support")


# ---------------------------------------------------------------- 数据对象


def test_interface_pair_orders_interfaces_and_shares_thickness():
    swapped = InterfacePair(
        "k", "A1:O1", "d",
        np.array([[0.0, 0.0, 10.0], [1.0, 1.0, 20.0]]),
        np.array([[0.0, 0.0, 60.0], [1.0, 1.0, 70.0]]),
    )
    # 传入时顶底颠倒，构造后必须自行纠正：顶界在上。
    assert np.all(swapped.top_xyz[:, 2] > swapped.bottom_xyz[:, 2])
    assert swapped.thickness_stats()["thickness_mean_m"] == pytest.approx(50.0)
    assert swapped.n_points == 2
    assert swapped.series_name.startswith("seq_")


# ---------------------------------------------------------------- extent / 采样


def test_local_extent_adds_margins():
    pair = _pair()
    plan = plan_local_extent(pair.top_xyz, pair.bottom_xyz)
    bbox_min, bbox_max = pair.bbox()
    extent = plan["extent"]
    assert extent[0] < bbox_min[0] and extent[1] > bbox_max[0]
    assert extent[4] < bbox_min[2] and extent[5] > bbox_max[2]
    assert plan["xy_margin_m"] >= config.MIN_XY_MARGIN_M


def test_z_is_never_decimated_even_under_a_tight_budget():
    """薄矿体靠 z 分辨率识别；预算再紧也只能抽稀 XY。"""
    meta = _meta(shape=(40, 40, 40), spacing=(10.0, 10.0, 2.0))
    extent = [-100.0, 900.0, -100.0, 900.0, -100.0, 300.0]
    _, index, stats = select_sample_points(meta, extent, max_points=500)
    assert stats["decimated"] == 1.0
    assert stats["stride_xy"] > 1
    # 每个被采样的 XY 列都拿到了完整的 z 序列（index 列序为 iz, iy, ix）。
    assert stats["nz"] == 40
    _, counts = np.unique(index[:, 1:], axis=0, return_counts=True)
    assert set(counts.tolist()) == {40}
    assert int(index[:, 0].max()) - int(index[:, 0].min()) + 1 == 40


def test_required_xy_columns_are_always_sampled():
    """支撑点所在列必须完整包含，否则孔位处的模型验证无从谈起。"""
    meta = _meta(shape=(20, 20, 20), spacing=(50.0, 50.0, 5.0))
    extent = [-200.0, 1200.0, -200.0, 1200.0, -200.0, 400.0]
    required = np.array([[1234.0, 2345.0]])
    _, index, stats = select_sample_points(
        meta, extent, max_points=50, required_xy=required)

    want_ix = int(nearest_voxel_index(meta["x_coords"], required[:, 0])[0])
    want_iy = int(nearest_voxel_index(meta["y_coords"], required[:, 1])[0])
    columns = set(map(tuple, index[:, :2].tolist()))
    assert (want_iy, want_ix) in columns
    assert stats["n_required_columns"] == 1


def test_decimate_surface_points_is_a_noop_below_the_cap():
    xyz = np.random.default_rng(1).uniform(0.0, 100.0, (20, 3))
    assert decimate_surface_points(xyz, max_points=50).shape == (20, 3)
    assert decimate_surface_points(xyz, max_points=7).shape == (7, 3)


def test_rasterize_writes_only_target_elements():
    meta = _meta()
    xyz, index, _ = select_sample_points(meta, [-100.0, 500.0, -100.0, 500.0, -100.0, 100.0])
    formation_ids = np.where(np.arange(len(xyz)) % 2 == 0, 2, 1)
    out = rasterize_local_result(
        formation_ids, index, shared_shape=meta["shape"],
        target_element_ids={2}, object_code=5)
    assert out.shape == meta["shape"]
    assert set(np.unique(out).tolist()) == {0, 5}
    assert int((out == 5).sum()) == int((formation_ids == 2).sum())


def test_rasterize_accumulates_distinct_objects_without_overwriting():
    meta = _meta()
    # 只覆盖网格的一半，留出未命中区域便于断言。
    xyz, index, _ = select_sample_points(meta, [0.0, 100.0, 0.0, 100.0, -20.0, 40.0])
    ids = np.full(len(xyz), 2)
    accumulated = rasterize_local_result(
        ids, index, shared_shape=meta["shape"], target_element_ids={2}, object_code=1)
    assert 1 in np.unique(accumulated)
    rasterize_local_result(
        ids, index, shared_shape=meta["shape"], target_element_ids={2},
        object_code=2, out=accumulated)
    # 后写的对象覆盖同一批体素，不会与先写的混在一起。
    assert set(np.unique(accumulated).tolist()) == {0, 2}


def test_rasterize_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        rasterize_local_result(
            np.array([1.0, 2.0]), np.zeros((3, 3), dtype=np.int64),
            shared_shape=(2, 2, 2), target_element_ids={1}, object_code=1)


# ---------------------------------------------------------------- 方位


def test_orientation_falls_back_to_regional_then_horizontal():
    pair = _pair()
    assert resolve_orientation(pair)["source"] == "local_pca"
    assert resolve_orientation(pair, fit_global_orientation([pair]))["G_z"] > 0

    degenerate = InterfacePair(
        "k", "A1:O9", "d",
        np.array([[0.0, 0.0, 50.0]]), np.array([[0.0, 0.0, 10.0]]))
    resolved = resolve_orientation(degenerate)
    assert resolved["source"] == "horizontal_default"
    assert (resolved["G_x"], resolved["G_y"], resolved["G_z"]) == (0.0, 0.0, 1.0)


# ---------------------------------------------------------------- 体素源


def test_component_interfaces_split_disjoint_volumes_by_column():
    meta = _meta(shape=(8, 8, 8), spacing=(50.0, 50.0, 10.0))
    volume = np.zeros((8, 8, 8), dtype=np.float32)
    volume[2:5, 2:5, 2:5] = 0.9  # 块 A：跨 9 个 XY 列
    volume[0:2, 0:2, 6:8] = 0.9  # 块 B：远离 A，跨 4 个 XY 列
    pairs, rows = extract_component_interfaces(
        volume, meta, kind="predicted_component", key_prefix="A1:PRED",
        label_prefix="预测矿体", threshold=0.5, min_component_voxels=1)

    assert len(rows) == 2
    assert sorted(row["n_columns"] for row in rows) == [4, 9]
    # 上下界面必须分开：顶界 z 恒 >= 底界 z。
    for pair in pairs:
        assert np.all(pair.top_xyz[:, 2] >= pair.bottom_xyz[:, 2])


def test_diagonally_touching_volumes_stay_one_component():
    """26 邻域下对角相接即连通；这是仓库既有的分量口径，不该被拆开。"""
    meta = _meta(shape=(6, 4, 4), spacing=(50.0, 50.0, 10.0))
    volume = np.zeros((6, 4, 4), dtype=np.float32)
    volume[1:4, 1:3, 1:3] = 0.9
    volume[0:2, 3, 3] = 0.9  # 与上一块在 (1,2,2)-(1,3,3) 处对角相接
    _, rows = extract_component_interfaces(
        volume, meta, kind="predicted_component", key_prefix="A1:PRED",
        label_prefix="预测矿体", threshold=0.5, min_component_voxels=1)
    assert len(rows) == 1
    assert rows[0]["n_voxels"] == 14


def test_component_interfaces_marks_sparse_columns_unsupported():
    meta = _meta(shape=(4, 4, 4), spacing=(50.0, 50.0, 10.0))
    volume = np.zeros((4, 4, 4), dtype=np.float32)
    volume[:, 2, 2] = 0.9  # 只有一个 XY 列 -> 无法定面
    pairs, rows = extract_component_interfaces(
        volume, meta, kind="predicted_component", key_prefix="A1:PRED",
        label_prefix="预测矿体", threshold=0.5, min_component_voxels=1)
    assert len(rows) == 1
    assert rows[0]["status"] == "unsupported"
    assert pairs == []


# ---------------------------------------------------------------- 岩性源


def _lithology_frame():
    rows = []
    for hole, (x, y) in enumerate(((0.0, 0.0), (100.0, 0.0), (0.0, 100.0),
                                   (100.0, 100.0), (50.0, 50.0)), start=1):
        # 每个孔两段砂岩：一段厚、一段薄，用于检验聚合口径。
        rows.append({"hole_id": f"h{hole}", "x": x, "y": y,
                     "depth_from": 0.0, "depth_to": 30.0,
                     "rock_type": "灰色粗砂岩", "mineralized": 0.0, "mining_area": 1,
                     "elevation": 100.0})
        rows.append({"hole_id": f"h{hole}", "x": x, "y": y,
                     "depth_from": 60.0, "depth_to": 70.0,
                     "rock_type": "灰色粗砂岩", "mineralized": 0.0, "mining_area": 1,
                     "elevation": 100.0})
        rows.append({"hole_id": f"h{hole}", "x": x, "y": y,
                     "depth_from": 80.0, "depth_to": 90.0,
                     "rock_type": "灰色泥岩", "mineralized": 0.0, "mining_area": 1,
                     "elevation": 100.0})
    from ACAWLR.data_utils import derive_interval_geometry

    return derive_interval_geometry(pd.DataFrame(rows))


def test_lithology_dominant_run_aggregation_picks_the_thickest_segment():
    frame = _lithology_frame()
    pairs, rows = load_lithology_indicator_pairs(
        frame, aggregation="dominant_run", min_thickness_m=1.0)
    sandstone = [p for p in pairs if p.provenance["lith_group"] == "砂岩类"]
    assert len(sandstone) == 1
    # 最厚的一段是 0~30 m，对应绝对高程 70~100。
    assert sandstone[0].thickness_stats()["thickness_mean_m"] == pytest.approx(30.0)
    assert sandstone[0].n_points == 5
    assert any(row["object_key"].endswith("泥岩类") for row in rows.to_dict("records"))


def test_lithology_envelope_aggregation_spans_all_runs():
    frame = _lithology_frame()
    pairs, _ = load_lithology_indicator_pairs(
        frame, aggregation="envelope", min_thickness_m=1.0)
    sandstone = [p for p in pairs if p.provenance["lith_group"] == "砂岩类"]
    # 包络覆盖 0~70 m 的两段砂岩。
    assert sandstone[0].thickness_stats()["thickness_mean_m"] == pytest.approx(70.0)


def test_lithology_rejects_an_unknown_aggregation():
    with pytest.raises(ValueError):
        load_lithology_indicator_pairs(_lithology_frame(), aggregation="median")


# ---------------------------------------------------------------- 对比指标


def test_binary_metrics_known_confusion():
    predicted = np.array([1, 1, 0, 0, 0])
    truth = np.array([1, 0, 1, 0, 0])
    counts = confusion_counts(predicted, truth)
    assert counts == {"tp": 1, "fp": 1, "fn": 1, "tn": 2, "n_voxels": 5}
    metrics = binary_metrics(predicted, truth)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["iou"] == pytest.approx(1 / 3)
    assert metrics["accuracy"] == pytest.approx(0.6)


def test_binary_metrics_reject_shape_mismatch():
    with pytest.raises(ValueError):
        binary_metrics(np.zeros(3), np.zeros(4))


def test_volume_summary_counts_nonzero_cells():
    meta = _meta(spacing=(2.0, 3.0, 5.0))
    summary = volume_summary(np.array([0, 1, 2, 0]), meta)
    assert summary["n_voxels"] == 2
    assert summary["volume_m3"] == pytest.approx(60.0)


def test_interval_hit_rate_uses_nearest_column_and_one_voxel_tolerance():
    """孔位落不到网格列上、且区间薄于 dz 时，判定必须按量化误差放开。"""
    meta = _meta(shape=(6, 5, 5), spacing=(50.0, 50.0, 10.0), origin=(0.0, 0.0, 0.0))
    volume = np.zeros(meta["shape"], dtype=np.int32)
    # 只在一个体素层上放矿：中心 z = 25。
    volume[2, 2, 2] = 1

    hx, hy = meta["x_coords"][2], meta["y_coords"][2]
    holes = pd.DataFrame([
        {"hole_id_norm": "on", "x": hx + 3.0, "y": hy + 3.0,
         "top_z_m": 27.0, "bottom_z_m": 23.0},
    ])
    rows, summary = interval_hit_rate(volume, meta, holes)
    assert summary["n_hit"] == 1
    assert rows[0]["column_offset_m"] < 10.0

    # 区间整体偏出一格以上 -> 判 miss，而不是被容差掩盖。
    far = pd.DataFrame([
        {"hole_id_norm": "off", "x": hx, "y": hy, "top_z_m": 47.0, "bottom_z_m": 43.0},
    ])
    _, far_summary = interval_hit_rate(volume, meta, far)
    assert far_summary["n_hit"] == 0


def test_nearest_voxel_index_picks_the_closest_center():
    coords = np.array([0.0, 10.0, 20.0, 30.0])
    assert nearest_voxel_index(coords, np.array([24.0])).tolist() == [2]
    assert nearest_voxel_index(coords, np.array([-99.0])).tolist() == [0]
    assert nearest_voxel_index(coords, np.array([99.0])).tolist() == [3]


# ---------------------------------------------------------------- 检测 / 回退


def test_fallback_grid_is_built_without_voxel_artifacts():
    meta = build_fallback_voxel_meta(
        2, (400.0, 600.0),
        plot_bounds={2: {"x_range": (0.0, 1000.0), "y_range": (0.0, 500.0)}},
        voxel_config={2: {"voxel_size_m": (25.0, 25.0, 5.0)}},
    )
    assert meta is not None
    assert meta["shape"] == (40, 20, 40)
    assert meta["spacing"].tolist() == [25.0, 25.0, 5.0]
    # origin 必须是角点，第一个体素中心在 origin + spacing/2。
    assert meta["x_coords"][0] == pytest.approx(meta["origin"][0] + 12.5)


def test_fallback_grid_returns_none_for_unconfigured_area():
    assert build_fallback_voxel_meta(
        99, (0.0, 100.0), plot_bounds={}, voxel_config={}) is None


def test_missing_voxel_artifact_is_reported_not_raised(tmp_path):
    with pytest.raises(VoxelArtifactMissing):
        load_area_voxel_meta(1, root=tmp_path)

    report = detect_data_sources(
        workbook_path=tmp_path / "missing.xlsx",
        volume_root=tmp_path, areas=(1,), read_workbook=False)
    assert report.areas[1]["voxel_available"] is False
    assert report.workbook["exists"] is False
    assert any("尚无体素产物" in note for note in report.notes)


def test_detection_distinguishes_ground_truth_availability(tmp_path):
    """只有推理产物时，真值侧不可用；语义产物才有 target_observed_raw。"""
    area = tmp_path / "area1"
    area.mkdir()
    meta = _meta()
    np.savez(
        area / config.INFERENCE_ARTIFACT,
        origin=meta["origin"], spacing=meta["spacing"],
        x_coords=meta["x_coords"], y_coords=meta["y_coords"],
        z_coords=meta["z_coords"], valid_mask=np.ones(meta["shape"], dtype=bool),
    )
    report = detect_data_sources(
        workbook_path=tmp_path / "missing.xlsx", volume_root=tmp_path,
        areas=(1,), read_workbook=False)
    assert report.areas[1]["voxel_available"] is True
    assert report.areas[1]["has_ground_truth"] is False
    assert report.areas[1]["artifact"] == config.INFERENCE_ARTIFACT


# ---------------------------------------------------------------- GemPy 契约


def test_gempy_element_naming_puts_the_target_body_second():
    """元素名 = 该界面之上的体，所以目标体是 series 里的**第二个**元素。

    这是最容易搞反、且错了不会报错只会默默出错误几何的地方，必须钉死。
    """
    gempy_models = pytest.importorskip("ACAWLR.geo_modeling.gempy_models")
    _ = pytest.importorskip("gempy")

    pair = _pair(n=12, top_z=200.0, thickness=40.0)
    extent = [0.0, 1000.0, 0.0, 1000.0, 50.0, 350.0]
    zc = np.arange(extent[4] + 1, extent[5], 5.0)
    sample_xyz = np.column_stack([
        np.full(zc.size, 500.0), np.full(zc.size, 500.0), zc])
    orientation = resolve_orientation(pair)

    formation_ids, info = gempy_models.build_local_model(
        pair, extent=extent, sample_xyz=sample_xyz, orientation=orientation)

    ids = info["element_ids"]
    assert ids[pair.bottom_element] == 2
    assert ids[pair.top_element] == 1
    assert info["target_element_ids"] == [2]

    ore_z = zc[formation_ids == ids[pair.bottom_element]]
    assert ore_z.size > 0
    # 目标体（矿体）必须落在两个界面之间，而不是落成上覆体或基底。
    assert ore_z.min() >= pair.bottom_xyz[:, 2].min() - 5.0
    assert ore_z.max() <= pair.top_xyz[:, 2].max() + 5.0
    assert np.all(formation_ids[zc < 150.0] == ids["basement"])
    assert np.all(formation_ids[zc > 250.0] == ids[pair.top_element])


def test_gempy_unavailable_raises_actionable_error(monkeypatch):
    import sys

    from ACAWLR.geo_modeling import gempy_models

    # sys.modules 里放 None 会让 `import gempy` 直接抛 ImportError。
    monkeypatch.setitem(sys.modules, "gempy", None)
    with pytest.raises(gempy_models.GemPyUnavailable) as excinfo:
        gempy_models.require_gempy()
    assert "pip install gempy" in str(excinfo.value)
    assert issubclass(gempy_models.GemPyUnavailable, RuntimeError)

# ---------------------------------------------------------------- 成图


def test_voxel_boundary_quads_counts_exposed_faces_exactly():
    """暴露面数必须与体素块严格一致：单个体素 6 面，两个相邻体素 10 面。"""
    from ACAWLR.geo_modeling.figures import voxel_boundary_quads

    meta = _meta(shape=(4, 4, 4), spacing=(50.0, 50.0, 5.0))
    single = np.zeros((4, 4, 4), dtype=bool)
    single[1, 1, 1] = True
    assert voxel_boundary_quads(single, meta).shape == (6, 4, 3)

    pair = np.zeros((4, 4, 4), dtype=bool)
    pair[1, 1, 1:3] = True
    # 两个并排体素：12 个面减掉互相贴合的面，内部接触面各消失 2 个。
    assert voxel_boundary_quads(pair, meta).shape == (10, 4, 3)

    assert voxel_boundary_quads(np.zeros((4, 4, 4), dtype=bool), meta).shape == (0, 4, 3)


def test_voxel_boundary_quads_span_the_voxel_extent():
    from ACAWLR.geo_modeling.figures import voxel_boundary_quads

    meta = _meta(shape=(4, 4, 4), spacing=(50.0, 50.0, 5.0))
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[2, 1, 3] = True
    quads = voxel_boundary_quads(mask, meta)
    pts = quads.reshape(-1, 3)
    assert pts[:, 0].min() == pytest.approx(meta["x_coords"][3] - 25.0)
    assert pts[:, 0].max() == pytest.approx(meta["x_coords"][3] + 25.0)
    assert pts[:, 2].min() == pytest.approx(meta["z_coords"][2] - 2.5)
    assert pts[:, 2].max() == pytest.approx(meta["z_coords"][2] + 2.5)


def test_lithology_groups_get_distinct_colors():
    """合并组名不能靠词根匹配：'砂岩' in '粉砂岩类' 为真，会错染成砂岩色。"""
    from ACAWLR.geo_modeling.figures import lithology_color
    from ACAWLR.geo_modeling.sources_lithology import LITHOLOGY_GROUP_ORDER

    colors = {group: lithology_color(group) for group in LITHOLOGY_GROUP_ORDER}
    assert colors["粉砂岩类"] != colors["砂岩类"]
    assert len(set(colors.values())) == len(colors)
    # 未知组回退到中性灰，而不是抛异常。
    assert lithology_color("未知组") == "#95a5a6"


def test_plot_objects_3d_accepts_a_plain_color_string():
    """单一颜色字符串必须整体当成颜色，否则 colors[0] 会把 '#2a78d6' 拆成 '#'。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ACAWLR.geo_modeling.figures import plot_objects_3d

    meta = _meta(shape=(4, 4, 4), spacing=(50.0, 50.0, 5.0))
    volume = np.zeros((4, 4, 4), dtype=np.int32)
    volume[1, 1, 1] = 1
    volume[2, 2, 2] = 2
    figure = plot_objects_3d(
        volume, meta, object_keys=["A", "B"], object_codes=[1, 2],
        colors="#2a78d6", title="t")
    assert len(figure.axes) == 2
    plt.close(figure)


def test_plot_comparison_shares_one_coordinate_range():
    """并排对照必须共用坐标范围；各面板各自缩放会误导。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ACAWLR.geo_modeling.figures import plot_comparison_3d

    meta = _meta(shape=(8, 8, 8), spacing=(50.0, 50.0, 5.0))
    left = np.zeros((8, 8, 8), dtype=np.int32)
    left[0:2, 0:2, 0:2] = 1
    right = np.zeros((8, 8, 8), dtype=np.int32)
    right[4:8, 4:8, 4:8] = 1
    figure = plot_comparison_3d(
        [{"volume": left, "codes": [1], "color": "#eb6834", "label": "左"},
         {"volume": right, "codes": [1], "color": "#2a78d6", "label": "右"}],
        meta, title="t")
    limits = {tuple(ax.get_xlim()) for ax in figure.axes}
    assert len(limits) == 1
    plt.close(figure)


def test_figures_are_written_to_disk(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ACAWLR.geo_modeling.figures import plot_hole_validation

    rows = [
        {"object_key": "A1:O1", "hole_id": "h1", "top_z_m": 100.0,
         "bottom_z_m": 90.0, "status": "hit"},
        {"object_key": "A1:O1", "hole_id": "h2", "top_z_m": 120.0,
         "bottom_z_m": 110.0, "status": "miss"},
    ]
    target = tmp_path / "validation.png"
    figure = plot_hole_validation(rows, title="t", save_path=target)
    plt.close(figure)
    assert target.is_file() and target.stat().st_size > 0


def test_hole_validation_handles_no_rows(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ACAWLR.geo_modeling.figures import plot_hole_validation

    figure = plot_hole_validation([], title="t")
    plt.close(figure)


# ---------------------------------------------------------------- 连通性注入


def _observed_raster(shape, code_to_key, columns):
    """构造一个"只在孔的单个体素列上打标"的观测栅格，与仓库口径一致。"""
    labels = np.zeros(shape, dtype=np.int32)
    for code, (iy, ix, iz0, iz1) in columns.items():
        labels[iz0:iz1, iy, ix] = code
    return {"labels": labels, "code_to_key": dict(code_to_key),
            "hole_codes": np.zeros(shape, dtype=np.int32)}


def test_connectivity_assigns_component_by_max_overlap():
    from ACAWLR.geo_modeling.connectivity import assign_components_to_orebodies

    meta = _meta(shape=(6, 6, 6), spacing=(50.0, 50.0, 5.0))
    components = np.zeros((6, 6, 6), dtype=np.int32)
    components[1:5, 1:3, 1:3] = 1     # 分量 1
    components[1:5, 4:6, 4:6] = 2     # 分量 2
    observed = _observed_raster(
        (6, 6, 6), {7: "A1:O7", 9: "A1:O9"},
        {7: (1, 1, 2, 4), 9: (5, 5, 2, 3)})   # O9 只压到分量 2 一格

    groups, table = assign_components_to_orebodies(
        components, observed, meta, area_id=1)

    by_component = {int(r.component_id): r for _, r in table.iterrows()}
    assert by_component[1].assigned_orebody_key == "A1:O7"
    assert by_component[2].assigned_orebody_key == "A1:O9"
    assert set(np.unique(groups[components == 1]).tolist()) == {7}
    assert set(np.unique(groups[components == 2]).tolist()) == {9}


def test_connectivity_flags_ties_and_unassigned():
    """归属由极少量重叠决定时必须标出来，不能假装是确定结论。"""
    from ACAWLR.geo_modeling.connectivity import assign_components_to_orebodies

    meta = _meta(shape=(6, 6, 6), spacing=(50.0, 50.0, 5.0))
    components = np.zeros((6, 6, 6), dtype=np.int32)
    components[1:5, 1, 1] = 1     # 只落在两个矿体各一格的交叉处 -> 平局
    components[1:5, 4, 4] = 2     # 完全没被观测覆盖
    observed = _observed_raster(
        (6, 6, 6), {7: "A1:O7", 9: "A1:O9"},
        {7: (1, 1, 1, 3), 9: (1, 1, 3, 5)})

    groups, table = assign_components_to_orebodies(
        components, observed, meta, area_id=1)
    by_component = {int(r.component_id): r for _, r in table.iterrows()}

    assert by_component[1].assignment_confidence == "ambiguous"
    assert by_component[1].overlap_ratio == pytest.approx(1.0)
    assert by_component[2].assignment_confidence == "no_overlap"
    assert by_component[2].assigned_code == 0
    # 未归属的体素保持 0，不会被硬塞给某个矿体。
    assert int(groups[components == 2].sum()) == 0


def test_probability_isosurface_uses_the_raw_field_without_smoothing():
    """等值面直接取自原始概率场：level 是生产阈值，不是渲染参数。"""
    from ACAWLR.geo_modeling.figures import probability_isosurface_mesh

    meta = _meta(shape=(8, 8, 8), spacing=(50.0, 50.0, 5.0))
    probability = np.zeros((8, 8, 8), dtype=np.float32)
    probability[2:6, 2:6, 2:6] = 0.9
    probability[3:5, 3:5, 3:5] = 0.1     # 内部掏空，等值面应出现内壁

    world, faces = probability_isosurface_mesh(probability, meta, level=0.5)
    assert len(faces) > 0
    outer = world.reshape(-1, 3)
    # 等值面应当卡在 0.9 与 0 之间，而不是被任何平滑推出去。
    assert outer[:, 2].min() >= meta["z_coords"][2] - 5.0
    assert outer[:, 2].max() <= meta["z_coords"][5] + 5.0

    empty, _ = probability_isosurface_mesh(
        np.zeros((8, 8, 8), dtype=np.float32), meta, level=0.5)
    assert len(empty) == 0
