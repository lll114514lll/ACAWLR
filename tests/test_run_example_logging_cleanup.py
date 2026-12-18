import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ACAWLR import cli_logging, run_example


@pytest.mark.parametrize('verbose', [False, True])
def test_npz_save_details_are_opt_in_without_changing_artifacts(tmp_path, monkeypatch, capsys, verbose):
    monkeypatch.setattr(cli_logging, 'VERBOSE', verbose)
    coordinates = np.array([10., 20.])
    reference = {'uranium_ref': {'grid': np.ones((2, 2)),
                                'grid_x': coordinates, 'grid_y': coordinates}}
    refined = {1: {'prospect_2d': np.full((2, 2), .8),
                   'grid_x': coordinates, 'grid_y': coordinates}}
    bridge = SimpleNamespace(
        project_prospect_2d=lambda area: (np.full((2, 2), .7), coordinates, coordinates),
        get_area_fingerprint=lambda area: 'test-area-fingerprint',
        bridge_fingerprint='test-bridge-fingerprint',
        prospect_projection_info={1: {'method': 'test-projection'}})
    run_example._save_model_fields_npz(refined, reference, save_dir=str(tmp_path))
    run_example._save_aspnn_projection_npz(bridge, [1], reference, save_dir=str(tmp_path))
    output = capsys.readouterr().out
    assert bool(output) is verbose
    if verbose:
        assert output.count('[NPZ]') == 4
    assert len(list(tmp_path.glob('*.npz'))) == 4
    with np.load(tmp_path / 'refined_model_area1.npz') as saved:
        np.testing.assert_allclose(saved['prospect_2d'], .8)
    with np.load(tmp_path / 'refined_model_area1_aspnn_projection.npz') as saved:
        np.testing.assert_allclose(saved['prospect_2d'], .7)


@pytest.mark.parametrize('verbose', [False, True])
def test_projection_failure_is_visible_even_when_process_details_are_disabled(
        tmp_path, monkeypatch, capsys, verbose):
    monkeypatch.setattr(cli_logging, 'VERBOSE', verbose)

    def failure(area):
        raise RuntimeError('projection audit sentinel')

    run_example._save_aspnn_projection_npz(
        SimpleNamespace(project_prospect_2d=failure), [1], {}, save_dir=str(tmp_path))
    output = capsys.readouterr().out
    assert '[WARN]' in output and 'projection audit sentinel' in output
    assert not list(tmp_path.glob('*.npz'))


def source_tree():
    source = Path(run_example.__file__).read_text(encoding='utf-8-sig')
    return source, ast.parse(source)


def test_warning_and_epoch_lines_are_not_routed_to_verbose():
    source, tree = source_tree()
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'vprint':
            text = ast.get_source_segment(source, call)
            assert '[WARN]' not in text
            assert 'Epoch {epoch' not in text
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    report_calls = [call for call in ast.walk(functions['_print_voxel_result_summary'])
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id in ('print', 'vprint')]
    assert all(call.func.id == 'print' for call in report_calls)


def test_duplicate_banners_and_conservation_verification_are_removed():
    source, tree = source_tree()
    assert '所有图表生成完成' not in source
    assert '矿体分析完成' not in source
    assert '生成厚度图 (四条路径)' not in source
    assert '岩性段模式: {len(df)} 段' not in source
    verification = [call for call in ast.walk(tree) if isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == '_verify_thickness_conservation']
    assert len(verification) == 1


def test_data_load_and_training_keep_compact_contextual_info():
    source, tree = source_tree()
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name, expected in [('load_interval_data', '[INFO] 岩性段加载'),
                           ('run_final_training_and_viz', 'train/validation/test=')]:
        calls = [call for call in ast.walk(functions[name]) if isinstance(call, ast.Call)
                 and isinstance(call.func, ast.Name) and call.func.id == 'print'
                 and expected in ast.get_source_segment(source, call)]
        assert len(calls) == 1


def test_final_report_and_persisted_cache_details_use_correct_output_level():
    source, tree = source_tree()
    report = next(node for node in tree.body if isinstance(node, ast.If)
                  and '__name__' in ast.get_source_segment(source, node.test))
    headline = next(call.lineno for call in ast.walk(report) if isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name) and call.func.id == 'print'
                    and 'Tabular 每矿区训练配置' in ast.get_source_segment(source, call))
    final_calls = [call for call in ast.walk(report) if isinstance(call, ast.Call)
                   and isinstance(call.func, ast.Name) and call.func.id in ('print', 'vprint')
                   and call.lineno >= headline]
    assert final_calls and all(call.func.id == 'print' for call in final_calls)
    persisted_details = [call for call in ast.walk(tree) if isinstance(call, ast.Call)
                         and isinstance(call.func, ast.Name)
                         and call.func.id in ('print', 'vprint')
                         and any(text in ast.get_source_segment(source, call) for text in (
                             '优化器对比结果已缓存', '最佳模型权重 envelope 已保存'))]
    assert len(persisted_details) == 2
    assert all(call.func.id == 'vprint' for call in persisted_details)
