from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_active_paths_do_not_use_dual_beautified_output():
    """Production plotting paths emit one ordinary figure per requested path."""
    active = [
        ROOT / 'run_example.py',
        ROOT / 'voxel_prediction.py',
        ROOT / 'voxel_interp.py',
        *sorted((ROOT / 'visual').glob('*.py')),
    ]
    for path in active:
        if path.name == 'beautified_output.py':
            continue
        source = path.read_text(encoding='utf-8')
        assert 'save_dual_figure' not in source, path
        assert '_beautified' not in source, path
        assert "beautified/" not in source, path


def test_architecture_diagram_keeps_only_ordinary_outputs():
    source = (ROOT / 'visual' / 'architecture_viz.py').read_text(encoding='utf-8')
    assert 'beautify_figure' not in source
    assert 'get_beautified_path' not in source
    assert 'plt.savefig(png_path' in source
    assert 'plt.savefig(svg_path' in source
