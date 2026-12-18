import json
from pathlib import Path
import sys

from ACAWLR import project_probe as probe


def test_static_scan_finds_syntax_and_missing_local_import(tmp_path):
    package = tmp_path/'ACAWLR'
    package.mkdir()
    (package/'__init__.py').write_text('', encoding='utf-8')
    (package/'main.py').write_text('from .missing import run\nimport sys\n', encoding='utf-8')
    (package/'broken.py').write_text('def broken(:', encoding='utf-8')
    (package/'_backup_old').mkdir()
    (package/'_backup_old'/'broken.py').write_text('bad???', encoding='utf-8')
    modules, edges, checks = probe.scan_sources(package)
    assert len(modules) == 3
    assert any(entry['check'] == 'syntax:ACAWLR.broken' and entry['status'] == 'ERROR' for entry in checks)
    assert any('missing local module ACAWLR.missing' in entry['detail'] for entry in checks)
    assert {'source': 'ACAWLR.main', 'target': 'ACAWLR.missing', 'line': 1, 'kind': 'local'} in edges


def test_static_cli_does_not_import_or_mutate_source(tmp_path, monkeypatch):
    package = tmp_path/'ACAWLR'
    package.mkdir()
    source = "raise RuntimeError('must not import')\n"
    (package/'__init__.py').write_text(source, encoding='utf-8')
    monkeypatch.setattr(probe, 'isolated_check', lambda *args: (_ for _ in ()).throw(AssertionError('runtime called')))
    output = tmp_path/'reports'
    assert probe.main(['--root', str(tmp_path), '--output', str(output), '--static-only']) == 0
    report = json.loads((output/'report.json').read_text(encoding='utf-8'))
    assert report['summary']['ERROR'] == 0
    assert (package/'__init__.py').read_text(encoding='utf-8') == source
    assert (output/'checks.csv').exists()
    assert (output/'import_edges.csv').exists()


def test_worker_checks_required_callable():
    assert probe.worker({'kind': 'import', 'module': 'json', 'apis': ['loads']})['callable_apis'] == ['loads']
    try:
        probe.worker({'kind': 'import', 'module': 'json', 'apis': ['missing']})
    except TypeError as exc:
        assert 'missing or not callable' in str(exc)
    else:
        raise AssertionError('missing API not detected')


def test_isolated_module_failure_is_reported_not_raised():
    root = Path(probe.__file__).resolve().parents[1]
    entry = probe.isolated_check('missing', {'kind': 'import', 'module': 'ACAWLR.__nonexistent_probe_module'}, root, 30.)
    assert entry['status'] == 'ERROR'
    assert 'ModuleNotFoundError' in entry['detail']
    assert entry['returncode'] == 1
