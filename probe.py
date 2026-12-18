#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""ACAWLR 代码探针：静态体检 / 运行时契约 / 数据特征。

三段相互独立。任一段内部抛异常只记为该段的一条 FAIL，不影响其余段落，
因此探针本身总能跑完并给出报告。

用法::

    python ACAWLR/probe.py                  # 三段全跑
    python ACAWLR/probe.py -s static        # 只跑指定段，可重复
    python ACAWLR/probe.py --json out.json  # 额外落一份机器可读报告
    python ACAWLR/probe.py --strict         # WARN 也计入退出码

退出码：0 = 无 FAIL；1 = 有 FAIL（或 --strict 下有 WARN）；2 = 探针自身出错。
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib
import io
import json
import sys
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
PACKAGE_NAME = PACKAGE_ROOT.name

# worktree 副本 / 清理前备份 / 缓存目录都不算数，扫描时整体跳过
SKIP_DIRS = {
    '.kilo', '_backup_pre_cleanup', '__pycache__', '.git',
    '.mypy_cache', '.ruff_cache', '.pytest_cache',
}

# 探针自身不是被检测对象，否则会自报 TODO、把自己算成 orphan
SELF_PATH = Path(__file__).resolve()

# 编码规范阈值（对应仓库根 CLAUDE.md）
MAX_LINES_SOFT = 1500
SEVERITY_RANK = {'FAIL': 0, 'WARN': 1, 'INFO': 2, 'SKIP': 3}


# --------------------------------------------------------------------------
# 报告收集
# --------------------------------------------------------------------------

@dataclass
class Finding:
    section: str
    code: str
    severity: str
    message: str
    where: str = ''
    detail: str = ''


@dataclass
class Report:
    findings: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    sections_run: list = field(default_factory=list)

    def add(self, section, code, severity, message, where='', detail=''):
        self.findings.append(Finding(section, code, severity, message, where, detail))

    def fail(self, section, code, message, where='', detail=''):
        self.add(section, code, 'FAIL', message, where, detail)

    def warn(self, section, code, message, where='', detail=''):
        self.add(section, code, 'WARN', message, where, detail)

    def info(self, section, code, message, where='', detail=''):
        self.add(section, code, 'INFO', message, where, detail)

    def skip(self, section, code, message, where='', detail=''):
        self.add(section, code, 'SKIP', message, where, detail)

    def counts(self):
        return Counter(f.severity for f in self.findings)


@contextlib.contextmanager
def guard(report, section, code, what):
    """把一段检查的异常收敛成一条 FAIL，避免探针被半路打断。"""
    try:
        yield
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # noqa: BLE001 - 探针必须容错
        report.fail(
            section, code,
            f'{what} 抛出 {type(exc).__name__}: {exc}',
            detail=traceback.format_exc(limit=8),
        )


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def read_text(path):
    """按 utf-8 → utf-8-sig → gbk 顺序解码，返回 (文本, 实际编码)。"""
    data = Path(path).read_bytes()
    for encoding in ('utf-8', 'utf-8-sig', 'gbk'):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode('utf-8', 'replace'), 'utf-8/replace'


def iter_python_files():
    for path in sorted(PACKAGE_ROOT.rglob('*.py')):
        if set(path.parts) & SKIP_DIRS:
            continue
        if path.resolve() == SELF_PATH:
            continue
        yield path


def module_name_of(path):
    """ACAWLR/voxel_prediction_config.py -> ACAWLR.voxel_prediction_config

    包的 __init__.py 返回包名本身：ACAWLR/__init__.py -> ACAWLR
    """
    parts = list(Path(path).resolve().relative_to(REPO_ROOT).with_suffix('').parts)
    if parts and parts[-1] == '__init__':
        parts.pop()
    return '.'.join(parts)


def is_package_init(path):
    return Path(path).name == '__init__.py'


# --------------------------------------------------------------------------
# 第 1 段：静态代码体检
# --------------------------------------------------------------------------

def check_file_hygiene(report, paths, section='static'):
    """行尾 / 缩进 / 行尾空白，对应 CLAUDE.md 第 1、2 条。"""
    crlf, tabs, trailing = [], [], []
    for path in paths:
        raw = path.read_bytes()
        if b'\r\n' in raw:
            crlf.append(rel(path))
        text = raw.decode('utf-8', 'replace')
        saw_tab_indent = False
        saw_trailing = False
        for line in text.split('\n'):
            body = line.rstrip('\r')
            stripped = body.lstrip()
            if stripped and body[:len(body) - len(stripped)].find('\t') >= 0:
                saw_tab_indent = True
            if stripped and body != body.rstrip():
                saw_trailing = True
        if saw_tab_indent:
            tabs.append(rel(path))
        if saw_trailing:
            trailing.append(rel(path))

    if crlf:
        report.warn(section, 'EOL-CRLF', f'{len(crlf)} 个文件是 CRLF 行尾（CLAUDE.md 要求统一 LF）',
                    detail='\n'.join(crlf))
    else:
        report.info(section, 'EOL-CRLF', '所有文件均为 LF 行尾')
    if tabs:
        report.warn(section, 'INDENT-TAB', f'{len(tabs)} 个文件用 Tab 缩进（要求纯空格）',
                    detail='\n'.join(tabs))
    else:
        report.info(section, 'INDENT-TAB', '未发现 Tab 缩进')
    if trailing:
        report.info(section, 'TRAILING-WS', f'{len(trailing)} 个文件存在行尾空白',
                    detail='\n'.join(trailing))
    report.stats['crlf_files'] = crlf
    report.stats['tab_files'] = tabs
    return crlf, tabs, trailing


def _resolve_import(node, current, is_package):
    """把 ast 导入节点解析成绝对模块名，非本包导入返回 None。"""
    parts = current.split('.')
    package = parts if is_package else parts[:-1]
    if node.level:
        keep = len(package) - (node.level - 1)
        if keep <= 0:
            return None
        base = package[:keep]
        if node.module:
            base = base + node.module.split('.')
        return '.'.join(base)
    if node.module:
        return node.module
    return None


def build_import_graph(report, trees, paths):
    """返回 {模块: 本包内依赖集合} 与反向图。"""
    known = set(trees)
    graph = defaultdict(set)
    partners = defaultdict(set)
    by_name = {module_name_of(p): p for p in paths}
    for name, tree in trees.items():
        if tree is None:
            graph[name] = set()
            continue
        is_package = by_name[name].name == '__init__.py'
        deps = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split('.')
                    for i in range(1, len(parts) + 1):
                        candidate = '.'.join(parts[:i])
                        if candidate in known:
                            deps.add(candidate)
            elif isinstance(node, ast.ImportFrom):
                target = _resolve_import(node, name, is_package)
                if target and target in known:
                    deps.add(target)
                # `from pkg.mod import Name` 里 Name 也可能本身是子模块
                if target:
                    for alias in node.names:
                        candidate = f'{target}.{alias.name}'
                        if candidate in known:
                            deps.add(candidate)
        deps.discard(name)
        graph[name] = deps
        for dep in deps:
            partners[dep].add(name)
    return dict(graph), dict(partners)


def find_cycles(graph):
    """Tarjan 强连通分量，只返回成环的分量。"""
    index_of, low, on_stack, stack, result = {}, {}, set(), [], []
    counter = [0]

    def strongconnect(node):
        # 显式栈，避免深包结构下递归爆栈
        work = [(node, iter(sorted(graph.get(node, ()))))]
        index_of[node] = low[node] = counter[0]
        counter[0] += 1
        stack.append(node)
        on_stack.add(node)
        while work:
            current, children = work[-1]
            advanced = False
            for child in children:
                if child not in graph:
                    continue
                if child not in index_of:
                    index_of[child] = low[child] = counter[0]
                    counter[0] += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(graph.get(child, ())))))
                    advanced = True
                    break
                if child in on_stack:
                    low[current] = min(low[current], index_of[child])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[current])
            if low[current] == index_of[current]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == current:
                        break
                if len(component) > 1 or current in graph.get(current, ()):
                    result.append(sorted(component))
    for node in sorted(graph):
        if node not in index_of:
            strongconnect(node)
    return result


def check_lazy_registry(report, trees, section='static'):
    """__init__ 的 _register(...) 注册名必须真的存在于目标模块顶层。"""
    init_name = PACKAGE_NAME
    init_tree = trees.get(init_name)
    if init_tree is None:
        report.skip(section, 'LAZY-REGISTRY', f'未找到 {rel(PACKAGE_ROOT / "__init__.py")}，跳过导出核对')
        return {}
    registry = {}
    for node in ast.walk(init_tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Name) or func.id != '_register':
            continue
        if len(node.args) != 2 or not isinstance(node.args[0], ast.Constant):
            continue
        module_short = node.args[0].value
        names = []
        second = node.args[1]
        if isinstance(second, (ast.List, ast.Tuple)):
            names = [e.value for e in second.elts if isinstance(e, ast.Constant)]
        registry[module_short] = names

    broken, unverified, checked = [], [], 0
    for module_short, names in sorted(registry.items()):
        full = f'{PACKAGE_NAME}.{module_short}'
        tree = trees.get(full)
        if tree is None:
            broken.append(f'{module_short}: 模块不存在')
            continue
        exported = _top_level_names(tree)
        has_star = _has_star_import(tree)
        for name in names:
            checked += 1
            if name in exported:
                continue
            if has_star:
                unverified.append(f'{module_short}.{name}')
            else:
                broken.append(f'{module_short}.{name}')
    if broken:
        report.fail(section, 'LAZY-EXPORT-MISSING',
                    f'{len(broken)} 个懒加载导出名在目标模块中不存在',
                    detail='\n'.join(broken))
    else:
        report.info(section, 'LAZY-EXPORT-MISSING', f'{checked} 个懒加载导出名静态可见')
    if unverified:
        report.info(section, 'LAZY-EXPORT-STAR',
                    f'{len(unverified)} 个导出名经由星号导入转发，静态无法确认（运行时段复核）',
                    detail='\n'.join(unverified))
    report.stats['lazy_registry'] = registry
    return registry


def _top_level_names(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(_assign_names(target))
        elif isinstance(node, ast.AnnAssign):
            names.update(_assign_names(node.target))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != '*':
                    names.add(alias.asname or alias.name.split('.')[0])
        elif isinstance(node, ast.If):
            for inner in node.body + node.orelse:
                if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(inner.name)
                elif isinstance(inner, ast.Assign):
                    for target in inner.targets:
                        names.update(_assign_names(target))
        elif isinstance(node, ast.Try):
            for branch in (node.body, node.orelse, node.finalbody):
                for inner in branch:
                    if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        names.add(inner.name)
        elif isinstance(node, ast.For):
            for inner in node.body:
                if isinstance(inner, (ast.FunctionDef, ast.ClassDef)):
                    names.add(inner.name)
    return names


def _assign_names(target):
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        found = set()
        for element in target.elts:
            found |= _assign_names(element)
        return found
    return set()


def _has_star_import(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == '*' for a in node.names):
            return True
    return False


def check_unused_imports(report, trees, sources, init_modules, section='static'):
    """整文件范围内从未被引用的顶层导入（星号导入与包 __init__ 不参与判断）。"""
    unused = []
    for name, tree in sorted(trees.items()):
        if tree is None or name in init_modules:
            continue
        if _has_star_import(tree):
            continue
        bound = {}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        bound[alias.asname] = node.lineno
                    else:
                        bound[alias.name.split('.')[0]] = node.lineno
            elif isinstance(node, ast.ImportFrom):
                if node.module == '__future__':
                    continue
                for alias in node.names:
                    if alias.name == '*':
                        continue
                    bound[alias.asname or alias.name] = node.lineno
        if not bound:
            continue
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                pass
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                root = node
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name):
                    used.add(root.id)
        text = sources.get(name, '')
        for symbol, lineno in sorted(bound.items(), key=lambda kv: kv[1]):
            if symbol in used:
                continue
            # 字符串注解 / __all__ 里出现也算被使用
            if f"'{symbol}'" in text or f'"{symbol}"' in text:
                continue
            unused.append(f'{name}:{lineno} {symbol}')
    if unused:
        report.info(section, 'UNUSED-IMPORT', f'{len(unused)} 个疑似未使用的导入',
                    detail='\n'.join(unused))
    report.stats['unused_imports'] = len(unused)
    return unused


def check_orphans(report, graph, partners, registry, init_modules, section='static'):
    """既不被任何模块导入、也不出现在懒加载注册表里的模块。"""
    registered = {f'{PACKAGE_NAME}.{short}' for short in registry}
    orphans = []
    for name in sorted(graph):
        if name in init_modules or name in registered:
            continue
        short = name.split('.')[-1]
        if (short.startswith('test_') or '.tests' in name or
                '.docs.' in name or '.standalone.' in name):
            continue
        if name in partners:
            continue
        orphans.append(name)
    if orphans:
        report.info(section, 'ORPHAN-MODULE',
                    f'{len(orphans)} 个模块既未被导入也未被注册（可能是脚本或死代码）',
                    detail='\n'.join(orphans))
    report.stats['orphan_modules'] = orphans
    return orphans


def check_todos(report, sources, section='static'):
    markers = ('TODO', 'FIXME', 'XXX', 'HACK')
    hits = []
    for name, text in sorted(sources.items()):
        for lineno, line in enumerate(text.split('\n'), 1):
            for marker in markers:
                if marker in line:
                    hits.append(f'{name}:{lineno} {line.strip()[:120]}')
                    break
    if hits:
        report.info(section, 'TODO-MARKER', f'{len(hits)} 处 TODO/FIXME/XXX/HACK',
                    detail='\n'.join(hits))
    report.stats['todo_markers'] = len(hits)
    return hits


def check_large_files(report, sources, section='static'):
    big = [(name, text.count('\n') + 1) for name, text in sources.items()
           if text.count('\n') + 1 > MAX_LINES_SOFT]
    big.sort(key=lambda kv: -kv[1])
    if big:
        report.info(section, 'LARGE-FILE',
                    f'{len(big)} 个文件超过 {MAX_LINES_SOFT} 行（CLAUDE.md 有专门编辑策略）',
                    detail='\n'.join(f'{name} {count} 行' for name, count in big))
    report.stats['large_files'] = big
    return big


def section_static(report):
    paths = list(iter_python_files())
    report.stats['py_files'] = len(paths)

    with guard(report, 'static', 'PARSE', '静态解析'):
        sources, trees, encodings = {}, {}, {}
        syntax_errors = []
        for path in paths:
            name = module_name_of(path)
            text, encoding = read_text(path)
            sources[name] = text
            encodings[name] = encoding
            try:
                trees[name] = ast.parse(text, filename=str(path))
            except SyntaxError as exc:
                trees[name] = None
                syntax_errors.append(f'{rel(path)}:{exc.lineno} {exc.msg}')
        if syntax_errors:
            report.fail('static', 'SYNTAX', f'{len(syntax_errors)} 个文件语法错误',
                        detail='\n'.join(syntax_errors))
        else:
            report.info('static', 'SYNTAX', f'{len(paths)} 个文件全部通过 AST 解析')

        odd_encoding = {n: e for n, e in encodings.items() if e not in ('utf-8', 'utf-8-sig')}
        if odd_encoding:
            report.warn('static', 'ENCODING',
                        f'{len(odd_encoding)} 个文件不是 UTF-8 编码',
                        detail='\n'.join(f'{n}: {e}' for n, e in sorted(odd_encoding.items())))

        check_file_hygiene(report, paths)

        init_modules = {module_name_of(p) for p in paths if is_package_init(p)}
        check_todos(report, sources)
        check_large_files(report, sources)

        with guard(report, 'static', 'IMPORT-GRAPH', '构建导入图'):
            graph, partners = build_import_graph(report, trees, paths)
            report.stats['module_count'] = len(graph)
            report.stats['edge_count'] = sum(len(v) for v in graph.values())
            cycles = find_cycles(graph)
            if cycles:
                report.warn('static', 'IMPORT-CYCLE',
                            f'{len(cycles)} 处模块级循环依赖',
                            detail='\n'.join(' <-> '.join(component) for component in cycles))
            else:
                report.info('static', 'IMPORT-CYCLE', '未发现模块级循环依赖')
            report.stats['import_cycles'] = cycles

            with guard(report, 'static', 'LAZY-EXPORT', '核对懒加载注册表'):
                registry = check_lazy_registry(report, trees)
                check_orphans(report, graph, partners, registry, init_modules)

        check_unused_imports(report, trees, sources, init_modules)
        check_todos(report, sources, trees)
        check_large_files(report, sources)


# --------------------------------------------------------------------------
# 第 2、3 段共用的数据装载（只加载一次，失败降级为 SKIP）
# --------------------------------------------------------------------------

CORE_DEPS = ('numpy', 'pandas', 'torch', 'sklearn', 'scipy', 'openpyxl')
OPTIONAL_DEPS = ('matplotlib', 'networkx', 'pyvista', 'gstools', 'h5py', 'docx', 'PIL')

# 按矿区独立孔数契约（(area_id, normalized_hole_id) 复合键），漂移即 FAIL
EXPECTED_AREA_HOLES = {1: 30, 2: 8}

# 体素区间台账契约常量
LEDGER_RULE = 'half_open_interval_voxel_overlap_v1'
THICKNESS_SOURCE = 'all_segments_prediction_safe'
PRIOR_SOURCE = 'per_composite_hole_idw'
PRIOR_NORMALIZATION = 'nonnegative_ratio'
CONSERVATION_TOL = 1e-6
PRIOR_SUM_TOL = 1e-5

# 探针只做冒烟级契约验证，刻意用粗体素换取速度，不代表生产分辨率
PROBE_VOXEL_SIZE = (200.0, 200.0, 35.0)

# 这些词若出现在 geo_features 的通道名里，说明监督量漏进了预测输入
LABEL_CHANNEL_MARKERS = ('mineral', 'target', 'label', 'occupancy')

_CACHE = {}


@contextlib.contextmanager
def suppressed_stdout():
    """被检测模块会打印大量进度日志，探针报告里只保留自己的输出。"""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        yield buffer


def expect(report, section, code, ok, ok_message, bad_message, detail=''):
    if ok:
        report.info(section, code, ok_message)
    else:
        report.fail(section, code, bad_message, detail=detail)
    return ok


def _load_dataset(report, section):
    if 'dataset' in _CACHE:
        return _CACHE['dataset']
    loaded = None
    with guard(report, section, 'LOAD-DATA', '加载钻孔数据集'):
        from ACAWLR.run_example import load_interval_data
        with suppressed_stdout():
            df, features, spatial, target, areas, split = load_interval_data()
        loaded = {
            'df': df,
            'features': list(features),
            'spatial': list(spatial),
            'target': target,
            'areas': list(areas),
            'split': split,
        }
    _CACHE['dataset'] = loaded
    if loaded is None:
        report.skip(section, 'LOAD-DATA', '数据集不可用，所有依赖数据的检查已跳过')
    return loaded


def _build_voxel_bundle(report, section, dataset):
    if dataset is None:
        return None
    if 'voxel' in _CACHE:
        return _CACHE['voxel']
    bundle = None
    with guard(report, section, 'BUILD-VOXEL', '构建体素区间目标'):
        from ACAWLR.voxel_prediction_data import build_voxel_from_intervals
        with suppressed_stdout():
            geo, target_grid, meta = build_voxel_from_intervals(
                dataset['df'], dataset['features'], voxel_size=PROBE_VOXEL_SIZE)
        bundle = {'geo': geo, 'target': target_grid, 'meta': meta}
    _CACHE['voxel'] = bundle
    if bundle is None:
        report.skip(section, 'BUILD-VOXEL', '体素目标不可用，相关契约检查已跳过')
    return bundle


# --------------------------------------------------------------------------
# 第 2 段：运行时契约
# --------------------------------------------------------------------------

def check_dependencies(report, section='runtime'):
    missing_core, missing_optional, versions = [], [], {}
    for name in CORE_DEPS + OPTIONAL_DEPS:
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - 缺依赖是正常结论而非异常
            entry = f'{name}: {type(exc).__name__}: {exc}'
            (missing_core if name in CORE_DEPS else missing_optional).append(entry)
            continue
        versions[name] = str(getattr(module, '__version__', '?'))
    if missing_core:
        report.fail(section, 'DEP-CORE',
                    f'缺少核心依赖: {", ".join(e.split(":")[0] for e in missing_core)}',
                    detail='\n'.join(missing_core))
    else:
        report.info(section, 'DEP-CORE', f'{len(CORE_DEPS)} 个核心依赖齐备')
    if missing_optional:
        report.warn(section, 'DEP-OPTIONAL',
                    f'缺少可选依赖: {", ".join(e.split(":")[0] for e in missing_optional)}',
                    detail='\n'.join(missing_optional))
    else:
        report.info(section, 'DEP-OPTIONAL', f'{len(OPTIONAL_DEPS)} 个可选依赖齐备')
    report.stats['dependency_versions'] = versions


def check_lazy_exports(report, section='runtime'):
    """把 __init__ 的每个懒加载名真的取一遍 —— 星号转发只有运行时才看得出。"""
    import ACAWLR
    names = list(ACAWLR.__all__)
    broken = []
    for name in names:
        try:
            getattr(ACAWLR, name)
        except Exception as exc:  # noqa: BLE001
            broken.append(f'{name}: {type(exc).__name__}: {exc}')
    expect(report, section, 'LAZY-EXPORT-RUNTIME', not broken,
           f'{len(names)} 个懒加载导出全部可解析',
           f'{len(broken)} 个懒加载导出无法解析',
           detail='\n'.join(broken))
    report.stats['lazy_exports'] = len(names)
    report.stats['lazy_exports_broken'] = broken


def check_freeze_api(report, section='runtime'):
    """冻结岩性先验头的 API 存在，且真的把 proportion_head 参数置为不可训练。"""
    from ACAWLR.voxel_prediction_pipeline import VoxelPredictionPipeline
    from ACAWLR.conservation_layer import ThreeLayerConservation, build_conservation_from_holes

    freeze_fn = getattr(VoxelPredictionPipeline, '_freeze_lithology_prior_head', None)
    expect(report, section, 'FREEZE-API', callable(freeze_fn),
           '_freeze_lithology_prior_head 存在',
           'VoxelPredictionPipeline 缺少 _freeze_lithology_prior_head')

    expect(report, section, 'CONSERVATION-FACTORY', callable(build_conservation_from_holes),
           'build_conservation_from_holes 存在',
           'conservation_layer 缺少 build_conservation_from_holes')

    if callable(freeze_fn):
        import torch
        import torch.nn as nn

        class _Probe(nn.Module):
            def __init__(self):
                super().__init__()
                self.proportion_head = nn.Linear(3, 3)

        probe_model = _Probe()
        before = [p.requires_grad for p in probe_model.proportion_head.parameters()]
        with guard(report, section, 'FREEZE-BEHAVIOUR', '验证冻结行为'):
            freeze_fn(probe_model)
            after = [p.requires_grad for p in probe_model.proportion_head.parameters()]
            expect(report, section, 'FREEZE-BEHAVIOUR',
                   any(before) and not any(after),
                   'proportion_head 参数已被置为 requires_grad=False',
                   f'冻结无效: before={before} after={after}')

    # ThreeLayerConservation 必须接受外部注入的冻结先验
    import inspect
    params = inspect.signature(ThreeLayerConservation.__init__).parameters
    expect(report, section, 'PRIOR-INJECTION', 'p_target_grids' in params,
           'ThreeLayerConservation 接受 p_target_grids 注入',
           'ThreeLayerConservation.__init__ 不再接受 p_target_grids')


def check_hole_identity(report, dataset, section='runtime'):
    """按矿区独立孔数 + (area_id, normalized_hole_id) 复合键完整性。"""
    if dataset is None:
        return
    import pandas as pd
    from ACAWLR.hole_ids import normalize_hole_id

    df = dataset['df']
    keys = pd.DataFrame({
        'area': df['mining_area'].astype(int),
        'hole': df['hole_id'].map(normalize_hole_id),
    })
    per_area = {int(a): int(n) for a, n in keys.groupby('area')['hole'].nunique().items()}
    report.stats['area_holes'] = per_area

    drifted = [(area, want, per_area.get(area))
               for area, want in EXPECTED_AREA_HOLES.items() if per_area.get(area) != want]
    expect(report, section, 'HOLE-COUNT', not drifted,
           '按矿区独立孔数符合契约: '
           + ', '.join(f'矿区{a}={per_area.get(a)}' for a in sorted(EXPECTED_AREA_HOLES)),
           '按矿区独立孔数与契约不符',
           detail='\n'.join(f'矿区{a}: 契约={want} 实际={got}' for a, want, got in drifted))

    compound = int(keys.drop_duplicates().shape[0])
    bare = int(keys['hole'].nunique())
    report.stats['holes_compound_key'] = compound
    report.stats['holes_bare_key'] = bare
    if compound > bare:
        collisions = (keys.groupby('hole')['area'].nunique() > 1)
        holes = sorted(collisions[collisions].index.tolist())
        report.warn(section, 'HOLE-COMPOUND-KEY',
                    f'裸孔号会把 {compound - bare} 个独立孔合并，必须用 (area, hole) 复合键',
                    detail='跨矿区重号的裸孔号: ' + ', '.join(holes))
    else:
        report.info(section, 'HOLE-COMPOUND-KEY',
                    f'{compound} 个孔在裸孔号下也无歧义',
                    detail=f'裸孔号去重={bare}, 复合键去重={compound}')


def check_interval_ledger(report, bundle, section='runtime'):
    """半开区间↔体素重叠台账：厚度守恒、单体格点厚度上界、占据比例有界。"""
    if bundle is None:
        return
    import numpy as np

    meta = bundle['meta']
    thickness_eval = meta.get('thickness_eval') or {}
    diagnostics = thickness_eval.get('overlap_diagnostics') or {}

    rule = thickness_eval.get('aggregation_rule')
    expect(report, section, 'LEDGER-RULE', rule == LEDGER_RULE,
           f'聚合规则 = {LEDGER_RULE}',
           f'聚合规则漂移: 期望 {LEDGER_RULE}, 实际 {rule!r}')

    error = diagnostics.get('interval_conservation_max_error_m')
    ok = error is not None and abs(float(error)) <= CONSERVATION_TOL
    expect(report, section, 'LEDGER-CONSERVATION', ok,
           f'区间厚度守恒 (最大误差 {float(error):.3e} m)',
           f'区间厚度不守恒: max_error={error!r}',
           detail=repr(diagnostics))

    source = thickness_eval.get('thickness_source') or meta.get('thickness_source')
    expect(report, section, 'THICKNESS-SOURCE', source == THICKNESS_SOURCE,
           f'厚度通道来源 = {THICKNESS_SOURCE}（非矿化厚度）',
           f'厚度通道来源漂移: 期望 {THICKNESS_SOURCE}, 实际 {source!r}')

    dz = thickness_eval.get('voxel_dz_m')
    overlap = thickness_eval.get('all_segment_overlap_m')
    if dz is not None and overlap is not None:
        arr = np.asarray(overlap, dtype=np.float64)
        peak = float(np.nanmax(arr)) if arr.size else 0.0
        expect(report, section, 'LEDGER-DZ-BOUND', peak <= float(dz) + CONSERVATION_TOL,
               f'单体素重叠厚度峰值 {peak:.3f} m ≤ dz={float(dz):.1f} m（未被重复计入）',
               f'单体素重叠厚度 {peak:.3f} m 超过 dz={float(dz):.1f} m，厚度被重复累加')

    fraction = thickness_eval.get('mineralized_occupancy_fraction')
    if fraction is not None:
        arr = np.asarray(fraction, dtype=np.float64)
        lo = float(np.nanmin(arr)) if arr.size else 0.0
        hi = float(np.nanmax(arr)) if arr.size else 0.0
        expect(report, section, 'OCCUPANCY-BOUND', lo >= -CONSERVATION_TOL and hi <= 1.0 + CONSERVATION_TOL,
               f'矿化占据比例落在 [0,1]（实际 [{lo:.4f}, {hi:.4f}]）',
               f'矿化占据比例越界: [{lo:.4f}, {hi:.4f}]')


def check_geo_feature_isolation(report, bundle, section='runtime'):
    """geo_features 只能装预测安全输入，矿化厚度/标签不得出现在通道名里。"""
    if bundle is None:
        return
    meta = bundle['meta']
    geo = bundle['geo']
    names = list(meta.get('name_to_idx') or {})
    if not names:
        report.skip(section, 'GEO-ISOLATION', 'meta 中没有 name_to_idx，无法核对通道名')
        return
    leaked = [n for n in names
              if any(marker in n.lower() for marker in LABEL_CHANNEL_MARKERS)]
    expect(report, section, 'GEO-ISOLATION', not leaked,
           f'{len(names)} 个体素特征通道中无矿化/标签派生量',
           f'{len(leaked)} 个监督派生量混入 geo_features',
           detail='\n'.join(leaked))
    expect(report, section, 'GEO-CHANNEL-COUNT', int(geo.shape[0]) == len(names),
           f'geo_features 通道数 {geo.shape[0]} 与 name_to_idx 一致',
           f'geo_features 通道数 {geo.shape[0]} 与 name_to_idx({len(names)}) 不一致')
    report.stats['geo_shape'] = list(geo.shape)
    report.stats['geo_channels'] = len(names)


def check_frozen_prior(report, bundle, section='runtime'):
    """冻结的岩性比例先验：来源、归一化方式、跨岩性求和为 1。"""
    if bundle is None:
        return
    import numpy as np

    meta = bundle['meta']
    conservation = meta.get('conservation_meta')
    if not conservation:
        report.skip(section, 'PRIOR-FROZEN', 'meta 中没有 conservation_meta')
        return

    expect(report, section, 'PRIOR-SOURCE',
           conservation.get('p_target_source') == PRIOR_SOURCE,
           f'先验来源 = {PRIOR_SOURCE}',
           f'先验来源漂移: 期望 {PRIOR_SOURCE}, 实际 {conservation.get("p_target_source")!r}')

    expect(report, section, 'PRIOR-NORMALIZATION',
           conservation.get('p_target_normalization') == PRIOR_NORMALIZATION,
           f'先验归一化 = {PRIOR_NORMALIZATION}',
           f'归一化方式漂移: 实际 {conservation.get("p_target_normalization")!r}')

    grids = conservation.get('p_target_grids') or {}
    if not grids:
        report.skip(section, 'PRIOR-SUM', 'conservation_meta 中 p_target_grids 为空')
        return
    stack = np.stack([np.asarray(v, dtype=np.float64) for v in grids.values()])
    total = stack.sum(axis=0)
    valid_mask = conservation.get('p_target_valid_mask')
    if valid_mask is not None:
        mask = np.asarray(valid_mask).astype(bool)
        if mask.shape == total.shape and mask.any():
            total = total[mask]
    deviation = float(np.abs(total - 1.0).max()) if total.size else 0.0
    report.stats['prior_keys'] = sorted(grids)
    expect(report, section, 'PRIOR-SUM', deviation <= PRIOR_SUM_TOL,
           f'先验跨 {len(grids)} 种岩性求和 = 1（最大偏差 {deviation:.3e}）',
           f'先验未归一化: 最大偏差 {deviation:.3e}')


def section_runtime(report):
    with guard(report, 'runtime', 'DEP', '依赖可用性检查'):
        check_dependencies(report)
    with guard(report, 'runtime', 'LAZY-EXPORT', '懒加载导出解析'):
        check_lazy_exports(report)
    with guard(report, 'runtime', 'FREEZE-API', '冻结先验 API 检查'):
        check_freeze_api(report)

    with guard(report, 'runtime', 'DATA-CONTRACTS', '数据相关契约检查'):
        dataset = _load_dataset(report, 'runtime')
        check_hole_identity(report, dataset)
        with guard(report, 'runtime', 'VOXEL-CONTRACTS', '体素契约检查'):
            bundle = _build_voxel_bundle(report, 'runtime', dataset)
            check_interval_ledger(report, bundle)
            check_geo_feature_isolation(report, bundle)
            check_frozen_prior(report, bundle)


# --------------------------------------------------------------------------
# 第 3 段：数据与特征
# --------------------------------------------------------------------------

def _area_summary(df, target_column, section='data'):
    import pandas as pd
    from ACAWLR.hole_ids import normalize_hole_id

    frame = pd.DataFrame({
        'area': df['mining_area'].astype(int),
        'hole': df['hole_id'].map(normalize_hole_id),
        'target': pd.to_numeric(df[target_column], errors='coerce'),
    })
    rows = []
    for area, group in frame.groupby('area'):
        positive = int((group['target'] > 0).sum())
        rows.append({
            'area': int(area),
            'segments': int(len(group)),
            'holes': int(group['hole'].nunique()),
            'positive_segments': positive,
            'positive_rate': round(positive / len(group), 4) if len(group) else 0.0,
            'holes_with_positive': int(group.loc[group['target'] > 0, 'hole'].nunique()),
        })
    return rows


def section_data(report):
    dataset = _load_dataset(report, 'data')
    if dataset is None:
        return
    import numpy as np

    df = dataset['df']
    features = dataset['features']
    target_column = dataset['target']

    report.stats['n_segments'] = int(len(df))
    report.stats['n_features'] = len(features)
    report.stats['feature_columns'] = features
    report.stats['spatial_columns'] = dataset['spatial']
    report.stats['target_column'] = target_column
    report.stats['areas'] = dataset['areas']

    report.info('data', 'DATASET',
                f'{len(df)} 个岩性段 × {len(features)} 个特征; 矿区 {dataset["areas"]}')

    with guard(report, 'data', 'FEATURE-TYPES', '特征类型划分'):
        from ACAWLR.datasets import classify_features
        groups = classify_features(features)
        summary = {k: len(v) for k, v in groups.items() if isinstance(v, (list, tuple))}
        report.stats['feature_types'] = summary
        report.info('data', 'FEATURE-TYPES',
                    '特征构成: ' + ', '.join(f'{k}={v}' for k, v in sorted(summary.items())))

    with guard(report, 'data', 'AREA-SUMMARY', '按矿区统计'):
        rows = _area_summary(df, target_column)
        report.stats['area_summary'] = rows
        for row in rows:
            report.info('data', 'AREA-SUMMARY',
                        f'矿区{row["area"]}: {row["holes"]} 孔 / {row["segments"]} 段 / '
                        f'含矿孔 {row["holes_with_positive"]} / 正样本率 {row["positive_rate"]:.2%}')

    with guard(report, 'data', 'TARGET', '目标分布'):
        target = np.asarray(df[target_column], dtype=np.float64)
        positive = int(np.nansum(target > 0))
        rate = positive / len(target) if len(target) else 0.0
        report.stats['positive_segments'] = positive
        report.stats['positive_rate'] = round(rate, 4)
        report.info('data', 'TARGET',
                    f'正样本 {positive}/{len(target)} = {rate:.2%}')

    with guard(report, 'data', 'SPATIAL-EXTENT', '空间范围'):
        spatial = {}
        for column in dataset['spatial']:
            if column not in df.columns:
                continue
            values = np.asarray(df[column], dtype=np.float64)
            spatial[column] = {
                'min': float(np.nanmin(values)),
                'max': float(np.nanmax(values)),
                'median': float(np.nanmedian(values)),
                'nan': int(np.isnan(values).sum()),
            }
        report.stats['spatial_extent'] = spatial
        for column, stats in spatial.items():
            report.info('data', 'SPATIAL-EXTENT',
                        f'{column}: [{stats["min"]:.1f}, {stats["max"]:.1f}] '
                        f'中位数={stats["median"]:.1f} NaN={stats["nan"]}')

    with guard(report, 'data', 'MISSING', '缺失值检查'):
        missing = {column: int(df[column].isna().sum())
                   for column in df.columns if df[column].isna().any()}
        if missing:
            report.info('data', 'MISSING',
                        f'{len(missing)} 列存在缺失值',
                        detail='\n'.join(f'{k}: {v}' for k, v in sorted(missing.items())))
        else:
            report.info('data', 'MISSING', '无缺失值')
        report.stats['missing_columns'] = missing


def dump_feature_probe(report, path):
    """按 .feature_probe.txt 的既有约定落一份特征清单。"""
    dataset = _CACHE.get('dataset')
    if dataset is None:
        report.skip('data', 'DUMP-FEATURES', '数据集不可用，未写特征清单')
        return
    lines = [
        f'FEATURE_COUNT {len(dataset["features"])}',
        f'FEATURE_COLS {dataset["features"]}',
        f'SPATIAL {dataset["spatial"]} AREAS {dataset["areas"]}',
    ]
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    report.info('data', 'DUMP-FEATURES', f'特征清单已写出: {path}')


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------

SECTIONS = {
    'static': section_static,
    'runtime': section_runtime,
    'data': section_data,
}

# 由浅入深：先看代码本身，再看契约，最后看数据
DEFAULT_ORDER = ('static', 'runtime', 'data')


def main(argv=None):
    # Windows 重定向/pipeline 时 stdout 会退回 GBK(cp936)，中文报告会乱码
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(
        description='ACAWLR 代码探针：静态体检 / 运行时契约 / 数据特征')
    parser.add_argument('-s', '--section', action='append', choices=sorted(SECTIONS),
                        help='只跑指定段，可重复；默认全部')
    parser.add_argument('--json', dest='json_path', help='额外写出 JSON 报告')
    parser.add_argument('--strict', action='store_true', help='WARN 也计入非零退出码')
    parser.add_argument('--dump-features', metavar='PATH',
                        help='按 .feature_probe.txt 的约定写出特征清单')
    parser.add_argument('-v', '--verbose', action='store_true', help='展开每条 finding 的 detail')
    args = parser.parse_args(argv)

    selected = args.section or list(DEFAULT_ORDER)
    report = Report()

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    for name in selected:
        report.sections_run.append(name)
        print(f'=== [{name}] ===', flush=True)
        runner = SECTIONS[name]
        try:
            runner(report)
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001
            report.fail(name, 'SECTION-CRASH', f'整段崩溃 {type(exc).__name__}: {exc}',
                        detail=traceback.format_exc(limit=8))

    if args.dump_features:
        with guard(report, 'data', 'DUMP-FEATURES', '写出特征清单'):
            dump_feature_probe(report, args.dump_features)

    counts = report.counts()
    print()
    print('=== 汇总 ===')
    for section in report.sections_run:
        rows = [f for f in report.findings if f.section == section]
        tally = Counter(f.severity for f in rows)
        print(f'  {section:9s} FAIL={tally["FAIL"]:3d} WARN={tally["WARN"]:3d} '
              f'INFO={tally["INFO"]:3d} SKIP={tally["SKIP"]:3d}')
    print(f'  {"总计":9s} FAIL={counts["FAIL"]:3d} WARN={counts["WARN"]:3d} '
          f'INFO={counts["INFO"]:3d} SKIP={counts["SKIP"]:3d}')

    ordered = sorted(report.findings, key=lambda f: (SEVERITY_RANK[f.severity], f.section, f.code))
    for finding in ordered:
        if finding.severity == 'INFO' and not args.verbose:
            continue
        location = f' [{finding.where}]' if finding.where else ''
        print(f'  {finding.severity:4s} {finding.section}/{finding.code}: '
              f'{finding.message}{location}')
        if args.verbose and finding.detail:
            for line in finding.detail.split('\n'):
                print(f'        {line}')

    if args.json_path:
        payload = {
            'stats': report.stats,
            'sections': report.sections_run,
            'counts': dict(counts),
            'findings': [f.__dict__ for f in report.findings],
        }
        Path(args.json_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding='utf-8')
        print(f'\nJSON 报告已写出: {args.json_path}')

    if counts['FAIL']:
        return 1
    if args.strict and counts['WARN']:
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
