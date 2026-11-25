"""CLI 工具测试矩阵的差集审计（系统 e2e 设计 #232 / #263）。

工具清单真源 = 运行期注册表（``mflowy.tools`` 组）。每个工具都要有 ``e2e_mock`` 用例；
本地可跑的工具都要有 ``e2e`` 真跑用例；平台绑定工具的 ``e2e`` 住 remote 模块。新工具
入注册表而无 CLI 用例 → 这里红，矩阵不随工具增长而烂。

用例归属按函数名识别：``test_<tool>_<行为>``（多个工具名同为前缀时取最长者）。扫描走
AST 零导入——只读模块级 ``pytestmark`` 与函数装饰器上的 marker，不执行被扫模块。
"""

import ast
import re
from functools import cache
from importlib.metadata import entry_points
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_CLI_TEST_FILE = re.compile(r"test_[a-z]+_cli_(remote_)?e2e(_mock)?\.py$")
_REMOTE_MODULE = "test_app_cli_remote_e2e.py"


def _is_mark(expr: ast.expr, marker: str) -> bool:
    """``pytest.mark.<marker>``（或对它的调用）识别。"""
    target = expr.func if isinstance(expr, ast.Call) else expr
    return isinstance(target, ast.Attribute) and target.attr == marker and _is_mark_attr(target.value)


def _is_mark_attr(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Attribute) and expr.attr == "mark"


def _module_marks(tree: ast.Module) -> set[str]:
    """模块级 ``pytestmark``（单 mark 或 mark 列表）上的 marker 名。"""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets):
            exprs = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            names.update(e.attr for e in exprs if isinstance(e, ast.Attribute) and _is_mark_attr(e.value))
    return names


@cache
def _registry() -> tuple[str, ...]:
    return tuple(sorted(ep.name for ep in entry_points(group="mflowy.tools")))


def _tool_of(test_name: str) -> str | None:
    hits = [tool for tool in _registry() if test_name.startswith(f"test_{tool}_")]
    return max(hits, key=len) if hits else None


@cache
def _scan(marker: str, *, remote_only: bool = False) -> dict[str, list[str]]:
    """``{tool: [用例…]}``——CLI 测试模块里带指定 marker 的顶层用例（remote_only = 只扫 remote 模块）。"""
    found: dict[str, list[str]] = {}
    for path in sorted((ROOT / "packages").rglob("test_*_cli_*.py")):
        if not _CLI_TEST_FILE.fullmatch(path.name) or remote_only != (path.name == _REMOTE_MODULE):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_marks = _module_marks(tree)
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
                continue
            marked = marker in module_marks or any(_is_mark(d, marker) for d in node.decorator_list)
            if marked and (tool := _tool_of(node.name)) is not None:
                found.setdefault(tool, []).append(f"{path.name}::{node.name}")
    return found


def _platform_bound_tools() -> set[str]:
    """平台绑定工具清单——单源住 remote 模块的 ``PLATFORM_BOUND_TOOLS`` 常量。"""
    path = next((ROOT / "packages").rglob(_REMOTE_MODULE), None)
    assert path is not None, f"remote 模块缺席：{_REMOTE_MODULE}（平台绑定工具的 e2e 真跑用例住此）"
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PLATFORM_BOUND_TOOLS" for t in node.targets
        ):
            return set(ast.literal_eval(node.value))
    raise AssertionError(f"{_REMOTE_MODULE} 缺 PLATFORM_BOUND_TOOLS 常量")


def test_every_registered_tool_has_a_mocked_cli_test():
    missing = [tool for tool in _registry() if tool not in _scan("e2e_mock")]

    assert missing == [], f"缺 e2e_mock 用例的工具: {missing}"


def test_platform_bound_tools_are_registered_tools():
    assert _platform_bound_tools() <= set(_registry())


def test_every_locally_runnable_tool_has_a_real_cli_test():
    remote = _platform_bound_tools()
    real = _scan("e2e")

    missing = [tool for tool in _registry() if tool not in remote and tool not in real]

    assert missing == [], f"缺 e2e 真跑用例的本地可跑工具: {missing}"


def test_every_platform_bound_tool_has_a_remote_real_cli_test():
    missing = sorted(_platform_bound_tools() - set(_scan("e2e", remote_only=True)))

    assert missing == [], f"remote 模块缺 e2e 真跑用例的平台绑定工具: {missing}"
