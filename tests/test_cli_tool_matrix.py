"""CLI 工具测试矩阵的差集审计（系统 e2e 设计 #232 / #263）。

工具清单真源 = 运行期注册表（``mflowy.tools`` 组，经其唯一消费口——撞名 fail-loud 随之
继承）。每个工具都要有 ``e2e_mock`` 用例（正常路径 + 关键失败路径，至少两条）并住在定义
它的包的测试里；本地可跑的工具都要有 ``e2e`` 真跑用例。平台绑定工具不设 ``e2e`` 真跑——平台侧
只有一条 ``e2e_remote`` 链（``login`` / ``ensure_platform_experiment`` 命令 + ``platform_client``
提交 ``-h/--help`` 镜像冒烟任务），只连开发环境、不连生产（#263 裁定 2026-11-28）。新工具入
注册表而无用例 → 这里红，矩阵不随工具增长而烂。

用例归属按函数名识别：``test_<tool>_<行为>``（多个工具名同为前缀时取最长者）。扫描走
AST 零导入——只读模块级 ``pytestmark`` 与函数装饰器上的 marker，不执行被扫模块。
"""

import ast
import re
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_CLI_TEST_FILE = re.compile(r"test_[a-z]+_cli_e2e(_mock)?\.py$")
# 平台绑定工具（需真实平台才跑得起来）：不设 e2e 真跑，覆盖面 = e2e_mock 的平台替身。清单单源在此
# （唯一消费方）；入清单的工具必须同时出现在注册表里（下面的对账钉）。
_PLATFORM_BOUND = frozenset(
    {"login", "ensure_platform_experiment", "get_platform_job_logs", "download_platform_job_artifacts"}
)
# 平台侧唯一的覆盖 = app 包的 e2e_remote 链：这两个命令先打开发环境，再由 platform_client 提交镜像冒烟任务
_REMOTE_CHAIN = "test_app_cli_e2e_remote.py"
_REMOTE_CHAIN_COMMANDS = ("login", "ensure_platform_experiment")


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
def _defining_tests_dirs() -> dict[str, str]:
    """``{工具名: 定义它的包的 tests 目录}``——两件都取自注册表条目：名字 = entry point 名；
    落位 = 条目值 ``mflowy.<pkg>.…:fn`` 里那个包的 ``tests/``（包结构单源
    ``packages/**/mflowy/<pkg>``——测试随包镜像，AGENTS.md 红线 7）。"""
    from mflowy.app.tools import _tool_entry_points  # mflowy.tools 组唯一消费口

    out = {}
    for ep in _tool_entry_points():
        module = ep.value.partition(":")[0].partition(" ")[0]  # "mflowy.<pkg>.…:fn"（忽略 extras 后缀）
        parts = module.split(".")
        if len(parts) < 2 or parts[0] != "mflowy":
            raise AssertionError(f"注册表条目 {ep.name} 的定义模块应为 mflowy.<pkg>.…，得到 {module!r}（{ep.value!r}）")
        packages = sorted((ROOT / "packages").glob(f"**/mflowy/{parts[1]}"))
        if len(packages) != 1:
            raise AssertionError(
                f"定义包 mflowy.{parts[1]}（工具 {ep.name}）在 packages/ 下应恰有一个，得到 {len(packages)}：{packages}"
            )
        out[ep.name] = f"{packages[0].parents[1].relative_to(ROOT) / 'tests'}/"
    return out


def _tool_of(test_name: str) -> str | None:
    hits = [tool for tool in _defining_tests_dirs() if test_name.startswith(f"test_{tool}_")]
    return max(hits, key=len) if hits else None


@cache
def _scan(marker: str) -> dict[str, list[str]]:
    """``{tool: [用例…]}``——CLI 测试模块里带指定 marker 的顶层用例（``包相对路径::用例名``）。"""
    found: dict[str, list[str]] = {}
    for path in sorted((ROOT / "packages").rglob("test_*_cli_*.py")):
        if not _CLI_TEST_FILE.fullmatch(path.name):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_marks = _module_marks(tree)
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
                continue
            marked = marker in module_marks or any(_is_mark(d, marker) for d in node.decorator_list)
            if marked and (tool := _tool_of(node.name)) is not None:
                found.setdefault(tool, []).append(f"{path.relative_to(ROOT).as_posix()}::{node.name}")
    return found


def test_every_registered_tool_has_a_mocked_cli_test():
    missing = [tool for tool in _defining_tests_dirs() if tool not in _scan("e2e_mock")]

    assert missing == [], f"缺 e2e_mock 用例的工具: {missing}"


def test_every_tool_has_at_least_two_mocked_cases():
    """范围（#263）要求每个工具至少一条正常路径 + 一条关键失败路径；这里只查得到条数下限
    （两条）——成败与否由各用例自己的断言表达，审计不读用例体。只剩一条即红。"""
    thin = {tool: cases for tool, cases in _scan("e2e_mock").items() if len(cases) < 2}

    assert thin == {}, f"e2e_mock 不足两条（正常路径 + 关键失败路径）的工具: {thin}"


def test_every_tool_is_tested_in_its_defining_package():
    """落位（#232 R3）：工具定义在哪个包，两类用例就住哪个包的测试目录。"""
    dirs = _defining_tests_dirs()
    scanned = {tool: list(cases) for tool, cases in _scan("e2e_mock").items()}  # 拷贝：不改 @cache 的返回值
    for tool, cases in _scan("e2e").items():
        scanned.setdefault(tool, []).extend(cases)  # 逐工具拼接——字典合并会丢掉同名键的另一半
    off_package = {
        f"{tool}（应住 {dirs[tool]}）": [case for case in cases if not case.startswith(dirs[tool])]
        for tool, cases in scanned.items()
    }

    assert {tool: cases for tool, cases in off_package.items() if cases} == {}, "用例不住工具定义所在包的测试目录"


def test_platform_bound_tools_are_registered_tools():
    """清单对账：平台绑定清单里的名字必须是注册表里的工具（防手写清单拼错 / 工具改名后清单烂）。"""
    unknown = sorted(_PLATFORM_BOUND - set(_defining_tests_dirs()))

    assert unknown == [], f"平台绑定清单里不是注册工具的名字: {unknown}"


def test_platform_bound_tools_have_no_real_cli_test():
    """remote 工具不测（#263 裁定）：平台绑定工具不得出现 ``e2e`` 真跑用例——平台侧只连开发环境
    跑镜像冒烟，测试面不触平台。"""
    tested = sorted(_PLATFORM_BOUND & set(_scan("e2e")))

    assert tested == [], f"平台绑定工具不设 e2e 真跑（会触达平台）: {tested}"


def test_every_locally_runnable_tool_has_a_real_cli_test():
    real = _scan("e2e")

    missing = [tool for tool in _defining_tests_dirs() if tool not in _PLATFORM_BOUND and tool not in real]
    assert missing == [], f"缺 e2e 真跑用例的本地可跑工具: {missing}"


def test_platform_bound_commands_have_a_remote_chain():
    """e2e_remote 链在场且带 marker：login 与 ensure_platform_experiment 各有以它开头的用例——链被删 /
    改名 / 漏 marker 即红（平台绑定工具没有别的真平台覆盖）。"""
    path = next((ROOT / "packages").rglob(_REMOTE_CHAIN), None)
    assert path is not None, f"e2e_remote 链缺席：{_REMOTE_CHAIN}（平台侧唯一的覆盖，住 app 包）"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tests = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]

    assert "e2e_remote" in _module_marks(tree), "e2e_remote 链的模块级 pytestmark 须带 e2e_remote"
    missing = [tool for tool in _REMOTE_CHAIN_COMMANDS if not any(t.startswith(f"test_{tool}_") for t in tests)]
    assert missing == [], f"e2e_remote 链缺用例的平台绑定命令: {missing}"
