"""依赖声明完整（红线 6）：根测试面直接 import 的第三方包须在根 ``dev`` 组声明。

``make test`` = ``uv run pytest``（缺省组装 dev 组）——根 conftest 与根 tests/ 直 import
的第三方包靠 workspace 成员的传递依赖「恰好装上」即是缺陷：上游哪天收紧依赖，测试面
就地断（#292：根 conftest 直 import mlflow，dev 组未声明）。镜像面纪律：只查根测试面
（conftest.py + tests/）——包内测试的依赖归各域包 pyproject。

可选 import 例外：``try/except ImportError`` 体内的 import 是软依赖（缺了即跳过，如根 conftest
给 CatBoost ``train_dir`` 钉位的 import——瘦装无 catboost 即不钉），不算「靠传递依赖侥幸」。"""

import ast
import pathlib
import re
import sys
import tomllib
from importlib.metadata import packages_distributions

ROOT = pathlib.Path(__file__).parent.parent
_SOFT_GUARDS = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}


def _dist_name(spec: str) -> str:
    """PEP 508 spec → 发行名（去 extras / 版本约束 / marker；名字归一：大小写与 ``_``/``-``）。"""
    return re.split(r"[\[<>=!~; ]", spec.strip(), maxsplit=1)[0].lower().replace("_", "-")


def _dev_group() -> set[str]:
    with open(ROOT / "pyproject.toml", "rb") as f:
        return {_dist_name(spec) for spec in tomllib.load(f)["dependency-groups"]["dev"]}


def _guards_import_error(handler: ast.ExceptHandler) -> bool:
    """except 子句能否接住 ImportError（裸 except 与宽异常也算——宽接不是硬依赖的写法）。"""
    if handler.type is None:
        return True
    caught = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(e, ast.Name) and e.id in _SOFT_GUARDS for e in caught)


def _soft_import_nodes(tree: ast.AST) -> set[ast.AST]:
    """try/except ImportError 体内的 import 节点（可选依赖的惯用形）。"""
    soft: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(_guards_import_error(h) for h in node.handlers):
            soft.update(nested for stmt in node.body for nested in ast.walk(stmt))
    return soft


def _imported_roots(path: pathlib.Path) -> set[str]:
    """文件内全部**硬** import（含函数体内联；不含可选 import）的顶层模块名——pytest 夹具的
    惰性 import 同样是 import。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    soft = _soft_import_nodes(tree)
    roots: set[str] = set()
    for node in ast.walk(tree):
        if node in soft:
            continue
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:  # 相对导入 = 包内
            roots.add(node.module.split(".")[0])
    return roots


def test_optional_imports_are_not_hard_dependencies(tmp_path):
    """规则自身的钉：try/except ImportError 体内的 import 不计入硬 import 面；同文件的裸 import 照计。"""
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import pandas\n"
        "try:\n"
        "    import catboost\n"
        "except ImportError:\n"
        "    catboost = None\n"
        "try:\n"
        "    import shap\n"
        "except ValueError:\n"
        "    shap = None\n",
        encoding="utf-8",
    )
    assert _imported_roots(probe) == {"pandas", "shap"}  # shap 只被 ValueError 接——仍是硬 import


def test_root_test_surface_third_party_imports_are_declared_in_dev_group():
    """根测试面（conftest.py + tests/**）直 import 的第三方顶层模块，其发行名须 ∈ dev 组。
    stdlib / mflowy 自家 / tests/ 内的本地模块不在其列。"""
    declared = _dev_group()
    root_tests = sorted((ROOT / "tests").rglob("*.py"))
    surfaces = [ROOT / "conftest.py", *root_tests]
    local_modules = {p.stem for p in root_tests} | {"tests"}
    import_to_dists = packages_distributions()  # import 名 → 发行名（pillow→PIL 这类错位由此消化）

    offenders: dict[str, list[str]] = {}
    for surface in surfaces:
        for root in _imported_roots(surface):
            if root in sys.stdlib_module_names or root == "mflowy" or root in local_modules:
                continue
            dists = import_to_dists.get(root)
            if not dists:  # 环境里查无发行名的顶层模块（动态注册等）——非声明面能管的，不裁决
                continue
            if not {d.lower().replace("_", "-") for d in dists} & declared:
                offenders.setdefault(f"{root}（发行名 {dists}）", []).append(str(surface.relative_to(ROOT)))
    assert not offenders, (
        "根测试面 import 了 dev 组未声明的第三方包（红线 6：import 即声明，不靠传递依赖侥幸）——"
        f"在 pyproject [dependency-groups] dev 补声明后 uv lock：{offenders}"
    )


def test_mlflow_is_declared_for_root_conftest():
    """#292 回归钉：根 conftest 的 autouse 夹具直 import ``mlflow.tracking.fluent``。"""
    assert "mlflow" in _dev_group()
    assert "mlflow" in _imported_roots(ROOT / "conftest.py")
