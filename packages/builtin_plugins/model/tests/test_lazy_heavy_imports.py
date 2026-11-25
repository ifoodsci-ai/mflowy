"""重栈惰性导入契约（#270）：瘦装下 MLP 与 SHAP 链的模块可导入、entry point 可加载。

瘦装（裸装聚合包 / 纯远程形态）不装 model 包 [local] 重栈。节点模块若在模块级 import
重栈，``ep.load()`` 在装饰器执行之前就 ImportError——可用性回调（#261）没有机会运行，
词表条目只剩「读不到条目」的降级形状。契约：模块级零重栈导入，装饰与注册照常完成。

瘦装模拟 = 子进程 + ``sys.meta_path`` 拦截器（命中 [local] 的 import 名即抛原生
``ModuleNotFoundError``——import 与 ``find_spec`` 同走 meta_path）。不用
``sys.modules[name] = None``：scipy 的 ``_issubclass_fast`` 以 ``sys.modules[modname]``
取模块、只守 ``KeyError``，``None`` 条目会让 scipy.stats / sklearn / seaborn 的首次
导入炸 ``AttributeError``；真瘦装里重栈根本不在 ``sys.modules``。
"""

import json
import subprocess
import sys
import textwrap

import pytest

# model 包 [local] extra 的 import 名全集（真源 = 域包 pyproject 的 optional-dependencies.local）
LOCAL_STACK = ("catboost", "lightgbm", "pytorch_lightning", "shap", "torch", "xgboost")

# entry point 名（目录声明形态 namespace.node）→ 瘦装下必须可加载的节点模块
LAZY_ENTRY_POINTS = {
    "model.MLP",
    "plot.sample_waterfall",
    "plot.shap_dependence",
    "plot.shap_summary",
    "shap.explanation",
    "shap.load",
}

# 瘦装下必须可导入的契约模块（不经 entry point：中间件 / 同族模块运行期直接 import 它）
LAZY_MODULES = {"mflowy.model.plot.model_interpretability.shap.contract"}

_THIN_PROBE = textwrap.dedent(
    """\
    import importlib
    import json
    import sys
    import traceback
    from importlib.metadata import entry_points

    config = json.loads(sys.argv[1])


    class NotInstalled:
        # meta_path 拦截器：命中名抛原生 ModuleNotFoundError——复现「没装」
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] in config["local_stack"]:
                raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
            return None


    sys.meta_path.insert(0, NotInstalled())

    # 拦截自证：拦截器失灵则下方的「加载成功」是空过
    for name in config["local_stack"]:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            pass
        else:
            raise AssertionError(f"拦截器失灵：{name} 仍可导入")


    def probe(fn, *args):
        try:
            fn(*args)
        except Exception as e:
            frames = [f for f in traceback.extract_tb(e.__traceback__) if "/packages/" in f.filename]
            where = f"{frames[-1].filename.split('/packages/')[-1]}:{frames[-1].lineno}" if frames else "?"
            return f"{type(e).__name__}: {e} @ {where}"
        return "ok"


    catalog = {ep.name: ep for ep in entry_points(group="mflowy.builtin_plugins")}
    report = {
        "entry_points": {name: probe(catalog[name].load) for name in config["entry_points"]},
        "modules": {name: probe(importlib.import_module, name) for name in config["modules"]},
    }
    print(json.dumps(report, ensure_ascii=False))
    """
)


@pytest.fixture(scope="module")
def thin_report() -> dict[str, dict[str, str]]:
    """瘦装模拟子进程的报告（module 级跑一次）：
    ``{"entry_points": {名: "ok" | 失败摘要}, "modules": {模块: "ok" | 失败摘要}}``。"""
    payload = json.dumps(
        {"local_stack": LOCAL_STACK, "entry_points": sorted(LAZY_ENTRY_POINTS), "modules": sorted(LAZY_MODULES)}
    )
    proc = subprocess.run([sys.executable, "-c", _THIN_PROBE, payload], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"瘦装模拟子进程异常退出 rc={proc.returncode}\n{proc.stderr[-3000:]}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("name", sorted(LAZY_ENTRY_POINTS))
def test_entry_point_loads_in_thin_install(thin_report, name):
    """瘦装下 entry point 可加载：装饰与注册照常完成（可用性交回调声明，不靠 import 失败降级）。"""
    assert thin_report["entry_points"][name] == "ok", f"{name} 瘦装下加载失败：{thin_report['entry_points'][name]}"


@pytest.mark.parametrize("module", sorted(LAZY_MODULES))
def test_module_imports_in_thin_install(thin_report, module):
    """瘦装下契约模块可导入：运行期直接 import 它的消费方（中间件 / 同族模块）不因缺重栈断链。"""
    assert thin_report["modules"][module] == "ok", f"{module} 瘦装下导入失败：{thin_report['modules'][module]}"
