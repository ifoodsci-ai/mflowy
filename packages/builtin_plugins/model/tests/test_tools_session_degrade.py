"""modeling_* 会话工具瘦装降级契约（#217 起；#273 包装退役后的形态）。

ImportError 原生即可达用户（CLI 对任何异常打 ``Error: {e}``——MCP 通道已随 #243
退役）：会话工具入口与会话计算动作都不包装缺依赖错误，安装哪个 extra 由词表的
``requires`` 标注说。

- import ``mflowy.model.session`` 不拉重栈（#218 顶层惰性化的行为契约）
- local 下对缺重栈的方法 ``run_hpo``：plan 渲染后的 Builder 编译期 ``NodeUnavailable``
  带原生原因（#261 节点可用性；提交前不做重栈 import 预检）
- 机器面只出可用建模方法（#275 裁定 1，承接 #271）：开局默认候选与观测面 ``face``
  只含当前环境可用的方法；点名不可用方法（开局 / ``select_model``）一律报原生原因
"""

import numpy as np
import pandas as pd
import pytest
from mflowy.model import extras, tools
from mflowy.model import job_provider as jp
from mflowy.model.job_provider.local import LocalJobProvider


def _hide_module(monkeypatch, module: str) -> None:
    """探测缝位替身（``extras._find_spec``）：只换可发现性、不动真导入。"""
    real_find_spec = extras._find_spec

    def _find_spec(name):
        return None if name == module else real_find_spec(name)

    monkeypatch.setattr(extras, "_find_spec", _find_spec)


@pytest.fixture(autouse=True)
def _pin_local_mode(monkeypatch):
    """本文件的降级契约都以 local 执行模式为前提：env 钉住 local（解析序最高位，不受开发机 shell
    env / settings.json 影响），用例后归还 provider 单例。"""
    monkeypatch.setenv("MFLOWY_JOB_PROVIDER", "local")
    jp.set_job_provider(None)
    yield
    jp.set_job_provider(None)


@pytest.fixture
def local_without_xgboost(monkeypatch):
    """执行模式钉 local + ``xgboost`` 不可发现；用例后归还 provider 单例。"""
    _hide_module(monkeypatch, "xgboost")
    jp.set_job_provider(LocalJobProvider())
    yield
    jp.set_job_provider(None)


@pytest.fixture
def sessions_root(tmp_path, monkeypatch):
    """会话与追踪隔离到 tmp_path：任务目录钉住（会话根 = anchor/modeling_sessions）
    + mlflow seam 指向 tmp sqlite。"""
    from mflowy.utils.path import pin_task_dir, reset_task_dir

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/tracking.db")
    token = pin_task_dir(str(tmp_path))
    yield tmp_path
    reset_task_dir(token)


def test_session_warm_path_passthrough():
    """全栈环境暖路径：_session 直返会话实体（#236 ⑨——零改写零包装）。"""
    from mflowy.model.session import ModelingSession

    assert isinstance(tools._session(), ModelingSession)


def test_session_import_pulls_no_method_stack():
    """瘦装面（#218）：import mflowy.model.session 零牵五个内置方法重栈模块（方法清单随
    registry.modeling_methods() 惰性现查 + 降级跳过）——session 顶层惰性化的行为契约，
    子进程干净 sys.modules 实证（全栈环境不因装了重栈而放宽判据）。"""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import mflowy.model.session\n"
        "heavy = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m.startswith('mflowy.model.model.')\n"
        "    and any(f in m for f in ('xgboost', 'lightgbm', 'catboost', 'random_forest', '_mlp', '_neural_network'))\n"
        ")\n"
        "print(','.join(heavy))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"session import 牵入重栈模块：{out.stdout.strip()}"


def _csv_for(sessions_root):
    n = 120
    rng = np.random.default_rng(4)
    x = rng.normal(size=n)
    csv = sessions_root / "reg.csv"
    pd.DataFrame({"x": x, "target": 2.0 * x + 0.1 * rng.normal(size=n)}).to_csv(csv, index=False)
    return csv


def test_run_hpo_in_local_without_method_lib_is_rejected_at_compile_time(sessions_root, monkeypatch):
    """local 下对缺重栈的方法 ``run_hpo`` → plan 渲染后的 Builder 编译期 ``NodeUnavailable``，原因
    原生（``No module named 'xgboost'``）——不是安装提示包装的 RuntimeError；提交前不做重栈
    import 预检（#273）。

    到达路径 = 开局时该方法可用、会话中途依赖不可发现。开局就点名不可用的方法另有拒绝点
    （见下一个用例，#271），走不到 ``run_hpo``。"""
    from mflowy.driver.node import NodeUnavailable

    started = tools.modeling_load_or_start(
        file_path=str(_csv_for(sessions_root)),
        cv_card="cv: 3",
        target="target",
        task="regression",
        metric="mae",
        candidates=[{"method": "XGB", "baseline": True}],
    )
    observation_json = started["observation_json"]
    tools.modeling_apply(observation_json, "select_model", {"method": "XGB"})

    _hide_module(monkeypatch, "xgboost")  # 中途依赖不可发现
    with pytest.raises(NodeUnavailable) as ei:
        tools.modeling_apply(observation_json, "run_hpo", {"n_trials": 1})
    assert set(ei.value.unavailable) == {"model__XGB"}
    reason = ei.value.unavailable["model__XGB"]
    assert isinstance(reason, ModuleNotFoundError)
    assert str(reason) == "No module named 'xgboost'"


def test_start_refuses_unavailable_candidate_with_native_reason(sessions_root, local_without_xgboost):
    """开局点名当前环境不可用的方法即被拒（#271）：报原生原因，不包装、不开局。"""
    with pytest.raises(ValueError, match=r"XGB.*当前环境不可用.*No module named 'xgboost'"):
        tools.modeling_load_or_start(
            file_path=str(_csv_for(sessions_root)),
            cv_card="cv: 3",
            target="target",
            task="regression",
            metric="mae",
            candidates=[{"method": "XGB", "baseline": True}],
        )
    assert not (sessions_root / "modeling_sessions").exists()  # 拒绝发生在 mint 之前——不留孤儿目录


# ── 机器面只出可用建模方法（#275 裁定 1）────────────────────────────────────


_RF_XGB = [{"method": "RF", "baseline": True}, {"method": "XGB"}]


def _start(sessions_root, **kw):
    """公开面开局（回二联信封）：回归小样本 + cv 3 折，缺省不带 candidates。"""
    kw.setdefault("metric", "mae")
    return tools.modeling_load_or_start(
        file_path=str(_csv_for(sessions_root)),
        cv_card="cv: 3",
        target="target",
        task="regression",
        **kw,
    )


def test_default_candidates_open_only_available_methods(sessions_root, thin_local):
    """开局默认候选 = 当前环境可用的方法：公开面开局回的 ``o.prior.candidates`` 与
    ``registry.modeling_methods()`` 同集——瘦装 + local 模拟下缺库的方法不出现。"""
    from mflowy.model.registry import modeling_methods

    started = _start(sessions_root)
    names = [c["method"] for c in started["observation"]["prior"]["candidates"]]
    assert names == sorted(modeling_methods())
    assert not {"XGB", "LGBM", "CAT"} & set(names)


def test_face_lists_only_currently_available_methods(sessions_root, monkeypatch):
    """``face`` 只含当前环境可用的方法：开局可用的 XGB 中途不可发现 → 观测面只剩 RF
    （条目形状不变）；``o.prior.candidates`` 是冻结协议，不随可用性改写。"""
    observation_json = _start(sessions_root, candidates=_RF_XGB)["observation_json"]
    assert set(tools.modeling_observe(observation_json)["biz"]["face"]) == {"RF", "XGB"}

    _hide_module(monkeypatch, "xgboost")  # 中途依赖不可发现
    o = tools.modeling_observe(observation_json)
    assert set(o["biz"]["face"]) == {"RF"}
    assert set(o["biz"]["face"]["RF"]) == {"dynamic", "static"}
    assert [c["method"] for c in o["prior"]["candidates"]] == ["RF", "XGB"]  # 冻结协议照旧


def test_face_at_opening_lists_only_available_methods(sessions_root, thin_local):
    """瘦装 + local 开局：观测面 ``face`` 只含当前环境可用的方法（#275 验收①——face 不含
    XGB），与默认候选同集。"""
    from mflowy.model.registry import modeling_methods

    face = tools.modeling_observe(_start(sessions_root)["observation_json"])["biz"]["face"]
    assert set(face) == set(modeling_methods())
    assert not {"XGB", "LGBM", "CAT"} & set(face)


def test_select_model_refuses_unavailable_candidate_with_native_reason(sessions_root, monkeypatch):
    """点名卡内已声明、但当前不可用的方法：报原生原因（与开局准入同口径），不放行到
    计算动作、也不误报「未在卡 candidates 声明」；拒绝零副作用（光标不动、不吃步）。"""
    observation_json = _start(sessions_root, candidates=_RF_XGB)["observation_json"]
    _hide_module(monkeypatch, "xgboost")  # 中途依赖不可发现

    with pytest.raises(ValueError, match=r"候选 'XGB' 当前环境不可用：No module named 'xgboost'") as rejected:
        tools.modeling_apply(observation_json, "select_model", {"method": "XGB"})
    assert "可用候选：['RF']" in str(rejected.value)
    o = tools.modeling_observe(observation_json)
    assert o["biz"]["cursor"]["m"] is None and o["validation"]["steps"] == 0
