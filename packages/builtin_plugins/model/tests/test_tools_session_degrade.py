"""modeling_* 会话工具瘦装降级契约（#217 起；#273 包装退役后的形态）。

ImportError 原生即可达用户（CLI 对任何异常打 ``Error: {e}``——MCP 通道已随 #243
退役）：会话工具入口与会话计算动作都不包装缺依赖错误，安装哪个 extra 由词表的
``requires`` 标注说。

- import ``mflowy.model.session`` 不拉重栈（#218 顶层惰性化的行为契约）
- local 下对缺重栈的族 ``run_hpo``：plan 渲染后的 Builder 编译期 ``NodeUnavailable``
  带原生原因（#261 节点可用性；提交前不做重栈 import 预检）
"""

import importlib
import importlib.util

import numpy as np
import pandas as pd
import pytest
from mflowy.model import job_provider as jp
from mflowy.model import tools
from mflowy.model.job_provider.local import LocalJobProvider


@pytest.fixture
def local_without_xgboost(monkeypatch):
    """执行模式钉 local + ``xgboost`` 不可发现：``find_spec`` 替身只换可发现性、
    不动真导入（节点可用性回调的探测面）；用例后归还 provider 单例。"""
    real_find_spec = importlib.util.find_spec

    def _find_spec(name, package=None):
        return None if name == "xgboost" else real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _find_spec)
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


def test_session_import_pulls_no_family_stack():
    """瘦装面（#218）：import mflowy.model.session 零牵五族重栈模块（方法清单随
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


def test_run_hpo_in_local_without_family_lib_is_rejected_at_compile_time(sessions_root, local_without_xgboost):
    """瘦装 + local（#273）：对缺重栈的族 run_hpo → NodeUnavailable，原因原生
    （``No module named 'xgboost'``）——不是安装提示包装的 RuntimeError；拒绝点 =
    plan 渲染后的 Builder 编译期（#261）。"""
    from mflowy.driver.node import NodeUnavailable

    n = 120
    rng = np.random.default_rng(4)
    x = rng.normal(size=n)
    csv = sessions_root / "reg.csv"
    pd.DataFrame({"x": x, "target": 2.0 * x + 0.1 * rng.normal(size=n)}).to_csv(csv, index=False)

    started = tools.modeling_load_or_start(
        file_path=str(csv),
        cv_card="cv: 3",
        target="target",
        task="regression",
        metric="mae",
        candidates=[{"family": "XGB", "baseline": True}],
    )
    observation_json = started["observation_json"]
    tools.modeling_apply(observation_json, "select_model", {"family": "XGB"})

    with pytest.raises(NodeUnavailable) as ei:
        tools.modeling_apply(observation_json, "run_hpo", {"n_trials": 1})
    assert set(ei.value.unavailable) == {"model__XGB"}
    reason = ei.value.unavailable["model__XGB"]
    assert isinstance(reason, ModuleNotFoundError)
    assert str(reason) == "No module named 'xgboost'"
