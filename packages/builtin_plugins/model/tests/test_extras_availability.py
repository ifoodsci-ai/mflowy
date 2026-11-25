"""``check_model_runtime_available``（#261）：节点可用性回调工厂的四个分支。

可用 = 依赖就绪，或执行模式不是 local。判定 provider 优先；原因一律原生，不包装。
"""

from __future__ import annotations

import importlib.util
from typing import cast

import pytest
from mflowy.model import job_provider as jp
from mflowy.model.extras import check_model_runtime_available
from mflowy.model.job_provider.protocol import JobProvider


@pytest.fixture
def local_provider(monkeypatch):
    """执行模式钉在 local（不受 env / settings.json 影响），用例后归还单例。"""
    monkeypatch.setattr(jp, "resolve_provider_spec", lambda: "local")
    jp.set_job_provider(None)
    yield
    jp.set_job_provider(None)


def test_local_provider_with_deps_present_is_available(local_provider, monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())  # 依赖全在
    assert check_model_runtime_available("xgboost", "lightgbm")() is None


def test_local_provider_with_missing_dep_returns_native_error(local_provider, monkeypatch):
    present = {"sklearn"}
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name in present else None)
    reason = check_model_runtime_available("sklearn", "xgboost")()
    assert isinstance(reason, ModuleNotFoundError)
    assert reason.name == "xgboost"
    assert str(reason) == "No module named 'xgboost'"


def test_non_local_provider_is_available_without_probing_deps(monkeypatch):
    """判定 provider 优先：非 local 即可用，不去碰依赖（瘦装 + remote 照常提交）。"""

    class _Custom:
        pass

    jp.set_job_provider(cast("JobProvider", _Custom()))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: pytest.fail("非 local 下不应探测依赖"))
    try:
        assert check_model_runtime_available("xgboost")() is None
    finally:
        jp.set_job_provider(None)


def test_broken_provider_spec_is_returned_as_reason(monkeypatch):
    """provider 解析失败（坏 spec）：依赖齐不齐都不可用，原因 = provider 的原生报错。"""
    monkeypatch.setenv("MFLOWY_JOB_PROVIDER", "no_such_pkg_for_test:Cls")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    jp.set_job_provider(None)
    try:
        reason = check_model_runtime_available("sklearn")()
    finally:
        jp.set_job_provider(None)
    assert isinstance(reason, ValueError)
    assert "PYTHONPATH" in str(reason)
