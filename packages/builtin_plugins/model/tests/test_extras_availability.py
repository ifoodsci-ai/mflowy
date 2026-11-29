"""``check_model_runtime_available``（#261）：节点可用性回调工厂的四个分支。

可用 = 依赖就绪，或执行模式不是 local。判定 provider 优先；原因一律原生，不包装。
"""

from __future__ import annotations

from typing import cast

import pytest
from mflowy.model import extras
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
    monkeypatch.setattr(extras, "_find_spec", lambda name: object())  # 依赖全在
    assert check_model_runtime_available("xgboost", "lightgbm")() is None


def test_local_provider_with_missing_dep_returns_native_error(local_provider, monkeypatch):
    present = {"sklearn"}
    monkeypatch.setattr(extras, "_find_spec", lambda name: object() if name in present else None)
    reason = check_model_runtime_available("sklearn", "xgboost")()
    assert isinstance(reason, ModuleNotFoundError)
    assert reason.name == "xgboost"
    assert str(reason) == "No module named 'xgboost'"


def test_non_local_provider_is_available_without_probing_deps(monkeypatch):
    """判定 provider 优先：非 local 即可用，不去碰依赖（瘦装 + remote 照常提交）。"""

    class _Custom:
        pass

    jp.set_job_provider(cast("JobProvider", _Custom()))
    monkeypatch.setattr(extras, "_find_spec", lambda name: pytest.fail("非 local 下不应探测依赖"))
    try:
        assert check_model_runtime_available("xgboost")() is None
    finally:
        jp.set_job_provider(None)


def test_broken_provider_spec_is_returned_as_reason(monkeypatch):
    """provider 解析失败（坏 spec）：依赖齐不齐都不可用，原因 = provider 的原生报错。"""
    monkeypatch.setenv("MFLOWY_JOB_PROVIDER", "no_such_pkg_for_test:Cls")
    monkeypatch.setattr(extras, "_find_spec", lambda name: object())
    jp.set_job_provider(None)
    try:
        reason = check_model_runtime_available("sklearn")()
    finally:
        jp.set_job_provider(None)
    assert isinstance(reason, ValueError)
    assert "PYTHONPATH" in str(reason)


def _settings_only_home(tmp_path, monkeypatch):
    """每用例独立的 HOME（空 settings 目录）+ 解除 env 钉住——执行模式只可能来自 settings.json。"""
    home = tmp_path / "home"
    (home / ".mflowy").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("MFLOWY_JOB_PROVIDER", raising=False)
    return home / ".mflowy" / "settings.json"


def test_undecidable_execution_mode_is_returned_as_reason(tmp_path, monkeypatch):
    """执行模式判不了（#268：settings.json 在盘但读不了 → CorruptSettingsError）：回调把它作为
    原因返回——节点不可用、词表查询不崩（坏的是配置，不是回调缺陷）。"""
    from mflowy.utils.settings import CorruptSettingsError

    settings_json = _settings_only_home(tmp_path, monkeypatch)
    settings_json.write_text("{bad json", encoding="utf-8")
    jp.set_job_provider(None)
    try:
        reason = check_model_runtime_available("xgboost")()
    finally:
        jp.set_job_provider(None)
    assert isinstance(reason, CorruptSettingsError) and str(settings_json) in str(reason)


def test_empty_home_is_returned_as_reason(monkeypatch):
    """同上，另一条「判不了」：HOME 被设成空串（#268 fail-loud 的裸 RuntimeError）。"""
    monkeypatch.setenv("HOME", "")
    monkeypatch.delenv("MFLOWY_JOB_PROVIDER", raising=False)
    jp.set_job_provider(None)
    try:
        reason = check_model_runtime_available("xgboost")()
    finally:
        jp.set_job_provider(None)
    assert type(reason) is RuntimeError and "HOME" in str(reason)


def test_probe_defect_outside_provider_resolution_propagates(local_provider, monkeypatch):
    """只接「执行模式判不了」两类（provider 解析处的 ValueError / RuntimeError）；依赖探测自身的
    缺陷原样上抛（#261 裁定 2），不冒充「节点不可用」。"""
    boom = TypeError("probe bug")

    def _broken(name):
        raise boom

    monkeypatch.setattr(extras, "_find_spec", _broken)
    with pytest.raises(TypeError) as ei:
        check_model_runtime_available("xgboost")()
    assert ei.value is boom


# ---------- 三个方法节点挂载（XGB / LGBM / CAT——重栈惰性导入的三个方法） ----------


@pytest.mark.parametrize(
    ("method", "module"),
    [("XGB", "xgboost"), ("LGBM", "lightgbm"), ("CAT", "catboost")],
)
def test_tree_method_node_unavailable_in_local_without_lib(local_provider, monkeypatch, method, module):
    """local 下缺库 → 解析出条目且带原生原因（注册不跳过，拒绝归消费方）。"""
    from mflowy.driver.discover import get_node

    assert get_node(f"model__{method}").reason is None  # priming：模块加载与装饰先于替身
    monkeypatch.setattr(extras, "_find_spec", lambda name: object() if name != module else None)
    resolved = get_node(f"model__{method}")
    assert resolved.node.fn.__name__ == method
    assert isinstance(resolved.reason, ModuleNotFoundError)
    assert resolved.reason.name == module


def test_non_local_provider_makes_tree_method_available(monkeypatch):
    """非 local（remote / 自定义 provider）：三个方法照常可用，不去探测依赖。"""
    from mflowy.driver.discover import get_node

    for method in ("XGB", "LGBM", "CAT"):
        assert get_node(f"model__{method}").reason is None  # priming
    jp.set_job_provider(cast("JobProvider", object()))
    monkeypatch.setattr(extras, "_find_spec", lambda name: pytest.fail("非 local 下不应探测依赖"))
    try:
        assert [get_node(f"model__{f}").reason for f in ("XGB", "LGBM", "CAT")] == [None, None, None]
    finally:
        jp.set_job_provider(None)


def test_rf_declares_no_availability_callback(local_provider, monkeypatch):
    """RF 的模块级依赖只有 sklearn（硬依赖）：不声明回调，任何环境下都可用。"""
    from mflowy.driver.discover import get_node

    assert get_node("model__RF").reason is None  # priming
    monkeypatch.setattr(extras, "_find_spec", lambda name: None)
    assert get_node("model__RF").reason is None


# ---------- MLP 与 SHAP 链挂载（#270——模块级零重栈导入后，回调才有机会运行） ----------

_MLP_AND_SHAP_CHAIN = ("model__MLP", "shap__explanation", "shap__load", "plot__sample_waterfall")


@pytest.mark.parametrize(
    ("key", "missing", "first_missing"),
    [
        ("model__MLP", {"torch", "pytorch_lightning"}, "torch"),
        ("model__MLP", {"pytorch_lightning"}, "pytorch_lightning"),
        ("shap__explanation", {"shap"}, "shap"),
        ("shap__load", {"shap"}, "shap"),
        ("plot__sample_waterfall", {"shap"}, "shap"),
    ],
)
def test_mlp_and_shap_chain_unavailable_in_local_without_lib(local_provider, monkeypatch, key, missing, first_missing):
    """local 下缺库 → 解析出条目且带原生原因：原因 = 声明序里先缺的那个（MLP 两件都查）。"""
    from mflowy.driver.discover import get_node

    assert get_node(key).reason is None  # priming：模块加载与装饰先于替身
    monkeypatch.setattr(extras, "_find_spec", lambda name: object() if name not in missing else None)
    resolved = get_node(key)
    assert isinstance(resolved.reason, ModuleNotFoundError)
    assert resolved.reason.name == first_missing
    assert str(resolved.reason) == f"No module named '{first_missing}'"


def test_non_local_provider_makes_mlp_and_shap_chain_available(monkeypatch):
    """非 local（remote / 自定义 provider）：MLP 与 SHAP 链照常可用，不去探测依赖。"""
    from mflowy.driver.discover import get_node

    assert [get_node(k).reason for k in _MLP_AND_SHAP_CHAIN] == [None] * 4  # priming
    jp.set_job_provider(cast("JobProvider", object()))
    monkeypatch.setattr(extras, "_find_spec", lambda name: pytest.fail("非 local 下不应探测依赖"))
    try:
        assert [get_node(k).reason for k in _MLP_AND_SHAP_CHAIN] == [None] * 4
    finally:
        jp.set_job_provider(None)


@pytest.mark.parametrize("key", ["plot__shap_summary", "plot__shap_dependence"])
def test_shap_plot_consumers_declare_no_availability_callback(local_provider, monkeypatch, key):
    """shap_summary / shap_dependence 运行期不调 shap：不声明回调——缺库也恒可用（不 import 就不声明）。"""
    from mflowy.driver.discover import get_node

    monkeypatch.setattr(extras, "_find_spec", lambda name: None)
    assert get_node(key).reason is None
