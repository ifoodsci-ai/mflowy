"""样本量下限告警中间件（design_hint.min_samples 的机器面消费方，#291）：只告警不拒，五个方法节点都绑。

契约面两层：替身单测钉分支逻辑（低于 / 达标 / 无数据面 / 无声明）；真跑用例钉「生产绑定下真能取到行数」——
``train_split`` 是经 ``@edge`` 绑定的参数，只进 ``ctx._upstream_pairs``（按参数名标）、不进 ``by_param``
（独立 CR 抓到：首版读 ``upstream_by_param`` 在真跑里恒空、从不告警，替身单测却全绿）。
"""

import logging
from types import SimpleNamespace

import pandas as pd
from mflowy.driver.config import node_key
from mflowy.driver.discover import get_node
from mflowy.model.middlewares import warn_min_samples
from mflowy.model.registry import modeling_methods, unavailable_methods

_LOGGER = "mflowy.model.middlewares.warn_min_samples"


_DEFAULT_HINT = object()  # 与「显式传 None（节点不带附带说明）」区分


def _ctx(node: str, result=None, *, extra=_DEFAULT_HINT):
    """最小 Context 替身：中间件只读节点附带说明（ctx.node.extra）与 ``train_split`` 边的上游结果。"""
    ups = [SimpleNamespace(result=result)] if result is not None else []
    if extra is _DEFAULT_HINT:
        extra = {"design_hint": {"min_samples": 100}}
    return SimpleNamespace(
        conf=SimpleNamespace(node_key=node),
        node=SimpleNamespace(extra=extra),
        upstreams_by_edge=lambda name: ups if name == "train_split" else [],
    )


def _run(ctx, caplog):
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert warn_min_samples(ctx, lambda _ctx: "ran") == "ran"  # 只告警不拒：下游照常执行
    return [r.message for r in caplog.records]


def test_warns_when_rows_below_declared_minimum(caplog):
    messages = _run(_ctx("model__MLP", SimpleNamespace(n_rows=60)), caplog)  # 声明 min_samples=100
    assert len(messages) == 1
    assert "60" in messages[0] and "model__MLP" in messages[0] and "100" in messages[0]


def test_silent_when_rows_meet_minimum(caplog):
    assert _run(_ctx("model__MLP", SimpleNamespace(n_rows=500)), caplog) == []


def test_materialized_split_counts_frames_before_build_time_spec(caplog):
    """物化划分（TrainSplit）：以实际帧长为准，构建期的 spec.n_rows 只是回退——cv.load 引用到更小的数据时
    构建期计数是陈旧的。"""
    split = SimpleNamespace(
        spec=SimpleNamespace(n_rows=999), X_train=pd.DataFrame({"a": range(20)}), X_test=pd.DataFrame({"a": range(7)})
    )
    messages = _run(_ctx("model__CAT", split, extra={"design_hint": {"min_samples": 30}}), caplog)
    assert len(messages) == 1 and "27" in messages[0]


def test_node_without_design_hint_is_silent(caplog):
    assert _run(_ctx("model__loader", SimpleNamespace(n_rows=1), extra=None), caplog) == []


def test_no_train_split_upstream_is_silent(caplog):
    assert _run(_ctx("model__MLP"), caplog) == []


def test_every_declared_method_node_binds_the_middleware():
    """声明了 design_hint 的每个 model 节点都绑了告警中间件——新方法漏绑即红。审计面含当前环境不可用的方法
    （瘦装下 XGB / LGBM / CAT / MLP 不在可用清单里，漏绑照样要抓）。"""
    declared = sorted(set(modeling_methods()) | set(unavailable_methods()))
    assert "RF" in declared, "内置方法清单异常"
    missing = [m for m in declared if warn_min_samples not in get_node(node_key("model", m)).node.middlewares]
    assert missing == [], f"这些方法节点没绑 warn_min_samples：{missing}"


def test_warns_in_a_real_dag_run(tmp_path, monkeypatch, caplog):
    """真跑：12 行数据训 RF（声明 min_samples=30）——Builder 真实绑定 ``train_split`` 边，告警落到日志。"""
    import asyncio

    import yaml

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/tracking.db")
    from mflowy.model.job_provider.local import LocalJobProvider
    from mflowy.utils.path import pin_task_dir, reset_task_dir

    x = [float(i) for i in range(12)]
    csv = tmp_path / "tiny.csv"
    pd.DataFrame({"x": x, "target": [i % 2 for i in x]}).to_csv(csv, index=False)
    steps = yaml.safe_dump(
        [
            {"load__file": {"name": "数据", "params": {"file_path": str(csv)}}},
            {"x_y": {"name": "目标", "params": {"target": "target"}}},
            {"cv__split": {"name": "划分", "params": {"cv": 2}}},
            {"model__RF": {"name": "模型", "params": {"n_trials": 1, "n_estimators": 5}}},
        ]
    )
    token = pin_task_dir(tmp_path)
    try:
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            result = asyncio.run(LocalJobProvider().hyperparameters_search(modeling_steps=steps, name="t", desc="t"))
    finally:
        reset_task_dir(token)

    assert result.status == "finished" and result.dag_result is not None, result.dag_result and result.dag_result.error
    warnings = [r.message for r in caplog.records if "min_samples" in r.message]
    assert warnings, "真跑里没告警——中间件没取到 train_split 边的上游行数"
    assert "12" in warnings[0] and "30" in warnings[0]
