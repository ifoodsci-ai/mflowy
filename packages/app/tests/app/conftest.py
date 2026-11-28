"""app 测试公共件：遥测默认 off——CLI 分发集成测试绝不触网；CLI 工具矩阵（``e2e_mock`` /
``e2e``）同形的被查状态构造件（系统 e2e 设计 #232）。

遥测自有测试（test_telemetry*）按用例显式管理 env/HOME，覆盖本缺省。
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _telemetry_off(monkeypatch):
    monkeypatch.setenv("MFLOWY_TELEMETRY", "off")


def _mk_session(root: Path, sid: str, days_old: float) -> None:
    """造一个带 manifest 的会话目录，manifest 的 mtime 回拨 ``days_old`` 天（sessions_gc 的被扫状态）。"""
    d = root / sid
    d.mkdir(parents=True)
    (d / "manifest.json").write_text("{}", encoding="utf-8")
    stamp = time.time() - days_old * 86400
    os.utime(d / "manifest.json", (stamp, stamp))


@pytest.fixture
def mk_session() -> Callable[..., None]:
    """``mk_session(root, sid, days_old)``——矩阵两类用例同读的会话目录构造。"""
    return _mk_session


def _seed_tracking(client: Any, artifact_dir: Path, *, name: str) -> SimpleNamespace:
    """给追踪库造一个追踪实验、两条 run（tag / param / metric / 工件）——mlflow 观察面工具的被查状态。"""
    exp_id = client.create_experiment(name, artifact_location=artifact_dir.as_uri())

    def _run(run_name: str, node: str) -> str:
        run = client.create_run(exp_id, run_name=run_name, tags={"mflowy.node": node})
        client.log_param(run.info.run_id, "n_estimators", "30")
        client.log_metric(run.info.run_id, "f1", 0.9)
        client.set_terminated(run.info.run_id)
        return run.info.run_id

    rf = _run("rf-search", "model__RF")
    xgb = _run("xgb-search", "model__XGB")
    client.log_text(rf, "evidence", "notes.txt")  # 文本工件直写：无本地源文件
    return SimpleNamespace(exp_id=exp_id, rf=rf, xgb=xgb)


@pytest.fixture
def seed_tracking() -> Callable[..., SimpleNamespace]:
    """``seed_tracking(client, artifact_dir, name=…)`` → exp_id / rf / xgb——矩阵两类用例同形的追踪库内状态。"""
    return _seed_tracking
