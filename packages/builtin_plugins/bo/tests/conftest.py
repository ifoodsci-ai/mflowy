"""bo 包测试公共件：BO 参数单源件（``examples/soft_sensor/e2e/bo.json``，与 ``e2e_mock`` 同读）与
按它开局 / 回填的调用骨架与盘上 study 的只读直核——真跑的两个模块（全工具矩阵、全流程链）共用，工具入参形态只此一处。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture(scope="session")
def bo_params(e2e_params) -> dict:
    """BO 参数单源件。"""
    return e2e_params("soft_sensor", "bo")


@pytest.fixture(scope="session")
def bo_open(bo_params) -> Callable[..., dict]:
    """``bo_open(cli, data, model_run_id, study_name=None)``：按单源件从湿实验历史开局——目标列 /
    方向 / 搜索空间 / 种子随件，调用方只给历史数据与模型句柄。"""

    def _open(cli: Any, data: Path, model_run_id: str, study_name: str | None = None) -> dict:
        return cli.json(
            "bo_load_or_start",
            study_name=study_name or bo_params["study_name"],
            model_run_id=model_run_id,
            data=str(data),
            target_column=bo_params["target_column"],
            direction=bo_params["direction"],
            search_space=bo_params["search_space"],
            seed=bo_params["seed"],
        )

    return _open


@pytest.fixture(scope="session")
def bo_tell(bo_params) -> Callable[..., dict]:
    """``bo_tell(cli, study_db, rows)``：按单源件的学习门回填一批（批末一次信号检查）。"""
    window = bo_params["window_gate"]

    def _tell(cli: Any, study_db: Path, rows: list[dict]) -> dict:
        return cli.json(
            "bo_tell",
            study_db=str(study_db),
            rows=rows,
            positive_gate=bo_params["gates"]["positive_gate"],
            negative_gate=bo_params["gates"]["negative_gate"],
            window_k=window["k"],
            window_m=window["m"],
        )

    return _tell


@pytest.fixture(scope="session")
def bo_trials() -> Callable[..., dict[int, SimpleNamespace]]:
    """``bo_trials(study_db)``：进程内只读盘上 study——trial 号 → (state, params, attrs)。
    落盘工件的直接证据（用例间无并发写者）。"""

    def _trials(study_db: Path) -> dict[int, SimpleNamespace]:
        import optuna

        storage = f"sqlite:///{study_db}"
        [name] = optuna.get_all_study_names(storage)
        return {
            t.number: SimpleNamespace(state=t.state.name, params=dict(t.params), attrs=dict(t.user_attrs))
            for t in optuna.load_study(study_name=name, storage=storage).get_trials(deepcopy=False)
        }

    return _trials
