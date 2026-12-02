"""建模账本 ``board.json`` 的读侧门（#278）。

board 无 schema：包升级后盘上形状与现行不符时，续局曾撞裸 ``KeyError``（唯一的形状门只查旧键
``family``）。现行口径：在盘但不可用（坏 JSON / 顶层非对象 / 缺键 / 键形状不对 / 文件不在）→
``CorruptSessionStateError`` 带文件路径与「弃置重开」指引，形态参照 ``CorruptSettingsError``。
完整 typed 模型随 #247 把 board 并入 ``o.biz`` 时自然取代本门——这里只钉「不再裸 KeyError」。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mflowy.driver.session import CorruptSessionStateError
from mflowy.model.session import ModelingSession


@pytest.fixture
def reg_csv(tmp_path) -> str:
    n = 40
    rng = np.random.default_rng(4)
    x = rng.normal(size=n)
    path = tmp_path / "reg.csv"
    pd.DataFrame({"x": x, "target": 2.0 * x + 0.1 * rng.normal(size=n)}).to_csv(path, index=False)
    return str(path)


@pytest.fixture
def sessions_root(tmp_path, monkeypatch):
    from mflowy.utils.path import pin_task_dir, reset_task_dir

    token = pin_task_dir(str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/tracking.db")
    yield tmp_path / "modeling_sessions"
    reset_task_dir(token)


def _start(reg_csv) -> str:
    observation_json, _ = ModelingSession().load_or_start(
        file_path=reg_csv,
        cv_card="cv: 3",
        card={"target": "target"},
        task="regression",
        metric="mae",
        candidates=[{"method": "RF", "baseline": True}],
        max_steps=4,
    )
    return observation_json


def _tamper(observation_json, mutate) -> Path:
    path = Path(observation_json).parent / "board.json"
    board = json.loads(path.read_text(encoding="utf-8"))
    mutate(board)
    path.write_text(json.dumps(board, ensure_ascii=False), encoding="utf-8")
    return path


def test_valid_board_loads(sessions_root, reg_csv):
    """对照：未改动的 board 照常续局（门只拦不可用，不拦合法）。"""
    observation_json = _start(reg_csv)
    assert ModelingSession().observe(observation_json).validation.steps == 0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.pop("cursor"),
        lambda b: b.__setitem__("snapshots", {"not": "a list"}),
        lambda b: b.pop("models"),
        lambda b: b.__setitem__("models", [1, 2]),
    ],
    ids=["missing-cursor", "snapshots-not-list", "missing-models", "models-not-object"],
)
def test_each_drifted_shape_is_rejected(sessions_root, reg_csv, mutate):
    observation_json = _start(reg_csv)
    path = _tamper(observation_json, mutate)
    with pytest.raises(CorruptSessionStateError) as ei:
        ModelingSession().observe(observation_json)
    assert str(path) in str(ei.value) and "弃置" in str(ei.value)


def test_corrupt_board_json_fails_loud(sessions_root, reg_csv):
    observation_json = _start(reg_csv)
    path = Path(observation_json).parent / "board.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CorruptSessionStateError, match=r"board\.json"):
        ModelingSession().observe(observation_json)


def test_missing_board_fails_loud(sessions_root, reg_csv):
    """已开局会话的 board.json 不在盘上：同为不可用（带路径与指引），不是裸 FileNotFoundError。"""
    observation_json = _start(reg_csv)
    (Path(observation_json).parent / "board.json").unlink()
    with pytest.raises(CorruptSessionStateError, match="弃置") as ei:
        ModelingSession().observe(observation_json)
    assert "board.json" in str(ei.value)
