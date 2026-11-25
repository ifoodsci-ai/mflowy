"""``e2e``：data 包定义的 CLI 工具的真跑（系统 e2e 设计 #232）。

真 ``mflowy`` 子进程 + 真实清洗会话——可调通、输出契约、落盘工件。参数与 ``e2e_mock``
同读 ``examples/soft_sensor/e2e/clean_session.json``。会话类用例各开全新会话（互不串
状态），模块级真跑台只共享数据文件与追踪库。
"""

from pathlib import Path
from types import SimpleNamespace

import pandas
import pytest

pytestmark = pytest.mark.e2e

_FILLED = ["T3", "pressure", "feed_temp"]


@pytest.fixture(scope="module")
def stage(mflowy_cli_factory, example_data, e2e_params, tmp_path_factory) -> SimpleNamespace:
    """模块级真跑台：共享数据文件（生成器截断）+ 子进程调用器 + 清洗会话流参数。"""
    params = e2e_params("soft_sensor", "clean_session")
    root = tmp_path_factory.mktemp("data_stage")
    return SimpleNamespace(
        cli=mflowy_cli_factory(root, MLFLOW_TRACKING_URI=f"sqlite:///{root / 'mlflow.db'}"),
        root=root,
        params=params,
        data=example_data("soft_sensor", rows=params["rows"], root=root),
    )


def _start(stage) -> str:
    """开一个全新清洗会话，回寻址锚。"""
    params = stage.params
    out = stage.cli.json(
        "data_load_or_start",
        file_path=str(stage.data),
        prior=params["prior"],
        domain=params["domain"],
        goal=params["goal"],
        max_steps=params["max_steps"],
    )
    return out["observation_json"]


# ── data_profile / eda / propose_questions（本地分析）────────────────────────


def test_data_profile_streams_profile_of_real_table(stage):
    proc = stage.cli("data_profile", "--file-path", str(stage.data))

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "T3" in proc.stdout and "purity" in proc.stdout  # 逐列画像实时上屏


def test_eda_streams_target_analysis_of_real_table(stage):
    proc = stage.cli("eda", "--file-path", str(stage.data), "--target", stage.params["prior"]["target"])

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert stage.params["prior"]["target"] in proc.stdout


def test_propose_questions_asks_for_unfilled_card_fields(stage):
    out = stage.cli.json("propose_questions", file_path=str(stage.data))

    assert isinstance(out["questions"], list) and out["questions"]  # 问卷有据：缺项即出下一问候选


# ── 清洗会话六件 ───────────────────────────────────────────────────────────


def test_data_load_or_start_opens_session_with_defect_report(stage):
    out = stage.cli.json(
        "data_load_or_start",
        file_path=str(stage.data),
        prior=stage.params["prior"],
        max_steps=stage.params["max_steps"],
    )

    observation = out["observation"]
    assert Path(out["observation_json"]).is_file()  # 寻址锚 = 状态文件本体
    assert observation["validation"]["steps"] == 0
    assert "high_null::T3" in [p["finding_id"] for p in observation["biz"]["problems"]]  # 传感器故障缺失被检出
    assert (Path(out["observation_json"]).parent / observation["biz"]["v0"]["file"]).is_file()


def test_data_observe_reports_defects_and_action_vocabulary(stage):
    anchor = _start(stage)

    out = stage.cli.json("data_observe", observation_json=anchor)

    assert "high_null::T3" in [p["finding_id"] for p in out["biz"]["problems"]]
    assert "fill_median" in out["actions"]  # 可执行算子 = 运行期 clean 目录投影


def test_data_apply_fills_missing_and_versions_the_frame(stage):
    anchor = _start(stage)
    step = stage.params["apply"]

    out = stage.cli.json(
        "data_apply",
        observation_json=anchor,
        action=step["action"],
        finding_ids=step["finding_ids"],
        reason=step["reason"],
        params=step["params"],
    )

    assert out["validation"]["reward"] > 0  # 质量分上升
    assert out["biz"]["v"] == 1
    versioned = Path(anchor).parent / out["biz"]["v0"]["file"].replace("v0", "v1")
    assert versioned.is_file()
    assert int(pandas.read_parquet(versioned)[_FILLED].isna().sum().sum()) == 0  # 缺失已填补


def test_data_rollback_restores_previous_version(stage):
    anchor = _start(stage)
    step = stage.params["apply"]
    applied = stage.cli.json(
        "data_apply",
        observation_json=anchor,
        action=step["action"],
        finding_ids=step["finding_ids"],
        reason=step["reason"],
        params=step["params"],
    )

    out = stage.cli.json("data_rollback", observation_json=anchor, to_version=stage.params["rollback_to_version"])

    assert out["biz"]["v"] == 0
    assert out["validation"]["reward"] == -applied["validation"]["reward"]  # 恢复 ΔΦ


def test_data_finish_previews_without_side_effect_then_exports_plan(stage):
    anchor = _start(stage)

    preview = stage.cli.json("data_finish", observation_json=anchor, preview=True)

    assert preview["terminal_utility"]["preview"] is True
    assert preview["deliverables"] == {}  # 只读探针：不收局不导出
    assert stage.cli.json("data_observe", observation_json=anchor)["validation"]["finished"] is False

    finished = stage.cli.json("data_finish", observation_json=anchor, **stage.params["finish"])

    assert finished["accepted"] is True
    assert Path(finished["deliverables"]["final_path"]).is_file()  # 终态帧落盘
    assert finished["deliverables"]["plan_yaml"].lstrip().startswith("- load__file:")  # 可重放清洗计划（YAML 正文）


def test_data_abandon_closes_session_and_keeps_it_observable(stage):
    anchor = _start(stage)

    ack = stage.cli.json("data_abandon", observation_json=anchor, reason="改卡重开")

    assert ack["abandoned"] is True
    assert stage.cli.json("data_observe", observation_json=anchor)["validation"]["abandoned"] is True
