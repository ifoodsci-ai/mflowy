"""``e2e_mock``：data 包定义的 CLI 工具经 CLI 入口的行为（系统 e2e 设计 #232）。

进程内 ``cli_main(argv)``；领域层接口按缝替换——清洗会话实体
（``mflowy.data.session.CleaningSession``）、分析 DAG（``_run_analysis``）、问卷生成器
（``questionnaire.propose_questions``）。参数读 ``examples/soft_sensor/e2e/`` 单源件，
与 ``e2e`` 真跑用例同一批文件。每工具至少一条正常路径 + 一条关键失败路径；失败路径走
真实领域代码（不存在的会话 / 数据文件、幻觉 finding_id、词表外动作）——不靠替身抛异常伪造。
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from mflowy.driver.dag import DAGResult

pytestmark = pytest.mark.e2e_mock

_ANCHOR = "/task/clean_sessions/cs_1/observation.json"
_NO_SESSION = "/task/clean_sessions/none/observation.json"  # 不存在的寻址锚——领域层 fail-loud


def _missing_session(cli_main, *argv: str) -> None:
    """寻址锚指向不存在的会话 → 领域层 fail-loud 原音透传。会话实体不替换（真代码读盘）——
    失败路径不靠替身抛异常来伪造。"""
    cli_main(*argv).fails_loud(f"会话不存在: {Path(_NO_SESSION).parent}")


class _FakeCleaningSession:
    """清洗会话实体替身（领域层接口缝）：记录调用面，回放观测的最小面。"""

    def __init__(self, calls):
        self._calls = calls

    @staticmethod
    def _observation(v: int):
        return SimpleNamespace(model_dump=lambda: {"biz": {"v": v}, "validation": {"steps": v, "reward": 0.5}})

    def load_or_start(self, observation_json=None, **kwargs):
        self._calls.append(("load_or_start", observation_json, kwargs))
        return _ANCHOR, self._observation(0)

    def observe(self, observation_json, prior_updates=None):
        self._calls.append(("observe", observation_json, prior_updates))
        return self._observation(1)

    def apply(self, observation_json, action, params, *, finding_ids, reason):
        self._calls.append(("apply", observation_json, action, params, finding_ids, reason))
        return self._observation(2)

    def rollback(self, observation_json, to_version):
        self._calls.append(("rollback", observation_json, to_version))
        return self._observation(1)

    def finish(self, observation_json, keeps=None, min_quality=None, preview=False):
        self._calls.append(("finish", observation_json, keeps, min_quality, preview))
        return SimpleNamespace(model_dump=lambda: {"accepted": True, "deliverables": {}})

    def abandon(self, observation_json, reason=None):
        self._calls.append(("abandon", observation_json, reason))
        return {"abandoned": True, "reason": reason}


@pytest.fixture
def fake_session(monkeypatch):
    import mflowy.data.session as session_mod

    calls = []
    fake = _FakeCleaningSession(calls)
    monkeypatch.setattr(session_mod, "CleaningSession", lambda: fake)  # 工具体内惰性取类再实例化
    return fake


@pytest.fixture
def task_dir(tmp_path):
    """进程内开真会话的用例钉任务目录（#207 锚定链）：会话根 = ``<task_dir>/clean_sessions``。
    不钉则落到 cwd——会话目录泄进仓库根（被 .gitignore 挡住，不显眼但每跑一次多一个）。"""
    from mflowy.utils.path import pin_task_dir, reset_task_dir

    token = pin_task_dir(str(tmp_path))
    yield tmp_path
    reset_task_dir(token)


@pytest.fixture
def fake_analysis(monkeypatch):
    """分析 DAG 替身（``_run_analysis``）：记录入参，回放调用方给定的终态。"""
    from mflowy.data import tools

    seen = SimpleNamespace(calls=[], outcome="finished", error="")
    monkeypatch.setattr(
        tools,
        "_run_analysis",
        lambda template, env_extra, file_path: (
            seen.calls.append((template.name, env_extra, file_path))
            or DAGResult(experiment_id="exp-1", status=seen.outcome, error=seen.error, runs=[], graph="graph TD; A")
        ),
    )
    return seen


@pytest.fixture
def params(e2e_params):
    return e2e_params("soft_sensor", "clean_session")


# ── data_load_or_start ─────────────────────────────────────────────────────


def test_data_load_or_start_help_compiles_flags_and_reveals_prior_schema(cli_main):
    """``-h`` 即 API 文档：寻址锚与先验旗标在场，CleanPrior 嵌套字段面揭示。"""
    result = cli_main("data_load_or_start", "-h")

    assert result.rc == 0
    assert "--observation-json" in result.out and "--prior" in result.out
    flat = "".join(result.out.split())  # argparse 折行是版面工件，不构成「字段未揭示」
    for key in ("target", "id_columns", "expected_ranges", "invariants"):
        assert key in flat


def test_data_load_or_start_returns_two_part_envelope(cli_main, fake_session, params):
    result = cli_main(
        "data_load_or_start",
        "--file-path",
        "/data/soft_sensor.parquet",
        "--prior",
        json.dumps(params["prior"]),
        "--domain",
        params["domain"],
        "--goal",
        params["goal"],
        "--max-steps",
        str(params["max_steps"]),
    )

    assert result.rc == 0
    assert set(result.json()) == {"observation_json", "observation"}  # 二联信封：寻址锚 + 观测
    assert result.json()["observation_json"] == _ANCHOR
    assert fake_session._calls == [
        (
            "load_or_start",
            None,
            {
                "file_path": "/data/soft_sensor.parquet",
                "prior": params["prior"],
                "domain": params["domain"],
                "goal": params["goal"],
                "max_steps": params["max_steps"],
            },
        )
    ]


def test_data_load_or_start_non_integer_budget_is_usage_error(cli_main, fake_session):
    result = cli_main("data_load_or_start", "--file-path", "/data/soft_sensor.parquet", "--max-steps", "many")

    assert result.rc == 2
    assert "--max-steps" in result.err  # 旗标层的类型门先于会话实体
    assert fake_session._calls == []  # 参数校验先于会话实体


def test_data_load_or_start_missing_data_file_exits_one(cli_main):
    """数据文件不存在：开局即拒（真会话实体读盘），路径随报。"""
    result = cli_main("data_load_or_start", "--file-path", "/data/no_such.parquet", "--prior", '{"target": "purity"}')

    result.fails_loud("/data/no_such.parquet")


# ── data_observe ───────────────────────────────────────────────────────────


def test_data_observe_returns_observation_and_passes_prior_updates(cli_main, fake_session, params):
    updates = params["prior_updates"]

    result = cli_main("data_observe", "--observation-json", _ANCHOR, "--prior-updates", json.dumps(updates))

    assert result.rc == 0
    assert result.json()["biz"] == {"v": 1}
    assert fake_session._calls == [("observe", _ANCHOR, updates)]


def test_data_observe_missing_anchor_is_usage_error(cli_main, fake_session):
    result = cli_main("data_observe")

    assert result.rc == 2
    assert "observation_json" in result.err


def test_data_observe_missing_session_exits_one(cli_main):
    _missing_session(cli_main, "data_observe", "--observation-json", _NO_SESSION)


# ── data_apply ─────────────────────────────────────────────────────────────


def test_data_apply_passes_action_evidence_and_params(cli_main, fake_session, params):
    step = params["apply"]

    result = cli_main(
        "data_apply",
        "--observation-json",
        _ANCHOR,
        "--action",
        step["action"],
        "--finding-ids",
        json.dumps(step["finding_ids"]),
        "--reason",
        step["reason"],
        "--params",
        json.dumps(step["params"]),
    )

    assert result.rc == 0
    assert result.json()["validation"]["reward"] == 0.5  # 响应自带 reward，直接读数决策
    assert fake_session._calls == [
        ("apply", _ANCHOR, step["action"], step["params"], step["finding_ids"], step["reason"])
    ]


def test_data_apply_without_reason_is_usage_error(cli_main, fake_session):
    result = cli_main("data_apply", "--observation-json", _ANCHOR, "--action", "fill_median")

    assert result.rc == 2
    assert "reason" in result.err  # 每步决策可审计——理由必填非空


def test_data_apply_missing_session_exits_one(cli_main):
    _missing_session(
        cli_main,
        "data_apply",
        "--observation-json",
        _NO_SESSION,
        "--action",
        "fill_median",
        "--finding-ids",
        '["high_null::T3"]',
        "--reason",
        "传感器故障缺失",
        "--params",
        '{"cols": ["T3"]}',
    )


def test_data_apply_hallucinated_finding_id_is_rejected_by_the_real_session(cli_main, example_data, task_dir, params):
    """幻觉 finding_id 免费失败（真会话实体）：观测面没有的缺陷不能当处置依据——报错带该 id。"""
    data = example_data("soft_sensor", rows=params["rows"], root=task_dir)
    opened = cli_main(
        "data_load_or_start",
        "--file-path",
        str(data),
        "--prior",
        json.dumps(params["prior"]),
        "--max-steps",
        str(params["max_steps"]),
    )
    step = params["apply"]

    result = cli_main(
        "data_apply",
        "--observation-json",
        opened.json()["observation_json"],
        "--action",
        step["action"],
        "--finding-ids",
        json.dumps([params["hallucinated_finding_id"]]),
        "--reason",
        step["reason"],
        "--params",
        json.dumps(step["params"]),
    )

    result.fails_loud(f"finding_ids 引用不存在的 finding：['{params['hallucinated_finding_id']}']")


# ── data_rollback ──────────────────────────────────────────────────────────


def test_data_rollback_coerces_version_and_returns_restored_observation(cli_main, fake_session, params):
    result = cli_main(
        "data_rollback", "--observation-json", _ANCHOR, "--to-version", str(params["rollback_to_version"])
    )

    assert result.rc == 0
    assert result.json()["biz"] == {"v": 1}
    assert fake_session._calls == [("rollback", _ANCHOR, params["rollback_to_version"])]


def test_data_rollback_without_version_is_usage_error(cli_main, fake_session):
    result = cli_main("data_rollback", "--observation-json", _ANCHOR)

    assert result.rc == 2
    assert "to_version" in result.err


def test_data_rollback_missing_session_exits_one(cli_main):
    _missing_session(cli_main, "data_rollback", "--observation-json", _NO_SESSION, "--to-version", "0")


# ── data_finish ────────────────────────────────────────────────────────────


def test_data_finish_passes_keeps_gate_and_preview(cli_main, fake_session, params):
    """keeps 非空 + 质量门 + preview 的透传形态（单源件 finish_probe）；真跑走单源件 finish（keeps 空）。"""
    probe = params["finish_probe"]

    result = cli_main(
        "data_finish",
        "--observation-json",
        _ANCHOR,
        "--keeps",
        json.dumps(probe["keeps"]),
        "--min-quality",
        str(probe["min_quality"]),
        *(["--preview"] if probe["preview"] else []),
    )

    assert result.rc == 0
    assert result.json() == {"accepted": True, "deliverables": {}}
    assert fake_session._calls == [("finish", _ANCHOR, probe["keeps"], probe["min_quality"], probe["preview"])]


def test_data_finish_non_numeric_gate_is_usage_error(cli_main, fake_session):
    result = cli_main("data_finish", "--observation-json", _ANCHOR, "--min-quality", "high")

    assert result.rc == 2
    assert "--min-quality" in result.err


def test_data_finish_missing_session_exits_one(cli_main):
    _missing_session(cli_main, "data_finish", "--observation-json", _NO_SESSION)


# ── data_abandon ───────────────────────────────────────────────────────────


def test_data_abandon_returns_ack_with_reason(cli_main, fake_session, params):
    reason = params["abandon_reason"]

    result = cli_main("data_abandon", "--observation-json", _ANCHOR, "--reason", reason)

    assert result.rc == 0
    assert result.json() == {"abandoned": True, "reason": reason}
    assert fake_session._calls == [("abandon", _ANCHOR, reason)]


def test_data_abandon_missing_anchor_is_usage_error(cli_main, fake_session):
    result = cli_main("data_abandon")

    assert result.rc == 2
    assert "observation_json" in result.err


def test_data_abandon_missing_session_exits_one(cli_main, params):
    _missing_session(cli_main, "data_abandon", "--observation-json", _NO_SESSION, "--reason", params["abandon_reason"])


# ── data_profile / eda（分析 DAG）──────────────────────────────────────────


def test_data_profile_runs_analysis_dag_without_json_echo(cli_main, fake_analysis):
    result = cli_main("data_profile", "--file-path", "/data/soft_sensor.parquet", "--skip", "3")

    assert result.rc == 0
    assert result.out == ""  # DAG 类：输出由 DAG 实时上屏，不重复回显
    assert fake_analysis.calls == [("data_profile.yaml.j2", {"sheet": None, "skip": 3}, "/data/soft_sensor.parquet")]


def test_data_profile_failed_dag_exits_one(cli_main, fake_analysis):
    fake_analysis.outcome, fake_analysis.error = "failed", "节点 load 崩"

    result = cli_main("data_profile", "--file-path", "/data/soft_sensor.parquet")

    assert result.rc == 1
    assert "节点 load 崩" in result.err


def test_eda_passes_target_and_analysis_flags(cli_main, fake_analysis, params):
    result = cli_main(
        "eda",
        "--file-path",
        "/data/soft_sensor.parquet",
        "--target",
        params["prior"]["target"],
        "--cat-cols",
        '["product_grade"]',
        "--corr-method",
        "pearson",
        "--top-k",
        "5",
    )

    assert result.rc == 0
    assert fake_analysis.calls == [
        (
            "eda.yaml.j2",
            {
                "sheet": None,
                "skip": 0,
                "corr_method": "pearson",
                "target": ["purity"],
                "cat_cols": ["product_grade"],
                "top_k_high_correlated": 5,
                "lowess_frac": 0.3,
            },
            "/data/soft_sensor.parquet",
        )
    ]


def test_eda_without_target_is_usage_error(cli_main, fake_analysis):
    result = cli_main("eda", "--file-path", "/data/soft_sensor.parquet")

    assert result.rc == 2
    assert "target" in result.err
    assert fake_analysis.calls == []


def test_eda_missing_data_file_exits_one(cli_main):
    """数据文件不存在：分析 DAG 真跑（不替换），加载节点 fail-loud，路径随报。"""
    result = cli_main("eda", "--file-path", "/data/no_such.parquet", "--target", "purity")

    result.fails_loud("/data/no_such.parquet")


def test_data_profile_missing_data_file_echoes_single_prefix(cli_main):
    """#288：DAG 构建前抛的 FileNotFoundError 经 runner 回显——stderr 恰为单前缀
    ``Error: FileNotExisted: …``（异常文案不自带 Error: 前缀，前缀归 runner 单源）。"""
    result = cli_main("data_profile", "--file-path", "/data/no_such.parquet")

    assert result.rc == 1
    assert result.err.strip() == "Error: FileNotExisted: /data/no_such.parquet"
    assert result.out == ""


# ── propose_questions ──────────────────────────────────────────────────────


def test_propose_questions_returns_next_questions_from_partial_card(cli_main, monkeypatch, params):
    import mflowy.data.questionnaire as questionnaire

    seen = {}

    def fake(file_path, card_partial, eda_findings):
        seen.update(file_path=file_path, card_partial=card_partial, eda_findings=eda_findings)
        return {"card_partial": card_partial, "questions": [{"field": "unit_hints"}]}

    monkeypatch.setattr(questionnaire, "propose_questions", fake)

    result = cli_main(
        "propose_questions",
        "--file-path",
        "/data/soft_sensor.parquet",
        "--card-partial",
        json.dumps({"target": params["prior"]["target"]}),
        "--eda-findings",
        '["T3 与 purity 强相关"]',
    )

    assert result.rc == 0
    assert result.json()["questions"] == [{"field": "unit_hints"}]
    assert seen == {
        "file_path": "/data/soft_sensor.parquet",
        "card_partial": {"target": "purity"},
        "eda_findings": ["T3 与 purity 强相关"],
    }


def test_propose_questions_without_file_is_usage_error(cli_main, monkeypatch):
    import mflowy.data.questionnaire as questionnaire

    monkeypatch.setattr(questionnaire, "propose_questions", lambda *args: pytest.fail("参数校验先于问卷生成器"))

    result = cli_main("propose_questions")

    assert result.rc == 2
    assert "file_path" in result.err


def test_propose_questions_missing_data_file_exits_one(cli_main):
    """数据文件不存在：问卷生成器真跑（不替换）读盘即拒，路径随报。"""
    result = cli_main("propose_questions", "--file-path", "/data/no_such.parquet")

    result.fails_loud("/data/no_such.parquet")
