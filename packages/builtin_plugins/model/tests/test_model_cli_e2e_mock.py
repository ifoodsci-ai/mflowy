"""``e2e_mock``：model 包定义的 CLI 工具经 CLI 入口的行为（系统 e2e 设计 #232）。

进程内 ``cli_main(argv)``；领域层接口按缝替换——建模会话引擎（``tools._session``）、
JobProvider（``tools._get_job_provider``）、全局设置写入（``utils.settings.write_key``）。
参数读 ``examples/iris/e2e/`` 单源件，与 ``e2e`` 真跑用例同一批文件。每工具至少一条
正常路径 + 一条关键失败路径；失败路径走真实领域代码（不存在的会话 / 数据文件 / 模型 run、
词表外动作与节点）——不靠替身抛异常伪造。
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from mflowy.driver.dag import DAGResult
from mflowy.model.job_provider.protocol import JobOutcome

pytestmark = pytest.mark.e2e_mock

_ANCHOR = "/task/modeling_sessions/ms_1/observation.json"
_NO_SESSION = "/task/modeling_sessions/none/observation.json"  # 不存在的寻址锚——领域层 fail-loud
_RUN_ID = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
_K_RF = "RF|passthrough|passthrough"


class _FakeModelingSession:
    """建模会话引擎替身（领域层接口缝 ``tools._session``）：记录调用面，回放观测的最小面。"""

    def __init__(self, calls):
        self._calls = calls

    @staticmethod
    def _observation(v: int):
        return SimpleNamespace(
            model_dump=lambda: {"biz": {"cursor": {"v": v}}, "validation": {"steps": v, "reward": 0.25}}
        )

    def load_or_start(self, observation_json=None, **kwargs):
        self._calls.append(("load_or_start", observation_json, kwargs))
        return _ANCHOR, self._observation(0)

    def observe(self, observation_json):
        self._calls.append(("observe", observation_json))
        return self._observation(1)

    def apply(self, observation_json, node, params):
        self._calls.append(("apply", observation_json, node, params))
        return self._observation(2)

    def rollback(self, observation_json):
        self._calls.append(("rollback", observation_json))
        return self._observation(1)

    def finish(self, observation_json, pdf):
        self._calls.append(("finish", observation_json, pdf))
        return SimpleNamespace(model_dump=lambda: {"accepted": True, "deliverables": {"report": pdf}})

    def taylor_report(self, observation_json, run_ids):
        self._calls.append(("taylor_report", observation_json, run_ids))
        return {"taylor": "/task/modeling_sessions/ms_1/taylor.png"}

    def report_skeleton(self, observation_json):
        self._calls.append(("report_skeleton", observation_json))
        return {"images": [], "tables": {"board": []}}

    def abandon(self, observation_json, reason=None):
        self._calls.append(("abandon", observation_json, reason))
        return {"abandoned": True, "reason": reason}


class _FakeProvider:
    """JobProvider 替身（领域层接口缝）：记录受理入参，回放调用方给定的 JobOutcome。"""

    def __init__(self):
        self.calls = []
        self.outcome = JobOutcome.submitted(job_id="job-1", platform_experiment_id="exp-1")

    def _take(self, tool, kwargs):
        self.calls.append((tool, kwargs))
        return self.outcome

    async def hyperparameters_search(self, **kwargs):
        return self._take("hyperparameters_search", kwargs)

    async def modeling(self, **kwargs):
        return self._take("modeling", kwargs)

    async def explanation(self, **kwargs):
        return self._take("explanation", kwargs)

    async def predict(self, **kwargs):
        return self._take("predict", kwargs)


@pytest.fixture
def fake_session(monkeypatch):
    from mflowy.model import tools

    calls = []
    fake = _FakeModelingSession(calls)
    monkeypatch.setattr(tools, "_session", lambda: fake)
    return fake


@pytest.fixture
def fake_provider(monkeypatch):
    from mflowy.model import tools

    fake = _FakeProvider()
    monkeypatch.setattr(tools, "_get_job_provider", lambda: fake)
    return fake


@pytest.fixture
def provider_store(tmp_path, monkeypatch):
    """全局设置替身 + 进程单例复原：读面指向空配置（不读开发者机器上的 settings.json——
    缺省 local 才可断言），写面只记录不落盘；切换 provider 会改进程级单例，用例后必须还原。"""
    import mflowy.utils.settings as settings_mod
    from mflowy.model.job_provider import get_job_provider, set_job_provider

    saved = get_job_provider()
    writes = []
    monkeypatch.setattr(settings_mod, "settings_path", lambda: tmp_path / "settings.json")
    monkeypatch.setattr(settings_mod, "write_key", lambda key, value: writes.append((key, value)))
    monkeypatch.delenv("MFLOWY_JOB_PROVIDER", raising=False)
    yield writes
    set_job_provider(saved)


@pytest.fixture
def params(e2e_params):
    return e2e_params("iris", "modeling_session")


@pytest.fixture
def steps(e2e_steps):
    return e2e_steps("iris", "modeling_steps")


def _missing_session(cli_main, *argv: str) -> None:
    """寻址锚指向不存在的会话 → 领域层 fail-loud 原音透传。会话引擎不替换（真代码读盘）——
    失败路径不靠替身抛异常来伪造。"""
    cli_main(*argv).fails_loud(f"会话不存在: {Path(_NO_SESSION).parent}")


def _dag(status: str, error: str = "") -> DAGResult:
    return DAGResult(experiment_id="exp-9", status=status, error=error, runs=[], graph="graph TD; A")


# ── validate_modeling_steps（YAML 预检）─────────────────────────────────────


def test_validate_modeling_steps_reports_graph_for_valid_fragment(cli_main, steps):
    result = cli_main("validate_modeling_steps", "--kwargs-json", json.dumps({"modeling_steps": steps}))

    assert result.rc == 0
    out = result.json()
    assert out["valid"] is True
    assert "model__RF" in out["graph"]  # DAG mermaid 预览


def test_validate_modeling_steps_multi_model_previews_comparison_plots(cli_main, steps):
    """预览与 modeling 真跑同参同模板：--multi-model 时 7 个对比图节点进预览图，缺省不进。"""
    off = cli_main("validate_modeling_steps", "--kwargs-json", json.dumps({"modeling_steps": steps})).json()
    on = cli_main(
        "validate_modeling_steps", "--kwargs-json", json.dumps({"modeling_steps": steps, "multi_model": True})
    ).json()

    assert on["valid"] is True and "plot__taylor_diagram" in on["graph"]
    assert "plot__taylor_diagram" not in off["graph"]


def test_validate_modeling_steps_returns_error_document_for_unknown_node(cli_main, params):
    result = cli_main(
        "validate_modeling_steps",
        "--kwargs-json",
        json.dumps({"modeling_steps": params["unknown_node_steps"]}),
    )

    assert result.rc == 0  # 校验失败是该工具的领域结果（走返回值），不是进程失败
    out = result.json()
    assert out["valid"] is False
    assert "no_such_node" in out["error"]


def test_validate_modeling_steps_without_steps_is_usage_error(cli_main):
    result = cli_main("validate_modeling_steps")

    assert result.rc == 2
    assert "modeling_steps" in result.err


# ── compute 四件（JobProvider 委派）────────────────────────────────────────


def test_hyperparameters_search_submits_through_job_provider(cli_main, fake_provider, steps):
    result = cli_main(
        "hyperparameters_search",
        "--modeling-steps",
        steps,
        "--name",
        "e2e-iris",
        "--desc",
        "矩阵 mock",
        "--platform-experiment-id",
        "exp-1",
        "--inherit-platform-job-id",
        "job-0",
    )

    assert result.rc == 0
    assert result.json()["status"] == "submitted"
    assert result.json()["job_id"] == "job-1"  # 受理面：在途状态经 job_id 轮询
    assert fake_provider.calls == [
        (
            "hyperparameters_search",
            {
                "modeling_steps": steps,
                "name": "e2e-iris",
                "desc": "矩阵 mock",
                "resume_study_from": None,
                "platform_experiment_id": "exp-1",
                "inherit_platform_job_id": "job-0",
            },
        )
    ]


def test_hyperparameters_search_without_name_is_usage_error(cli_main, fake_provider, steps):
    result = cli_main("hyperparameters_search", "--modeling-steps", steps)

    assert result.rc == 2
    assert "name" in result.err
    assert fake_provider.calls == []  # 参数校验先于受理


def test_hyperparameters_search_rejects_unknown_node_before_running(cli_main, params):
    """步骤片段引用词表外节点：真编译即拒（不替换），不进任何执行。"""
    result = cli_main(
        "hyperparameters_search",
        "--modeling-steps",
        params["unknown_node_steps"],
        "--name",
        "e2e-iris",
        "--desc",
        "词表外",
    )

    result.fails_loud("no_such_node")


def test_modeling_finished_dag_streams_without_json_echo(cli_main, fake_provider, steps):
    fake_provider.outcome = JobOutcome.finished(dag_result=_dag("finished"))

    result = cli_main("modeling", "--modeling-steps", steps, "--name", "e2e-iris", "--desc", "终训交付")

    assert result.rc == 0
    assert result.out == ""  # DAG 类：输出由 DAG 实时上屏，不重复回显
    assert fake_provider.calls[0][0] == "modeling"


def test_modeling_failed_dag_exits_one(cli_main, fake_provider, steps):
    fake_provider.outcome = JobOutcome.finished(dag_result=_dag("failed", "节点 model__RF 崩"))

    result = cli_main("modeling", "--modeling-steps", steps, "--name", "e2e-iris", "--desc", "终训交付")

    assert result.rc == 1
    assert "节点 model__RF 崩" in result.err


def test_modeling_multi_model_flag_reaches_provider(cli_main, fake_provider, steps):
    """#289 裁定：对比图由调用方显式开——--multi-model 透传到 provider（真跑侧由 modeling.yaml.j2 追加 7 图）。"""
    fake_provider.outcome = JobOutcome.finished(dag_result=_dag("finished"))

    result = cli_main(
        "modeling", "--modeling-steps", steps, "--name", "e2e-iris", "--desc", "终训交付", "--multi-model"
    )

    assert result.rc == 0
    assert fake_provider.calls[0][1]["multi_model"] is True


def test_modeling_without_multi_model_keeps_provider_call_shape(cli_main, fake_provider, steps):
    """缺省不传 multi_model：未实现该参数的自定义 provider 调用形态与此前逐字相同。"""
    fake_provider.outcome = JobOutcome.finished(dag_result=_dag("finished"))

    cli_main("modeling", "--modeling-steps", steps, "--name", "e2e-iris", "--desc", "终训交付")

    assert "multi_model" not in fake_provider.calls[0][1]


def test_explanation_addresses_model_run(cli_main, fake_provider, steps):
    result = cli_main(
        "explanation",
        "--modeling-steps",
        steps,
        "--model",
        _RUN_ID,
        "--name",
        "e2e-explain",
        "--desc",
        "SHAP",
        "--lowess-frac",
        "0.5",
    )

    assert result.rc == 0
    assert fake_provider.calls == [
        (
            "explanation",
            {
                "modeling_steps": steps,
                "model": _RUN_ID,
                "name": "e2e-explain",
                "desc": "SHAP",
                "lowess_frac": 0.5,
                "platform_experiment_id": None,
                "inherit_platform_job_id": None,
            },
        )
    ]


def test_explanation_without_model_is_usage_error(cli_main, fake_provider, steps):
    result = cli_main("explanation", "--modeling-steps", steps, "--name", "e2e-explain", "--desc", "SHAP")

    assert result.rc == 2
    assert "model" in result.err


def test_explanation_unknown_model_run_exits_one(cli_main, steps):
    """模型 run 不在追踪库：寻址即拒（真查库，不替换），run id 随报。"""
    missing = "0" * 32

    result = cli_main(
        "explanation", "--modeling-steps", steps, "--model", missing, "--name", "e2e-explain", "--desc", "SHAP"
    )

    result.fails_loud(missing)  # 被查 id 随报；不钉 mlflow 的报错文案


def test_predict_addresses_model_and_data(cli_main, fake_provider, tmp_path):
    rows = tmp_path / "rows.csv"
    rows.write_text("a,b\n1,2\n", encoding="utf-8")

    result = cli_main("predict", "--data", str(rows), "--model", _RUN_ID)

    assert result.rc == 0
    assert fake_provider.calls == [
        (
            "predict",
            {"data": str(rows), "model": _RUN_ID, "platform_experiment_id": None, "inherit_platform_job_id": None},
        )
    ]


def test_predict_without_model_is_usage_error(cli_main, fake_provider, tmp_path):
    result = cli_main("predict", "--data", str(tmp_path / "rows.csv"))

    assert result.rc == 2
    assert "model" in result.err


def test_predict_missing_data_file_exits_one(cli_main):
    """待预测数据文件不存在：寻址即拒（真读盘，不替换），路径随报。"""
    result = cli_main("predict", "--data", "/data/no_such.parquet", "--model", _RUN_ID)

    result.fails_loud("/data/no_such.parquet")


# ── 建模会话工具（环境面在会话引擎）────────────────────────────────────────


def test_modeling_load_or_start_returns_two_part_envelope(cli_main, fake_session, params):
    result = cli_main(
        "modeling_load_or_start",
        "--file-path",
        "/data/iris.parquet",
        "--cv-card",
        params["cv_card"],
        "--target",
        params["target"],
        "--task",
        params["task"],
        "--metric",
        params["metric"],
        "--candidates",
        json.dumps(params["candidates"]),
        "--max-steps",
        str(params["max_steps"]),
        "--goal",
        params["goal"],
    )

    assert result.rc == 0
    assert set(result.json()) == {"observation_json", "observation"}  # 二联信封：寻址锚 + 观测
    assert result.json()["observation_json"] == _ANCHOR
    assert fake_session._calls == [
        (
            "load_or_start",
            None,
            {
                "file_path": "/data/iris.parquet",
                "cv_card": params["cv_card"],
                "target": params["target"],
                "task": params["task"],
                "metric": params["metric"],
                "candidates": params["candidates"],
                "max_steps": params["max_steps"],
                "id_columns": None,
                "goal": params["goal"],
                "external_baseline": None,
                "card": None,
            },
        )
    ]


def test_modeling_load_or_start_non_integer_budget_is_usage_error(cli_main, fake_session):
    result = cli_main("modeling_load_or_start", "--file-path", "/data/iris.parquet", "--max-steps", "many")

    assert result.rc == 2
    assert "--max-steps" in result.err
    assert fake_session._calls == []


def test_modeling_load_or_start_missing_data_file_exits_one(cli_main):
    """数据文件不存在：开局即拒（真会话引擎读盘），路径随报。"""
    result = cli_main(
        "modeling_load_or_start",
        "--file-path",
        "/data/no_such.parquet",
        "--cv-card",
        "cv: 2",
        "--target",
        "t",
        "--task",
        "classification",
    )

    result.fails_loud("/data/no_such.parquet")


def test_modeling_observe_returns_decision_face(cli_main, fake_session):
    result = cli_main("modeling_observe", "--observation-json", _ANCHOR)

    assert result.rc == 0
    assert result.json()["biz"] == {"cursor": {"v": 1}}
    assert fake_session._calls == [("observe", _ANCHOR)]


def test_modeling_observe_missing_anchor_is_usage_error(cli_main, fake_session):
    result = cli_main("modeling_observe")

    assert result.rc == 2
    assert "observation_json" in result.err


def test_modeling_observe_missing_session_exits_one(cli_main):
    _missing_session(cli_main, "modeling_observe", "--observation-json", _NO_SESSION)


def test_modeling_apply_passes_node_and_params(cli_main, fake_session, params):
    action = params["actions"][0]  # select_model：配置编辑——光标定候选

    result = cli_main(
        "modeling_apply",
        "--observation-json",
        _ANCHOR,
        "--node",
        action["node"],
        "--params",
        json.dumps(action["params"]),
    )

    assert result.rc == 0
    assert result.json()["validation"]["reward"] == 0.25
    assert fake_session._calls == [("apply", _ANCHOR, action["node"], action["params"])]


def test_modeling_apply_without_node_is_usage_error(cli_main, fake_session):
    result = cli_main("modeling_apply", "--observation-json", _ANCHOR)

    assert result.rc == 2
    assert "node" in result.err


def test_modeling_apply_missing_session_exits_one(cli_main):
    _missing_session(
        cli_main,
        "modeling_apply",
        "--observation-json",
        _NO_SESSION,
        "--node",
        "select_model",
        "--params",
        '{"method": "RF"}',
    )


def test_modeling_apply_unknown_action_is_rejected_with_the_vocabulary(cli_main):
    """词表外动作：动作面校验先于会话寻址——报错带九动作面清单（fail-loud 带候选）。"""
    result = cli_main("modeling_apply", "--observation-json", _NO_SESSION, "--node", "no_such_action", "--params", "{}")

    result.fails_loud("动作 `no_such_action` 不在词表")
    assert "select_model" in result.err  # 候选清单随报


def test_modeling_rollback_returns_restored_observation(cli_main, fake_session):
    result = cli_main("modeling_rollback", "--observation-json", _ANCHOR)

    assert result.rc == 0
    assert result.json()["biz"] == {"cursor": {"v": 1}}
    assert fake_session._calls == [("rollback", _ANCHOR)]


def test_modeling_rollback_missing_anchor_is_usage_error(cli_main, fake_session):
    result = cli_main("modeling_rollback")

    assert result.rc == 2
    assert "observation_json" in result.err


def test_modeling_rollback_missing_session_exits_one(cli_main):
    _missing_session(cli_main, "modeling_rollback", "--observation-json", _NO_SESSION)


def test_modeling_finish_collects_report_into_deliverables(cli_main, fake_session, tmp_path):
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF-1.4")

    result = cli_main("modeling_finish", "--observation-json", _ANCHOR, "--pdf", str(report))

    assert result.rc == 0
    assert result.json() == {"accepted": True, "deliverables": {"report": str(report)}}
    assert fake_session._calls == [("finish", _ANCHOR, str(report))]


def test_modeling_finish_without_report_is_usage_error(cli_main, fake_session):
    result = cli_main("modeling_finish", "--observation-json", _ANCHOR)

    assert result.rc == 2
    assert "pdf" in result.err


def test_modeling_finish_missing_session_exits_one(cli_main):
    _missing_session(cli_main, "modeling_finish", "--observation-json", _NO_SESSION, "--pdf", "/task/no_such.pdf")


def test_modeling_report_findings_passes_key_and_findings(cli_main, fake_session, params):
    result = cli_main(
        "modeling_report_findings",
        "--observation-json",
        _ANCHOR,
        "--key",
        _K_RF,
        "--findings",
        json.dumps(params["findings"]),
    )

    assert result.rc == 0
    assert fake_session._calls == [
        ("apply", _ANCHOR, "report_findings", {"key": _K_RF, "findings": params["findings"]})
    ]


def test_modeling_report_findings_without_key_is_usage_error(cli_main, fake_session):
    result = cli_main("modeling_report_findings", "--observation-json", _ANCHOR, "--findings", "[]")

    assert result.rc == 2
    assert "key" in result.err


def test_modeling_report_findings_missing_session_exits_one(cli_main):
    _missing_session(
        cli_main, "modeling_report_findings", "--observation-json", _NO_SESSION, "--key", _K_RF, "--findings", "[]"
    )


def test_modeling_abandon_returns_ack_with_reason(cli_main, fake_session, params):
    reason = params["abandon_reason"]

    result = cli_main("modeling_abandon", "--observation-json", _ANCHOR, "--reason", reason)

    assert result.rc == 0
    assert result.json() == {"abandoned": True, "reason": reason}
    assert fake_session._calls == [("abandon", _ANCHOR, reason)]


def test_modeling_abandon_missing_anchor_is_usage_error(cli_main, fake_session):
    result = cli_main("modeling_abandon")

    assert result.rc == 2
    assert "observation_json" in result.err


def test_modeling_abandon_missing_session_exits_one(cli_main, params):
    _missing_session(
        cli_main, "modeling_abandon", "--observation-json", _NO_SESSION, "--reason", params["abandon_reason"]
    )


def test_draw_taylor_diagram_fans_in_final_runs(cli_main, fake_session):
    result = cli_main("draw_taylor_diagram", "--observation-json", _ANCHOR, "--run-ids", json.dumps(["r1", "r2"]))

    assert result.rc == 0
    assert result.json() == {"taylor": "/task/modeling_sessions/ms_1/taylor.png"}  # 图落会话目录
    assert fake_session._calls == [("taylor_report", _ANCHOR, ["r1", "r2"])]


def test_draw_taylor_diagram_without_runs_is_usage_error(cli_main, fake_session):
    result = cli_main("draw_taylor_diagram", "--observation-json", _ANCHOR)

    assert result.rc == 2
    assert "run_ids" in result.err


def test_draw_taylor_diagram_missing_session_exits_one(cli_main):
    _missing_session(cli_main, "draw_taylor_diagram", "--observation-json", _NO_SESSION, "--run-ids", '["r1"]')


def test_modeling_report_skeleton_returns_report_material(cli_main, fake_session):
    result = cli_main("modeling_report_skeleton", "--observation-json", _ANCHOR)

    assert result.rc == 0
    assert result.json() == {"images": [], "tables": {"board": []}}
    assert fake_session._calls == [("report_skeleton", _ANCHOR)]


def test_modeling_report_skeleton_missing_anchor_is_usage_error(cli_main, fake_session):
    result = cli_main("modeling_report_skeleton")

    assert result.rc == 2
    assert "observation_json" in result.err


def test_modeling_report_skeleton_missing_session_exits_one(cli_main):
    _missing_session(cli_main, "modeling_report_skeleton", "--observation-json", _NO_SESSION)


# ── switch_job_provider（执行模式切换）─────────────────────────────────────


def test_switch_job_provider_query_lists_modes_without_side_effect(cli_main, provider_store):
    result = cli_main("switch_job_provider")

    assert result.rc == 0
    out = result.json()
    assert out["active"] == "local"
    assert [p["name"] for p in out["providers"]] == ["local", "remote"]
    assert provider_store == []  # 查询零副作用


def test_switch_job_provider_persists_choice(cli_main, provider_store):
    result = cli_main("switch_job_provider", "--provider", "remote")

    assert result.rc == 0
    assert result.json() == {"active": "remote", "switched": True, "persisted": "~/.mflowy/settings.json job_provider"}
    assert provider_store == [("job_provider", "remote")]


def test_switch_job_provider_unknown_mode_exits_one(cli_main, provider_store):
    result = cli_main("switch_job_provider", "--provider", "gpu_cloud")

    assert result.rc == 1
    assert "未知执行模式" in result.err
    assert provider_store == []


def test_switch_job_provider_env_pinned_conflict_exits_one(cli_main, provider_store, monkeypatch):
    monkeypatch.setenv("MFLOWY_JOB_PROVIDER", "local")  # env 钉住期间 settings.json 切换被遮蔽

    result = cli_main("switch_job_provider", "--provider", "remote")

    assert result.rc == 1
    assert "参数来源冲突" in result.err
    assert provider_store == []  # 绝不静默失效
