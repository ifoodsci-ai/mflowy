"""``e2e_mock``：bo 包定义的 CLI 工具经 CLI 入口的行为（系统 e2e 设计 #232）。

进程内 ``cli_main(argv)``；领域层接口按缝替换——study（``study.open_study`` /
``init_from_history``；工具侧「开 study + 挂 sampler + 解析空间」的真实组合照常跑）。
学习信号是对标签的纯计算，故 ``bo_tell`` 四场景以 mock study 状态驱动真实计算。参数与 mock 状态读 ``examples/soft_sensor/e2e/bo.json``
单源件，与 ``e2e`` 真跑用例同一文件。每工具至少一条正常路径 + 一条关键失败路径；失败路径
走真实领域代码（不存在的 study db、词表外原因）——不靠替身抛异常伪造。
"""

import json
from types import SimpleNamespace

import optuna
import pandas
import pytest
from mflowy.bo.study import (
    ATTR_DIRECTION,
    ATTR_ENGINE,
    ATTR_FINGERPRINT,
    ATTR_MODEL,
    ATTR_SCHEMA,
    ATTR_SIGNAL,
    ATTR_SPACE,
    ATTR_TARGET,
)

pytestmark = pytest.mark.e2e_mock

_SCHEMA = ["feed_flow", "feed_temp", "pressure", "catalyst_age", "product_grade"]  # 特征列 = 历史列减目标列
_NO_STUDY = "/task/bo_studies/none/study.db"  # 不存在的 study db——领域层 fail-loud


def _trial(number, point, *, label=None, state=optuna.trial.TrialState.COMPLETE, value=None):
    attrs = {"source": "recommended"}
    if label is not None:
        attrs["label"] = label
    return SimpleNamespace(number=number, params=point, user_attrs=attrs, state=state, value=value)


class _FakeStudy:
    """optuna study 替身：按剧本持有 trial、记录 tell；user_attrs 即 study 级状态。"""

    def __init__(self, trials, *, asked=()):
        self.trials = list(trials)
        self._asked = list(asked)
        self.user_attrs = {}
        self.tells = []

    def get_trials(self, deepcopy=False, states=None):
        return [t for t in self.trials if states is None or t.state in states]

    def ask(self, fixed_distributions):
        trial = self._asked.pop(0)
        self.trials.append(trial)
        return trial

    def tell(self, number, values=None, state=None):
        self.tells.append((number, values, state))
        next(t for t in self.trials if t.number == number).state = state or optuna.trial.TrialState.COMPLETE

    def set_user_attr(self, key, value):
        self.user_attrs[key] = value


@pytest.fixture
def seam(monkeypatch, tmp_path, bo_params):
    """study 缝：领域层接口 ``study.open_study`` 回放替身 study——工具侧「开 study + 挂 sampler +
    解析空间」的真实组合照常跑，故替身带齐 engine / space 身份 attrs（``install``）。trial attrs
    写入落替身 trial。"""
    import mflowy.bo.study as study_mod

    seam = SimpleNamespace(db=tmp_path / "bo_studies" / bo_params["study_name"] / "study.db", study=None)
    seam.db.parent.mkdir(parents=True)

    def _open(path, *, dims=None):
        assert path == seam.db  # CLI 传入的 study_db 原样到达领域层接口
        return seam.study

    def _install(trials=(), *, asked=()):
        st = seam.study = _FakeStudy(trials, asked=asked)
        st.user_attrs.update(
            {
                ATTR_ENGINE: {"sampler": "tpe", "multivariate": True, "constant_liar": True, "seed": bo_params["seed"]},
                ATTR_SPACE: bo_params["search_space"],
            }
        )
        return st

    seam.install = _install
    monkeypatch.setattr(study_mod, "open_study", _open)
    monkeypatch.setattr(
        study_mod,
        "set_trial_attrs_before_tell",
        lambda st, number, attrs: next(t for t in st.trials if t.number == number).user_attrs.update(attrs),
    )
    return seam


# ── bo_load_or_start ───────────────────────────────────────────────────────


def test_bo_load_or_start_inits_study_from_history(cli_main, monkeypatch, bo_params, example_data, tmp_path):
    """从湿实验历史开局：历史 parquet 真读盘成帧交 ``init_from_history``（读盘面不替换），落位随 study 名。"""
    import mflowy.bo.study as study_mod

    history = example_data("soft_sensor", rows=bo_params["rows"], root=tmp_path)
    seen = {}
    monkeypatch.setattr(
        study_mod, "init_from_history", lambda **kw: seen.update(kw) or {"action": "init"}
    )  # 回显面由工具补

    result = cli_main(
        "bo_load_or_start",
        "--study-name",
        bo_params["study_name"],
        "--model-run-id",
        bo_params["model_run_id"],
        "--data",
        str(history),
        "--target-column",
        bo_params["target_column"],
        "--direction",
        bo_params["direction"],
        "--search-space",
        json.dumps(bo_params["search_space"]),
        "--seed",
        str(bo_params["seed"]),
    )

    assert result.rc == 0
    assert seen["db_path"] == tmp_path / "bo_studies" / "e2e_soft_sensor" / "study.db"  # 落位随 study 名
    pandas.testing.assert_frame_equal(seen["df"], pandas.read_parquet(history))  # 交出去的是帧（df），不是路径
    assert seen["target_column"] == "purity"
    assert seen["direction"] == "maximize"
    assert seen["seed"] == 42
    assert seen["model_run_id"] == "e2e-model-run"
    assert seen["band"] is None
    assert set(seen["dims"]) == set(bo_params["search_space"])


def test_bo_load_or_start_continues_existing_study(cli_main, monkeypatch, bo_params):
    import mflowy.bo.study as study_mod

    identity = {
        key: "x" for key in (ATTR_TARGET, ATTR_SCHEMA, ATTR_SPACE, ATTR_DIRECTION, ATTR_FINGERPRINT, ATTR_ENGINE)
    }
    done = [SimpleNamespace(number=i, state=optuna.trial.TrialState.COMPLETE) for i in range(40)]
    st = _FakeStudy(done)
    st.user_attrs = {**identity, ATTR_MODEL: {"run_id": bo_params["model_run_id"]}, ATTR_SIGNAL: {"negative": 1}}
    monkeypatch.setattr(study_mod, "open_study", lambda path: st)

    result = cli_main(
        "bo_load_or_start",
        "--study-name",
        bo_params["study_name"],
        "--model-run-id",
        bo_params["model_run_id"],
        "--db",
        "/data/bo_studies/e2e_soft_sensor/study.db",
    )

    assert result.rc == 0
    assert result.json() == {
        "action": "continue",
        "study_db": "/data/bo_studies/e2e_soft_sensor/study.db",
        "signal": {"negative": 1},  # 同模型重进：信号快照原样带回，不重置
    }


def test_bo_load_or_start_without_anchor_exits_one(cli_main):
    result = cli_main("bo_load_or_start", "--study-name", "e2e_soft_sensor", "--model-run-id", "m")

    assert result.rc == 1
    assert "至少一个" in result.err  # data | db 双面拦截


# ── bo_ask ─────────────────────────────────────────────────────────────────


def test_bo_ask_returns_candidates_and_full_schema_csv(cli_main, seam, bo_params):
    asked = [
        _trial(40 + i, p, state=optuna.trial.TrialState.RUNNING)
        for i, p in enumerate(bo_params["mock_study"]["params"])
    ]
    st = seam.install([], asked=asked)
    st.user_attrs[ATTR_SCHEMA] = _SCHEMA

    result = cli_main("bo_ask", "--study-db", str(seam.db), "--n-candidates", "3")

    assert result.rc == 0
    out = result.json()
    assert out["n_asked"] == 3
    assert out["duplicates_dropped"] == 0
    assert [t["trial"] for t in out["trials"]] == [40, 41, 42]
    frame = pandas.read_csv(out["candidates_csv"])
    assert list(frame.columns) == ["trial", *_SCHEMA]  # 完整 schema：搜索维 = 采样值、非搜索维空列
    assert bool(frame["feed_temp"].isna().all())  # 非搜索维 = 空列
    assert frame.loc[0, "feed_flow"] == bo_params["mock_study"]["params"][0]["feed_flow"]


def test_bo_ask_non_positive_batch_is_usage_error(cli_main, seam):
    result = cli_main("bo_ask", "--study-db", str(seam.db), "--n-candidates", "0")

    assert result.rc == 2
    assert "n_candidates" in result.err


def _missing_study(cli_main, *argv: str) -> None:
    """study db 不存在 → 领域层 fail-loud 原音透传。``open_study`` 不替换（真代码查盘）。"""
    cli_main(*argv).fails_loud(f"study db 不存在：{_NO_STUDY}")


def test_bo_ask_missing_study_exits_one(cli_main):
    _missing_study(cli_main, "bo_ask", "--study-db", _NO_STUDY, "--n-candidates", "3")


# ── bo_prune ───────────────────────────────────────────────────────────────


def test_bo_prune_terminalizes_candidates_with_reason(cli_main, seam, bo_params):
    running = [
        _trial(40 + i, p, state=optuna.trial.TrialState.RUNNING)
        for i, p in enumerate(bo_params["mock_study"]["params"][:2])
    ]
    st = seam.install(running)

    result = cli_main("bo_prune", "--study-db", str(seam.db), "--trials", "[40, 41]", "--reason", "user_rejected")

    assert result.rc == 0
    assert result.json() == {"study_db": str(seam.db), "pruned": [40, 41], "reason": "user_rejected"}
    assert {state for _, _, state in st.tells} == {optuna.trial.TrialState.PRUNED}
    assert [t.user_attrs["reason"] for t in running] == ["user_rejected"] * 2  # 原因 attr 先于 tell


def test_bo_prune_reason_outside_vocabulary_exits_one(cli_main, seam):
    result = cli_main("bo_prune", "--study-db", str(seam.db), "--trials", "[40]", "--reason", "did_not_like_it")

    assert result.rc == 1
    assert "reason 须为" in result.err


def test_bo_prune_terminal_trial_exits_one(cli_main, seam, bo_params):
    seam.install([_trial(40, bo_params["mock_study"]["params"][0])])  # 已终态：先到为准，无覆盖入口

    result = cli_main("bo_prune", "--study-db", str(seam.db), "--trials", "[40]", "--reason", "user_rejected")

    assert result.rc == 1
    assert "已终态" in result.err


# ── bo_diversity_check ─────────────────────────────────────────────────────


def test_bo_diversity_check_selects_batch_and_fails_rejected(cli_main, seam, bo_params):
    running = [
        _trial(40 + i, p, state=optuna.trial.TrialState.RUNNING)
        for i, p in enumerate(bo_params["mock_study"]["params"])
    ]
    seam.install(running)

    result = cli_main(
        "bo_diversity_check", "--study-db", str(seam.db), "--candidates", "[40, 41, 42]", "--batch-size", "2"
    )

    assert result.rc == 0
    out = result.json()
    assert out["batch_size"] == 2
    assert len(out["selected"]) == 2
    assert sorted([*out["selected"], *out["rejected"]]) == [40, 41, 42]
    rejected = next(t for t in running if t.number == out["rejected"][0])
    assert rejected.state == optuna.trial.TrialState.FAIL
    assert rejected.user_attrs["reason"] == "diversity_rejected"  # 冗余 ≠ 负面判断：不落 PRUNED


def test_bo_diversity_check_non_positive_batch_is_usage_error(cli_main, seam):
    result = cli_main("bo_diversity_check", "--study-db", str(seam.db), "--candidates", "[40]", "--batch-size", "0")

    assert result.rc == 2
    assert "batch_size" in result.err


def test_bo_diversity_check_missing_study_exits_one(cli_main):
    _missing_study(cli_main, "bo_diversity_check", "--study-db", _NO_STUDY, "--candidates", "[40]", "--batch-size", "1")


# ── bo_tell：四场景（mock study 状态驱动真实信号计算）────────────────────────


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("silence", {"silent": True}),
        (
            "positive_gate",
            {"positive_triggered": True, "negative_triggered": False, "window_fired": None, "门": "正向累计门"},
        ),
        (
            "window_gate",
            {
                "positive_triggered": False,
                "negative_triggered": True,
                "window_fired": {"k": 3, "m": 2},
                "门": "小窗口门",
            },
        ),
        (
            "negative_gate",
            {"positive_triggered": False, "negative_triggered": True, "window_fired": None, "门": "负向累计门"},
        ),
    ],
)
def test_bo_tell_reports_learning_signal_per_scenario(cli_main, seam, bo_params, scenario, expected):
    """标签已判定的推荐历史 + 本次回填的一条推荐：批末一次信号检查（未触发静默）。"""
    spec = bo_params["mock_study"]["scenarios"][scenario]
    *told_before, telling_now = spec["labels"]
    history = [
        _trial(i, p, label=label)
        for i, (p, label) in enumerate(zip(bo_params["mock_study"]["params"], told_before, strict=False))
    ]
    running = _trial(len(history), bo_params["mock_study"]["params"][-1], state=optuna.trial.TrialState.RUNNING)
    st = seam.install([*history, running])
    st.user_attrs[ATTR_DIRECTION] = bo_params["direction"]
    gates = {**bo_params["gates"], **spec["gates"]}

    result = cli_main(
        "bo_tell",
        "--study-db",
        str(seam.db),
        "--rows",
        json.dumps([{"trial": running.number, "status": "done", "measured_value": 91.5, "label": telling_now}]),
        "--positive-gate",
        str(gates["positive_gate"]),
        "--negative-gate",
        str(gates["negative_gate"]),
        *(["--window-k", str(gates["window_k"]), "--window-m", str(gates["window_m"])] if "window_k" in gates else []),
    )

    assert result.rc == 0
    out = result.json()
    assert out["told"] == [{"trial": running.number, "status": "done", "state": "COMPLETE"}]
    if expected.get("silent"):
        assert "signal" not in out  # 未触发静默
        assert st.user_attrs["learning_signal"]["positive"] == 2  # 两条推荐均接近预测
        assert st.user_attrs["learning_signal"]["negative"] == 0
    else:
        state = out["signal"]["state"]
        assert state["positive_triggered"] is expected["positive_triggered"]
        assert state["negative_triggered"] is expected["negative_triggered"]
        assert state["window_fired"] == expected["window_fired"]
        assert expected["门"] in out["signal"]["suggestion"]
        assert st.user_attrs["learning_signal"] == state  # 信号态快照落 study attrs（审计面）


def test_bo_tell_unpaired_window_gate_exits_one(cli_main, seam, bo_params):
    seam.install([]).user_attrs[ATTR_DIRECTION] = bo_params["direction"]

    result = cli_main("bo_tell", "--study-db", str(seam.db), "--rows", "[]", "--window-k", "3")

    assert result.rc == 1
    assert "成对" in result.err


def test_bo_tell_match_study_without_band_exits_one(cli_main, seam):
    seam.install([]).user_attrs[ATTR_DIRECTION] = "match"

    result = cli_main("bo_tell", "--study-db", str(seam.db), "--rows", "[]")

    assert result.rc == 1
    assert "band" in result.err


# ── bo_export_dataset ──────────────────────────────────────────────────────


def test_bo_export_dataset_writes_complete_trials_only(cli_main, seam, bo_params, tmp_path):
    kept = [
        _trial(0, bo_params["mock_study"]["params"][0]),
        _trial(1, bo_params["mock_study"]["params"][1], value=90.25),
    ]
    kept[0].user_attrs.update(measured_value=88.5, round=1)
    dropped = _trial(2, bo_params["mock_study"]["params"][2], state=optuna.trial.TrialState.FAIL)
    st = seam.install([*kept, dropped])
    st.user_attrs[ATTR_SCHEMA] = _SCHEMA
    out_path = tmp_path / "export.parquet"

    result = cli_main("bo_export_dataset", "--study-db", str(seam.db), "--output-path", str(out_path))

    assert result.rc == 0
    out = result.json()
    assert out["output_path"] == str(out_path)
    assert out["n_rows"] == 2
    frame = pandas.read_parquet(out_path)
    assert list(frame.columns) == [*_SCHEMA, "measured_value", "round", "replicate_of", "source"]
    assert frame["measured_value"].tolist() == [88.5, 90.25]  # 原始实测值存 attrs；无 attrs 的回退 trial.value


def test_bo_export_dataset_without_output_path_is_usage_error(cli_main, seam):
    result = cli_main("bo_export_dataset", "--study-db", str(seam.db))

    assert result.rc == 2
    assert "output_path" in result.err


def test_bo_export_dataset_missing_study_exits_one(cli_main, tmp_path):
    _missing_study(
        cli_main, "bo_export_dataset", "--study-db", _NO_STUDY, "--output-path", str(tmp_path / "out.parquet")
    )
