"""``e2e``：bo 包定义的 CLI 工具的真跑（系统 e2e 设计 #232）。

真 ``mflowy`` 子进程 + 真 optuna study（sqlite）——可调通、输出契约、落盘工件。参数与
``e2e_mock`` 同读 ``examples/soft_sensor/e2e/bo.json``。模块级真跑台共享一份由真实历史
开局的 study；会改状态的用例各向 study 要自己的候选批（trial 号互不相交），互不串状态。
盘上 study 由进程内只读直核（落盘工件的直接证据；用例间无并发写者）。
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas
import pytest

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def stage(mflowy_cli_factory, e2e_params, example_data, tmp_path_factory) -> SimpleNamespace:
    """模块级真跑台：子进程调用器 + BO 参数 + 湿实验历史（soft_sensor 生成器截断头部
    ``rows`` 行：去 sample_id、传感器故障缺失以列中位数补——搜索维缺值 study 拒收）。"""
    params = e2e_params("soft_sensor", "bo")
    root = tmp_path_factory.mktemp("bo_stage")
    frame = pandas.read_parquet(example_data("soft_sensor", rows=params["rows"], root=root))
    frame = frame.drop(columns=["sample_id"]).fillna(frame.median(numeric_only=True))
    history = root / "history" / "history.parquet"
    history.parent.mkdir()
    frame.to_parquet(history, index=False)
    return SimpleNamespace(cli=mflowy_cli_factory(root), root=root, params=params, history=history, frame=frame)


@pytest.fixture(scope="module")
def study(stage) -> SimpleNamespace:
    """真实历史开局的共享 study——开局回包与 db 路径供全模块使用。"""
    params = stage.params
    opened = stage.cli.json(
        "bo_load_or_start",
        study_name=params["study_name"],
        model_run_id=params["model_run_id"],
        data=str(stage.history),
        target_column=params["target_column"],
        direction=params["direction"],
        search_space=params["search_space"],
        seed=params["seed"],
    )
    return SimpleNamespace(db=Path(opened["study_db"]), opened=opened)


def _ask(stage, study, n: int) -> list[int]:
    """向共享 study 要一批候选（各用例的批互不相交）。"""
    out = stage.cli.json("bo_ask", study_db=str(study.db), n_candidates=n)
    return [t["trial"] for t in out["trials"]]


def _trials(db: Path) -> dict[int, SimpleNamespace]:
    """进程内只读盘上 study：trial 号 → (state, params, user_attrs)。"""
    import optuna

    storage = f"sqlite:///{db}"
    [name] = optuna.get_all_study_names(storage)
    return {
        t.number: SimpleNamespace(state=t.state.name, params=dict(t.params), attrs=dict(t.user_attrs))
        for t in optuna.load_study(study_name=name, storage=storage).get_trials(deepcopy=False)
    }


# ── bo_load_or_start ───────────────────────────────────────────────────────


def test_bo_load_or_start_inits_study_from_real_history(stage, study):
    params = stage.params

    assert study.opened["action"] == "init"
    assert study.opened["n_history"] == params["rows"]  # 历史行 = COMPLETE trial
    assert study.opened["signal"] is None  # 开局无信号态
    schema = study.opened["feature_schema"]
    assert params["target_column"] not in schema and set(params["search_space"]) <= set(schema)
    trials = _trials(study.db)
    assert len(trials) == params["rows"] and {t.state for t in trials.values()} == {"COMPLETE"}


def test_bo_load_or_start_continues_existing_study(stage, study):
    params = stage.params

    out = stage.cli.json(
        "bo_load_or_start", study_name=params["study_name"], model_run_id=params["model_run_id"], db=str(study.db)
    )

    assert out["action"] == "continue"
    assert out["study_db"] == str(study.db)
    assert "run_id_rebind" not in out  # 同模型重进：不重置学习信号


def test_bo_load_or_start_rebinds_model_and_resets_signal(stage, study):
    params = stage.params
    sid = params["study_name"]

    switched = stage.cli.json("bo_load_or_start", study_name=sid, model_run_id="e2e-model-run-2", db=str(study.db))
    back = stage.cli.json("bo_load_or_start", study_name=sid, model_run_id=params["model_run_id"], db=str(study.db))

    assert switched["run_id_rebind"]["archived_run_id"] == params["model_run_id"]  # 旧纪元归档
    assert switched["signal"]["positive"] == 0 and switched["signal"]["negative"] == 0  # 新纪元重新计数
    assert back["run_id_rebind"]["archived_run_id"] == "e2e-model-run-2"  # 台面还原：回滚旧模型同形态


def test_bo_load_or_start_without_anchor_exits_one(stage):
    proc = stage.cli("bo_load_or_start", "--study-name", "e2e_soft_sensor", "--model-run-id", "m")

    assert proc.returncode == 1
    assert "至少一个" in proc.stderr  # data | db 双面拦截


# ── bo_ask ─────────────────────────────────────────────────────────────────


def test_bo_ask_recommends_from_real_sampler_and_writes_csv(stage, study):
    params = stage.params
    n = params["n_candidates"]

    first = stage.cli.json("bo_ask", study_db=str(study.db), n_candidates=n)
    second = stage.cli.json("bo_ask", study_db=str(study.db), n_candidates=n)

    assert first["n_asked"] == second["n_asked"] == n
    frame = pandas.read_csv(first["candidates_csv"])
    schema = study.opened["feature_schema"]
    assert list(frame.columns) == ["trial", *schema]  # 完整 schema：搜索维 = 采样值
    assert bool(frame["feed_temp"].isna().all())  # 非搜索维 = 空列（agent 填空）
    for dim, spec in params["search_space"].items():
        values = frame[dim]
        if spec["kind"] == "continuous":
            assert bool(((values >= spec["low"]) & (values <= spec["high"])).all()), dim
        else:
            assert set(values) <= set(spec["choices"]), dim
    running = [t.params for t in _trials(study.db).values() if t.state == "RUNNING"]
    assert len(running) == 2 * n  # 两轮在途
    assert len({json.dumps(p, sort_keys=True) for p in running}) == len(running)  # 在途避让：跨轮无撞点


# ── bo_prune ───────────────────────────────────────────────────────────────


def test_bo_prune_terminalizes_candidates_with_reason(stage, study):
    first, second = _ask(stage, study, 2)

    out = stage.cli.json("bo_prune", study_db=str(study.db), trials=[first, second], reason="user_rejected")

    assert out["pruned"] == [first, second]
    trials = _trials(study.db)
    assert [trials[n].state for n in (first, second)] == ["PRUNED", "PRUNED"]
    assert [trials[n].attrs["reason"] for n in (first, second)] == ["user_rejected"] * 2  # 原因 attr 先于 tell


def test_bo_prune_terminal_trial_exits_one(stage, study):
    [number] = _ask(stage, study, 1)
    stage.cli.json("bo_prune", study_db=str(study.db), trials=[number], reason="user_rejected")

    proc = stage.cli("bo_prune", "--study-db", str(study.db), "--trials", f"[{number}]", "--reason", "user_rejected")

    assert proc.returncode == 1
    assert "已终态" in proc.stderr  # 先到为准，无覆盖入口


# ── bo_diversity_check ─────────────────────────────────────────────────────


def test_bo_diversity_check_selects_diverse_batch_and_fails_rejected(stage, study):
    params = stage.params
    asked = _ask(stage, study, params["n_candidates"])

    out = stage.cli.json(
        "bo_diversity_check", study_db=str(study.db), candidates=asked, batch_size=params["batch_size"]
    )

    assert len(out["selected"]) == params["batch_size"]
    assert sorted([*out["selected"], *out["rejected"]]) == asked
    trials = _trials(study.db)
    assert [trials[n].state for n in out["selected"]] == ["RUNNING"] * len(out["selected"])
    assert [trials[n].state for n in out["rejected"]] == ["FAIL"] * len(out["rejected"])  # 冗余 ≠ 负面：不落 PRUNED
    assert {trials[n].attrs["reason"] for n in out["rejected"]} == {"diversity_rejected"}


# ── bo_tell / bo_export_dataset ────────────────────────────────────────────


def test_bo_tell_completes_batch_with_conditions_and_stays_silent(stage, study):
    params = stage.params
    window = params["window_gate"]
    asked = _ask(stage, study, params["batch_size"])
    non_search = [c for c in study.opened["feature_schema"] if c not in params["search_space"]]
    conditions = {c: float(stage.frame[c].median()) for c in non_search}
    rows = [
        {
            "trial": n,
            "status": "done",
            "measured_value": 90.0 + i,
            "label": "close",
            "round": 1,
            "conditions": conditions,
        }
        for i, n in enumerate(asked)
    ]

    out = stage.cli.json(
        "bo_tell",
        study_db=str(study.db),
        rows=rows,
        positive_gate=params["gates"]["positive_gate"],
        negative_gate=params["gates"]["negative_gate"],
        window_k=window["k"],
        window_m=window["m"],
    )

    assert out["told"] == [{"trial": n, "status": "done", "state": "COMPLETE"} for n in asked]
    assert "signal" not in out  # 推荐均接近预测：未触发静默
    told = _trials(study.db)[asked[0]]
    assert told.attrs["measured_value"] == rows[0]["measured_value"] and told.attrs["conditions"] == conditions


def test_bo_tell_terminal_trial_exits_one(stage, study):
    [number] = _ask(stage, study, 1)
    done = [{"trial": number, "status": "done", "measured_value": 91.0, "label": "close"}]
    stage.cli.json("bo_tell", study_db=str(study.db), rows=done)

    proc = stage.cli("bo_tell", "--study-db", str(study.db), "--rows", json.dumps(done))

    assert proc.returncode == 1
    assert "已终态" in proc.stderr


def test_bo_export_dataset_writes_complete_trials_parquet(stage, study, tmp_path):
    output = tmp_path / "bo_dataset.parquet"

    out = stage.cli.json("bo_export_dataset", study_db=str(study.db), output_path=str(output))

    frame = pandas.read_parquet(output)
    trials = _trials(study.db)
    n_complete = sum(1 for t in trials.values() if t.state == "COMPLETE")
    assert out["n_rows"] == len(frame) == n_complete  # 仅 COMPLETE：PRUNED/FAIL/在途不进数据集
    assert out["columns"] == [*study.opened["feature_schema"], "measured_value", "round", "replicate_of", "source"]
    told = frame.loc[frame["round"].eq(1)]  # 第 1 轮回填的批（来源 + 轮次随行）
    assert len(told) == stage.params["batch_size"] and bool(told["source"].eq("recommended").all())
    assert bool(told["feed_temp"].notna().all())  # conditions 钉值回填非搜索特征列
