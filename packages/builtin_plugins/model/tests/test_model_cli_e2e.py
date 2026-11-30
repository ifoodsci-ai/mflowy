"""``e2e``：model 包定义的 CLI 工具的真跑（系统 e2e 设计 #232）。

真 ``mflowy`` 子进程 + 真实建模会话（local provider）——可调通、输出契约、落盘工件。
参数与 ``e2e_mock`` 同读 ``examples/iris/e2e/`` 单源件。只读类用例共享一个真跑训练好的
会话（``trained``）；会改状态的用例各开全新会话，互不串状态。
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pandas
import pytest
import yaml

pytestmark = pytest.mark.e2e

_K_RF = "RF|passthrough|passthrough"  # 账本键 = (method, FE 组合)


@pytest.fixture(scope="module")
def stage(mflowy_cli_factory, modeling_open, modeling_train, example_data, e2e_params, e2e_steps, tmp_path_factory):
    """模块级真跑台：共享 iris 数据文件 + 子进程调用器 + 会话参数与建模步骤片段。"""
    params = e2e_params("iris", "modeling_session")
    root = tmp_path_factory.mktemp("model_stage")
    return SimpleNamespace(
        cli=mflowy_cli_factory(root),
        open=modeling_open,
        train=modeling_train,
        root=root,
        params=params,
        steps=e2e_steps("iris", "modeling_steps"),
        data=example_data("iris", root=root),
    )


def _open_envelope(stage) -> dict:
    """开一个全新建模会话，回二联信封（寻址锚 + 观测）。"""
    return stage.open(stage.cli, stage.data, stage.params)


def _open(stage) -> str:
    return _open_envelope(stage)["observation_json"]


def _train(stage, anchor: str) -> None:
    """走完最小动作链（单源件 actions）。"""
    stage.train(stage.cli, anchor, stage.params["actions"])


@pytest.fixture(scope="module")
def trained(stage, final_run) -> SimpleNamespace:
    """真跑训练好的会话——只读用例（observe / skeleton / findings / taylor / 应用面寻址）共享；
    终训句柄经 ``final_run`` 公共件读取。``final_plan`` = 那次终训的执行合同明文——未收局的
    会话只有会话目录的审计工件（已收局则取 finish 交付物里的 plan_yaml），explanation 的
    ``modeling_steps`` 入参。"""
    anchor = _open(stage)
    _train(stage, anchor)
    trained = final_run(stage.cli, anchor)
    [plan] = (Path(anchor).parent / "plans").glob("final_*.yaml")  # 单 combo = 一份终训执行合同
    trained.final_plan = plan.read_text(encoding="utf-8")
    return trained


# ── validate_modeling_steps（YAML 预检）─────────────────────────────────────


def test_validate_modeling_steps_accepts_real_fragment(stage):
    out = stage.cli.json("validate_modeling_steps", modeling_steps=stage.steps)

    assert out["valid"] is True
    assert "model__RF" in out["graph"]


def test_validate_modeling_steps_rejects_unknown_node(stage):
    out = stage.cli.json("validate_modeling_steps", modeling_steps=stage.params["unknown_node_steps"])

    assert out["valid"] is False
    assert "no_such_node" in out["error"]


# ── compute 四件（local provider 真跑）──────────────────────────────────────


def test_hyperparameters_search_runs_real_search(stage):
    proc = stage.cli(
        "hyperparameters_search", "--modeling-steps", stage.steps, "--name", "e2e-hpo", "--desc", "真跑搜索"
    )

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert re.findall(r"best_f1=[\d.]+, trial=\d+", proc.stdout)  # 搜索证据实时上屏（分数 + 试验号）


def test_modeling_runs_real_training_dag(stage):
    proc = stage.cli("modeling", "--modeling-steps", stage.steps, "--name", "e2e-model", "--desc", "真跑终训")

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "target: target" in proc.stdout


# ── modeling --multi-model（#289 裁定：对比图由调用方显式开，机器面不数步数）────────

_CLASSIFICATION_PLOTS = ("plot__confusion_matrix", "plot__roc_curve", "plot__pr_curve", "plot__calibration_curve")


def _pinned(method: str, **overrides) -> dict:
    """把该方法签名里的搜索空间维全钉死（training 行为——对比图吃 holdout 预测的前提）：连续维取中位、
    离散维取首候选；树数量压到小档位。"""
    from mflowy.driver.config import node_key
    from mflowy.driver.discover import get_node
    from mflowy.model.model.study import ContinuousSpace, DiscreteSpace

    params = {}
    for name, (_annotation, default) in get_node(node_key("model", method)).node.param_fields.items():
        if name in overrides:
            continue
        if isinstance(default, ContinuousSpace):
            lo, hi = default.start, default.end
            params[name] = int((lo + hi) // 2) if all(isinstance(v, int) for v in (lo, hi)) else round((lo + hi) / 2, 6)
        elif isinstance(default, DiscreteSpace):
            params[name] = next(iter(default))
    small = {"RF": {"n_estimators": 10}, "XGB": {"n_estimators": 10, "early_stopping_rounds": None}}.get(method, {})
    return {**params, **small, **overrides}


def _two_model_steps(e2e_steps) -> str:
    head = e2e_steps("iris", "modeling_steps").split("- model__")[0]  # 单源件的前缀：load → x_y → cv
    return head + yaml.safe_dump(
        [
            {"model__RF": {"name": "随机森林", "params": _pinned("RF")}},
            {"model__XGB": {"name": "第二模型", "params": _pinned("XGB")}},
        ],
        sort_keys=False,
        allow_unicode=True,
    )


def _plot_runs(tmp_path) -> dict[str, tuple[str, str]]:
    """私有台追踪库里 plot 节点的 run：{node: (run_id, experiment_id)}——只取 FINISHED 且带 mflowy.node tag 的。"""
    import mlflow

    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    runs = [r for exp in client.search_experiments() for r in client.search_runs([exp.experiment_id])]
    return {
        r.data.tags["mflowy.node"]: (r.info.run_id, r.info.experiment_id)
        for r in runs
        if r.data.tags.get("mflowy.node", "").startswith("plot__") and r.info.status == "FINISHED"
    }


def test_modeling_multi_model_appends_comparison_plots(mflowy_cli_factory, e2e_steps, tmp_path):
    """两模型终训（RF + XGB，空间全钉 → training 行为）+ ``--multi-model``：7 个对比图节点进 DAG——
    分类族 4 图各落一张多模型对比图（png + 数据表），回归族 3 图按任务类型软跳过（不是失败）。"""
    cli = mflowy_cli_factory(tmp_path)  # 私有台：自带追踪库，断言不受模块级共享台里其他用例的 run 干扰

    proc = cli(
        "modeling",
        "--modeling-steps",
        _two_model_steps(e2e_steps),
        "--name",
        "e2e-multi",
        "--desc",
        "多模型对比",
        "--multi-model",
    )

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (
        proc.stdout.count("Skipped: 仅适用于回归任务") == 3
    )  # bland_altman / taylor_diagram / prediction_scatter 软跳过
    import mlflow

    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    by_node = _plot_runs(tmp_path)
    for node in _CLASSIFICATION_PLOTS:
        files = [a.path for a in client.list_artifacts(by_node[node][0])]
        assert any(f.endswith(".png") for f in files), f"{node} 没落对比图：{files}"


def test_modeling_multi_model_survives_resume_with_distinct_labels(mflowy_cli_factory, e2e_steps, tmp_path):
    """续跑路径（独立 CR 顺藤）：带 ``--experiment-id`` 重跑，两个 model 步都命中换成 loader——loader 的模型名取自
    原训练 run 的 ``mflowy.node``，对比图的模型列仍是 RF / XGB 两个标签（此前恒 "model" 一个值）。"""
    cli = mflowy_cli_factory(tmp_path)
    steps = _two_model_steps(e2e_steps)
    first = cli("modeling", "--modeling-steps", steps, "--name", "e2e-resume", "--desc", "先训后续")
    assert first.returncode == 0, first.stderr[-2000:]
    import mlflow
    import pandas
    from mflowy.utils.mlflow import search_finished_runs_by_tag

    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment_id = next(
        exp.experiment_id
        for exp in client.search_experiments()
        if {"model__RF", "model__XGB"}
        <= set(search_finished_runs_by_tag(exp.experiment_id, tag="mflowy.node", prefix="model__"))
    )  # 两模型都 FINISHED 的那个实验 = 首跑写的库

    resumed = cli(
        "modeling",
        "--modeling-steps",
        steps,
        "--name",
        "e2e-resume",
        "--desc",
        "续跑",
        "--experiment-id",
        experiment_id,
        "--multi-model",
    )

    assert resumed.returncode == 0, resumed.stderr[-2000:]
    by_node = _plot_runs(tmp_path)
    assert (
        "plot__confusion_matrix" in by_node
    ), (  # 首跑没开 multi_model——只有续跑这一张；缺了 = 模型列只剩一个标签被绘图侧软跳过
        f"续跑后混淆矩阵对比图没落：{sorted(by_node)}"
    )
    plot_run, plot_experiment = by_node["plot__confusion_matrix"]
    assert plot_experiment == experiment_id
    local = client.download_artifacts(plot_run, "confusion_matrix.parquet", dst_path=str(tmp_path))
    labels = set(pandas.read_parquet(local)["model"])

    assert labels == {"RF", "XGB"}, f"续跑后对比图的模型列应仍是两个标签，实际 {labels}"


def test_explanation_runs_against_trained_model(stage, trained, compute_run, run_artifact):
    proc = stage.cli(
        "explanation",
        "--modeling-steps",
        trained.final_plan,
        "--model",
        trained.run_id,
        "--name",
        "e2e-explain",
        "--desc",
        "SHAP",
    )

    assert proc.returncode == 0, proc.stderr[-2000:]  # DAG 失败即非零退出
    run = compute_run(stage.cli, proc, "shap__explanation")  # run 句柄取 CLI 回显的 RunInfo 行
    assert run_artifact(run, "shap_values.parquet").is_file()  # SHAP 值表落追踪库工件（经 get_run 寻址）


def test_predict_runs_against_trained_model(stage, trained, tmp_path):
    rows = tmp_path / "rows.parquet"
    rows.write_bytes(stage.data.read_bytes())  # 同一份 iris 特征帧

    proc = stage.cli("predict", "--data", str(rows), "--model", trained.run_id)

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "Predicted: 150 rows" in proc.stdout  # 全量特征帧逐行出预测


def test_predict_rows_follow_input_order(stage, trained, compute_run, run_artifact, tmp_path):
    """predict 的输出按输入行位对齐——输出表没有行键（索引重置为行位），这是下游按行位取值的唯一
    依据：同一批行乱序重预测，预测值跟着行走。"""

    def predict(frame: pandas.DataFrame, tag: str) -> list[float]:
        path = tmp_path / f"{tag}.parquet"
        frame.to_parquet(path, index=False)
        proc = stage.cli("predict", "--data", str(path), "--model", trained.run_id)
        run = compute_run(stage.cli, proc, "predict")
        return pandas.read_parquet(run_artifact(run, "prediction.parquet"))[stage.params["target"]].tolist()

    rows = pandas.read_parquet(stage.data).drop(columns=[stage.params["target"]]).head(6)
    shuffled = rows.sample(frac=1.0, random_state=1)  # 固定乱序

    assert predict(shuffled.iloc[::-1], "reversed") == pytest.approx(predict(shuffled, "shuffled")[::-1])


# ── 建模会话工具（环境面在会话引擎）────────────────────────────────────────


def test_modeling_load_or_start_opens_session_with_state_file(stage):
    out = _open_envelope(stage)
    observation = out["observation"]

    assert Path(out["observation_json"]).is_file()  # 寻址锚 = 状态文件本体
    assert observation["validation"]["steps"] == 0
    assert observation["prior"]["target"] == stage.params["target"]  # 协议入档
    assert observation["biz"]["split"]["run_id"]  # 开局即物化冻结 D（划分 run 指针）


def test_modeling_observe_reads_ledger_of_trained_session(stage, trained):
    entry = stage.cli.json("modeling_observe", observation_json=trained.anchor)["biz"]["board"][trained.key]

    assert entry["u_inner"] is not None  # run_hpo 后账本有 u_inner
    assert entry["u"] is not None  # final_train_test 后 holdout 入账


def test_modeling_apply_edits_cursor_without_spending_budget(stage):
    anchor = _open(stage)
    action = stage.params["actions"][0]  # select_model：配置编辑——零步费零奖励

    out = stage.cli.json("modeling_apply", observation_json=anchor, node=action["node"], params=action["params"])

    assert out["validation"]["steps"] == 0
    assert out["validation"]["reward"] == 0
    assert stage.cli.json("modeling_observe", observation_json=anchor)["biz"]["combo_key"] == _K_RF


def test_modeling_rollback_pops_cursor_snapshot(stage):
    anchor = _open(stage)
    action = stage.params["actions"][0]
    stage.cli.json("modeling_apply", observation_json=anchor, node=action["node"], params=action["params"])

    out = stage.cli.json("modeling_rollback", observation_json=anchor)

    assert out["validation"]["steps"] == 0  # 预算不回补；配置编辑本就不吃步
    assert stage.cli.json("modeling_observe", observation_json=anchor)["biz"]["combo_key"] is None  # 光标弹回开局


def test_modeling_finish_refuses_untrained_session_without_side_effects(stage):
    anchor = _open(stage)
    report = stage.root / "report.pdf"
    report.write_bytes(b"%PDF-1.4")

    out = stage.cli.json("modeling_finish", observation_json=anchor, pdf=str(report))

    assert out["accepted"] is False
    assert "无冻结 combo" in out["reason"]  # 先 run_hpo + final_train_test 再收局
    assert stage.cli.json("modeling_observe", observation_json=anchor)["validation"]["finished"] is False


def test_modeling_finish_collects_report_after_training(stage, tmp_path):
    anchor = _open(stage)
    _train(stage, anchor)
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF-1.4")

    out = stage.cli.json("modeling_finish", observation_json=anchor, pdf=str(report))

    assert out["accepted"] is True
    assert out["deliverables"]  # 报告收编进交付物
    assert stage.cli.json("modeling_observe", observation_json=anchor)["validation"]["finished"] is True


def test_modeling_report_findings_lands_in_ledger(stage, trained):
    out = stage.cli.json(
        "modeling_report_findings",
        observation_json=trained.anchor,
        key=trained.key,
        findings=stage.params["findings"],
    )

    assert out["biz"]["findings"][0]["message"] == stage.params["findings"][0]["message"]


def test_modeling_abandon_closes_session(stage):
    anchor = _open(stage)

    ack = stage.cli.json("modeling_abandon", observation_json=anchor, reason=stage.params["abandon_reason"])

    assert ack["abandoned"] is True
    assert stage.cli.json("modeling_observe", observation_json=anchor)["validation"]["abandoned"] is True


def test_draw_taylor_diagram_states_scope_for_classification_delivery(stage, trained):
    out = stage.cli.json("draw_taylor_diagram", observation_json=trained.anchor, run_ids=[trained.run_id])

    assert "泰勒图限回归任务" in out["note"]  # 分类交付不出统计面——如实说明而非出一张空图


def test_modeling_report_skeleton_reads_trained_run(stage, trained):
    out = stage.cli.json("modeling_report_skeleton", observation_json=trained.anchor)

    assert trained.run_id in [image["run_id"] for image in out["images"]]
    [row] = [row for row in out["tables"]["board"] if row["key"] == trained.key]
    assert row["u_inner"] is not None
    assert row["rank"] == 1  # 冻结面按 u 降序的名次


# ── switch_job_provider（执行模式切换：跨进程持久）─────────────────────────


def test_switch_job_provider_refuses_remote_under_the_stage_pin(mflowy_cli):
    """真跑台的执行模式钉在 local（根 conftest 工厂缺省）：钉住期间切 remote = 参数来源冲突 fail-loud
    ——compute 真跑不会被一次误切翻成平台提交，且拒绝发生在落盘之前。"""
    proc = mflowy_cli("switch_job_provider", "--provider", "remote")

    assert proc.returncode == 1
    assert "参数来源冲突" in proc.stderr and proc.stdout == ""
    assert not (Path(mflowy_cli.env["HOME"]) / ".mflowy" / "settings.json").exists()
    assert mflowy_cli.json("switch_job_provider")["active"] == "local"


def test_switch_job_provider_persists_across_processes(mflowy_cli_factory, tmp_path):
    """被测面是 settings.json 档（跨进程持久）——真跑台缺省把执行模式钉在 local，钉住期间切换即
    参数来源冲突；本用例显式解钉，settings 档才轮得到生效。"""
    cli = mflowy_cli_factory(tmp_path, MFLOWY_JOB_PROVIDER="")
    home = Path(cli.env["HOME"])

    listed = cli.json("switch_job_provider")

    assert listed["active"] == "local"
    assert "remote" in [p["name"] for p in listed["providers"]]

    switched = cli.json("switch_job_provider", provider="remote")

    assert switched["switched"] is True
    assert "remote" in (home / ".mflowy" / "settings.json").read_text(encoding="utf-8")  # 写盘
    assert cli.json("switch_job_provider")["active"] == "remote"  # 下一个进程重解析生效
    cli.json("switch_job_provider", provider="local")
    assert cli.json("switch_job_provider")["active"] == "local"
