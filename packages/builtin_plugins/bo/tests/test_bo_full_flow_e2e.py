"""``e2e``：三子系统全流程真跑链（系统 e2e 设计 #232 / #264——G6 全流程门）。

真 ``mflowy`` 子进程，clean → modeling → BO 经 CLI 通道串成一条链，上游产物即下游入参
（清洗终态帧 → 建模会话；终训 run_id → predict / explanation 与 BO 开局）。断言只走观测面
与工具返回，不读盘上账本；compute 工具的 run 句柄取其回显的 ``<RunInfo …>`` 行（CLI 对
调用方的句柄面），工件再经 get_run 取回。参数读 ``examples/soft_sensor/e2e/`` 单源件。湿实验
由替身代替：soft_sensor 纯度真值在推荐条件下求值 + 种子化测量噪声；台账走 CSV 往返
（bench 扮 agent，只走正常序列）。质量下限随单源件冻结（首跑标定值随件记录）；越限自证经
``BENCH_FLOOR_BUMP`` 把建模下限抬过标定值（选择性触发）。
"""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas
import pytest

pytestmark = pytest.mark.e2e

_COMPUTE = ("run_hpo", "final_train_test")
_LEDGER_TAIL = ["measured_value", "status", "attribution", "label", "source", "replicate_of"]


@pytest.fixture(scope="module")
def chain(
    mflowy_cli_factory,
    e2e_params,
    example_data,
    example_generator,
    final_run,
    bo_params,
    data_open,
    modeling_open,
    modeling_train,
    compute_run,
    run_artifact,
    bo_trials,
    tmp_path_factory,
):
    """模块级真跑台：子进程调用器 + 自带追踪库 + 三段单源件 + 真值公式 + 跨包调用骨架。"""
    flow = e2e_params("soft_sensor", "full_flow")
    clean = e2e_params("soft_sensor", flow["clean_session"])
    generator = example_generator("soft_sensor")
    root = tmp_path_factory.mktemp("full_flow")
    return SimpleNamespace(
        cli=mflowy_cli_factory(root, MLFLOW_TRACKING_URI=f"sqlite:///{root / 'mlflow.db'}"),
        final_run=final_run,
        open_clean=data_open,
        open_modeling=modeling_open,
        train=modeling_train,
        compute_run=compute_run,
        artifact=run_artifact,
        trials=bo_trials,
        truth=generator.purity_truth,
        noise_sigma=generator.MEASUREMENT_NOISE_SIGMA,
        root=root,
        flow=flow,
        clean=clean,
        model=e2e_params("soft_sensor", flow["modeling_session"]),
        bo=bo_params,
        data=example_data("soft_sensor", rows=clean["rows"], root=root),
    )


def _ledger_columns(schema: list[str]) -> list[str]:
    """推荐台账列序（#181 R1）：trial / round / 特征列 / 回填与审计列——零预测列族。"""
    return ["trial", "round", *schema, *_LEDGER_TAIL]


def _modeling_floor(model: dict) -> float:
    """建模下限：单源件冻结值。越限自证（选择性触发）经 ``BENCH_FLOOR_BUMP`` 抬限——须是高于
    冻结值的数值（只能抬不能降；坏值 fail-loud 带用法）。"""
    frozen = model["floor"]
    if "BENCH_FLOOR_BUMP" not in os.environ:
        return frozen
    raw = os.environ["BENCH_FLOOR_BUMP"]
    try:
        bumped = float(raw)
    except ValueError:
        raise ValueError(
            f"BENCH_FLOOR_BUMP={raw!r} 须为数值（如 0.99）——把建模下限抬过冻结值 {frozen}，自证下限会咬人"
        ) from None
    assert bumped > frozen, f"BENCH_FLOOR_BUMP={bumped} 未高于冻结值 {frozen}——越限自证只能抬限"
    return bumped


# ── clean 段：主会话 + 弃局旁支 ─────────────────────────────────────────────


def _apply_fill(chain, anchor: str) -> dict:
    step = chain.clean["apply"]
    return chain.cli.json(
        "data_apply",
        observation_json=anchor,
        action=step["action"],
        finding_ids=step["finding_ids"],
        reason=step["reason"],
        params=step["params"],
    )


def _high_null(observation: dict) -> list[str]:
    return [p["finding_id"] for p in observation["biz"]["problems"] if p["finding_id"].startswith("high_null")]


@pytest.fixture(scope="module")
def cleaned(chain) -> SimpleNamespace:
    """clean 段：主会话 load_or_start → observe → apply → rollback → 再 apply → finish；
    弃局走一次性旁支会话。"""
    cli = chain.cli
    anchor = chain.open_clean(cli, chain.data, chain.clean)["observation_json"]
    seen = cli.json("data_observe", observation_json=anchor)  # 观测后再决策
    first = _apply_fill(chain, anchor)
    restored = cli.json("data_rollback", observation_json=anchor, to_version=chain.clean["rollback_to_version"])
    second = _apply_fill(chain, anchor)
    finished = cli.json("data_finish", observation_json=anchor, **chain.clean["finish"])
    side = chain.open_clean(cli, chain.data, chain.clean)["observation_json"]  # 一次性旁支：只验证弃局入口
    ack = cli.json("data_abandon", observation_json=side, reason="一次性旁支会话：验证弃局入口")
    return SimpleNamespace(
        anchor=anchor,
        seen=seen,
        first=first,
        restored=restored,
        second=second,
        finished=finished,
        ack=ack,
        side=cli.json("data_observe", observation_json=side),
        main=cli.json("data_observe", observation_json=anchor),
        final_path=finished["deliverables"]["final_path"],
    )


def test_clean_segment_versions_the_frame_and_exports_the_plan(chain, cleaned):
    """清洗工具串到收局：开局观测给出缺陷与动作面，apply 升质，一步回滚把版本与 ΔΦ 一起退回，
    再 apply 后收局——终态帧与可重放计划落盘。"""
    step = chain.clean["apply"]

    assert _high_null(cleaned.seen) == step["finding_ids"]  # 观测面给出待补的传感器故障缺失
    assert step["action"] in cleaned.seen["actions"]  # 动作面含可执行的填补算子
    assert cleaned.first["biz"]["v"] == 1 and cleaned.first["validation"]["reward"] > 0  # 填补升质
    assert _high_null(cleaned.first) == []
    assert cleaned.restored["biz"]["v"] == 0 and _high_null(cleaned.restored) == step["finding_ids"]
    assert cleaned.restored["validation"]["reward"] == -cleaned.first["validation"]["reward"]
    assert cleaned.second["biz"]["v"] == 2
    assert cleaned.finished["accepted"] is True
    frame = pandas.read_parquet(cleaned.final_path)
    assert int(frame[step["params"]["cols"]].isna().sum().sum()) == 0  # 终态帧落盘，缺失已填补
    assert cleaned.finished["deliverables"]["plan_yaml"].lstrip().startswith("- load__file:")  # 可重放计划


def test_clean_abandon_closes_only_the_side_session(cleaned):
    assert cleaned.ack["abandoned"] is True
    assert cleaned.side["validation"]["abandoned"] is True and cleaned.side["validation"]["finished"] is False
    main = cleaned.main["validation"]  # 主会话不受旁支弃局影响
    assert main["finished"] is True and main["abandoned"] is False


# ── modeling 段：回归会话走到收局 ───────────────────────────────────────────


@pytest.fixture(scope="module")
def delivered(chain, cleaned) -> SimpleNamespace:
    """modeling 段：开局（显式 task）→ 配置编辑 → run_hpo → final_train_test → 收局。
    ``u_inner`` 读 ``modeling_observe`` 的 ``biz.board``；终训 run_id 经 ``final_run``。"""
    cli = chain.cli
    anchor = chain.open_modeling(cli, cleaned.final_path, chain.model)["observation_json"]
    responses = chain.train(cli, anchor, chain.model["actions"])
    board = cli.json("modeling_observe", observation_json=anchor)["biz"]["board"]
    run = chain.final_run(cli, anchor)
    report = chain.root / "report.pdf"
    report.write_bytes(b"%PDF-1.4")
    finished = cli.json("modeling_finish", observation_json=anchor, pdf=str(report))
    return SimpleNamespace(anchor=anchor, responses=responses, board=board, run=run, finished=finished)


def test_modeling_segment_reaches_delivery_above_the_quality_floor(chain, delivered):
    """回归会话走通至收局：配置编辑零步费、计算动作吃步，u_inner / u（同尺：R²）过建模下限。"""
    actions = chain.model["actions"]
    floor = _modeling_floor(chain.model)
    compute = [i for i, action in enumerate(actions) if action["node"] in _COMPUTE]

    assert delivered.responses[compute[0]]["validation"]["steps"] == 1  # 配置编辑零步费，run_hpo 吃第一步
    assert delivered.responses[-1]["validation"]["steps"] == 2
    entry = delivered.board[delivered.run.key]
    assert entry["u_inner"] >= floor, f"u_inner={entry['u_inner']} 越限 {floor}"
    assert entry["u"] >= floor, f"u={entry['u']} 越限 {floor}"
    assert entry["frozen"] is True
    assert delivered.finished["accepted"] is True
    assert delivered.run.key in delivered.finished["deliverables"]  # 执行合同随交付


def test_predict_and_explanation_address_the_final_run(chain, cleaned, delivered, tmp_path):
    """应用面以终训 run_id 各跑一次：predict 逐行出预测表（追踪库工件），explanation 出 SHAP 值表。"""
    cli, target, n_rows = chain.cli, chain.model["target"], chain.flow["predict_rows"]
    rows = tmp_path / "rows.parquet"
    features = pandas.read_parquet(cleaned.final_path).drop(columns=[target])
    features.head(n_rows).to_parquet(rows, index=False)

    proc = cli("predict", "--data", str(rows), "--model", delivered.run.run_id)

    assert f"Predicted: {n_rows} rows" in proc.stdout
    predicted = pandas.read_parquet(chain.artifact(chain.compute_run(cli, proc, "predict"), "prediction.parquet"))
    assert list(predicted.columns) == [target, "y_pred_lo", "y_pred_hi"]  # 点值 + OOF 残差区间
    assert bool(predicted["y_pred_lo"].lt(predicted[target]).all())

    plan = delivered.finished["deliverables"][delivered.run.key]["plan_yaml"]  # 执行合同随交付（工具返回）
    explained = cli(
        "explanation",
        "--modeling-steps",
        plan,
        "--model",
        delivered.run.run_id,
        "--name",
        "e2e-full-flow-explanation",
        "--desc",
        "SHAP",
    )

    assert chain.artifact(chain.compute_run(cli, explained, "shap__explanation"), "shap_values.parquet").is_file()


# ── BO 段：六工具 + 台账 CSV 往返 ───────────────────────────────────────────


def _keyed(candidates: pandas.DataFrame, predicted: pandas.DataFrame) -> pandas.DataFrame:
    """预测表带上 trial 键：预测表按输入行位输出、无行键（行位对齐是 predict 的产品契约，钉在
    model 单工具真跑），行位对齐只此一处，此后一律按 trial join。"""
    assert len(predicted) == len(candidates)
    return pandas.concat([candidates[["trial"]].reset_index(drop=True), predicted.reset_index(drop=True)], axis=1)


def _judge_by_card(scored: pandas.DataFrame, loop: dict) -> tuple[list[int], list[int]]:
    """读卡逐行判 {keep, prune}：硬规则（工艺约束，窄于搜索空间）→ 预测区间与目标带相交。
    回（硬规则违例, 出带）——一个候选只剪一次，出带清单已剔除硬规则违例。"""
    hard = [
        int(trial)
        for trial, row in zip(scored["trial"], scored.to_dict("records"), strict=True)
        if any(not lo <= row[dim] <= hi for dim, (lo, hi) in loop["hard_rules"].items())
    ]
    [band_lo, band_hi] = loop["target_band"]
    off_band = [
        int(trial)
        for trial, lo_, hi_ in zip(scored["trial"], scored["y_pred_lo"], scored["y_pred_hi"], strict=True)
        if (hi_ < band_lo or lo_ > band_hi) and int(trial) not in hard
    ]
    return hard, off_band


class _WetLab:
    """湿实验替身（只做测量）：把纯度真值在推荐条件下求值 + 种子化测量噪声，写回台账的
    measured_value / status，回读回填行所在的台账（对账：status / measured_value 非空 = 回填行）。"""

    def __init__(self, truth, *, sigma: float, seed: int) -> None:
        self._truth = truth
        self._sigma = sigma
        self._noise = np.random.default_rng(seed)

    def measure(self, ledger_path: Path, batch: pandas.DataFrame) -> pandas.DataFrame:
        ledger = pandas.read_csv(ledger_path)
        ledger["measured_value"] = self._truth(
            base=batch["T3"],  # 隐藏床温以 T3 钉值近似（生成器里 T3 = base + 传感器噪声）
            catalyst_age=batch["catalyst_age"],
            pressure=batch["pressure"],
            product_grade=batch["product_grade"],
            feed_flow=batch["feed_flow"],
            noise=self._noise.normal(0.0, self._sigma, len(batch)),
        )
        ledger["status"] = "done"
        ledger.to_csv(ledger_path, index=False)
        return pandas.read_csv(ledger_path)


@pytest.fixture(scope="module")
def rounds(chain, cleaned, delivered, bo_open, bo_tell) -> SimpleNamespace:
    """BO 段：历史开局（清洗终态帧头部）→ 逐轮 ask → 填钉值 → predict → 读卡剪枝 → 多样性收口
    → 推送台账 → 替身写回 → 读回填行、一次 tell → 回写台账（已处理标记）。"""
    cli, bo, loop = chain.cli, chain.bo, chain.flow["bo"]
    target = bo["target_column"]
    history = pandas.read_parquet(cleaned.final_path).drop(columns=[bo["id_column"]]).head(bo["rows"])
    history_path = chain.root / "bo_history" / "history.parquet"
    history_path.parent.mkdir()
    history.to_parquet(history_path, index=False)
    opened = bo_open(cli, history_path, delivered.run.run_id)
    db, schema = Path(opened["study_db"]), opened["feature_schema"]
    pinned = {c: float(history[c].median()) for c in schema if c not in bo["search_space"]}  # 非搜索维钉值
    ledger_columns = _ledger_columns(schema)
    wet_lab = _WetLab(chain.truth, sigma=chain.noise_sigma, seed=loop["measurement"]["seed"])
    process = [target, "y_pred_lo", "y_pred_hi"]  # 预测值是过程工件，不进台账
    done = []
    for number in range(1, loop["rounds"] + 1):
        asked = cli.json("bo_ask", study_db=str(db), n_candidates=loop["ask_factor"] * bo["batch_size"])
        candidates = pandas.read_csv(asked["candidates_csv"])
        for column, value in pinned.items():
            candidates[column] = value
        filled = Path(asked["candidates_csv"]).with_name(f"round_{number:03d}_candidates.parquet")
        candidates.to_parquet(filled, index=False)
        predicted = pandas.read_parquet(
            chain.artifact(
                chain.compute_run(
                    cli, cli("predict", "--data", str(filled), "--model", delivered.run.run_id), "predict"
                ),
                "prediction.parquet",
            )
        )
        scored = candidates.merge(_keyed(candidates, predicted), on="trial")
        hard, off_band = _judge_by_card(scored, loop)
        pruned = [
            cli.json("bo_prune", study_db=str(db), trials=trials, reason=reason)
            for reason, trials in (("hard_rule_violation", hard), ("out_of_band", off_band))
            if trials
        ]
        keep = [int(t) for t in candidates["trial"] if int(t) not in hard and int(t) not in off_band]
        diversity = (
            cli.json("bo_diversity_check", study_db=str(db), candidates=keep, batch_size=bo["batch_size"])
            if len(keep) > bo["batch_size"]
            else None
        )
        selected = diversity["selected"] if diversity else keep
        batch = scored.loc[scored["trial"].isin(selected)]
        # 台账往返（#181 R1）：推送 → 替身写回 measured_value / status → 读回填行、一次 tell → 回写 label / source
        ledger_path = db.parent / f"round_{number:03d}.csv"
        batch.drop(columns=process).assign(round=number).reindex(columns=ledger_columns).to_csv(
            ledger_path, index=False
        )
        ledger = wet_lab.measure(ledger_path, batch)
        labels = [  # 判定标签：predict 复算 ŷ → 按卡容差判（正常序列 = close）
            "close" if abs(y - value) <= loop["label_tolerance"] else "severe_mismatch"
            for y, value in zip(batch[target], ledger["measured_value"], strict=True)
        ]
        rows = [
            {
                "trial": int(trial),
                "status": status,
                "measured_value": float(value),
                "label": label,
                "round": number,
                "conditions": pinned,
            }
            for (trial, status, value), label in zip(
                zip(ledger["trial"], ledger["status"], ledger["measured_value"], strict=True), labels, strict=True
            )
        ]
        told = bo_tell(cli, db, rows)
        ledger = ledger.assign(label=labels, source="recommended")  # 回写台账（已处理标记）
        ledger.to_csv(ledger_path, index=False)
        done.append(
            SimpleNamespace(
                asked=asked,
                hard=hard,
                off_band=off_band,
                pruned=pruned,
                keep=keep,
                diversity=diversity,
                selected=selected,
                ledger=ledger,
                told=told,
            )
        )
    return SimpleNamespace(opened=opened, db=db, schema=schema, rounds=done, warm_best=float(history[target].max()))


def test_bo_segment_opens_from_history_and_walks_the_ledger(chain, rounds):
    """BO 六工具串成推荐回路：候选 csv → 读卡剪枝 → 多样性 → 台账 CSV 往返 → tell；只走正常序列。"""
    bo, loop = chain.bo, chain.flow["bo"]

    assert rounds.opened["action"] == "init" and rounds.opened["n_history"] == bo["rows"]
    assert bo["target_column"] not in rounds.schema and set(bo["search_space"]) <= set(rounds.schema)
    search = list(bo["search_space"])
    for done in rounds.rounds:
        assert done.asked["n_asked"] == loop["ask_factor"] * bo["batch_size"]
        assert 0 < len(done.selected) <= bo["batch_size"]
        # 批内零重复（#193 宽松下限；连续维采样 + 在途避让下的采样器不变量）
        assert done.ledger[search].drop_duplicates().shape[0] == len(done.ledger)
        assert sorted(t for response in done.pruned for t in response["pruned"]) == sorted(done.hard + done.off_band)
        if done.diversity is not None:
            assert sorted([*done.diversity["selected"], *done.diversity["rejected"]]) == done.keep
            assert len(done.diversity["selected"]) == bo["batch_size"]
        assert done.told["told"] == [
            {"trial": int(trial), "status": "done", "state": "COMPLETE"} for trial in done.ledger["trial"]
        ]
        assert "signal" not in done.told  # 推荐均接近预测：批末信号检查未触发（静默）
        assert set(done.ledger["label"]) == {"close"}
        assert bool(done.ledger["source"].eq("recommended").all())  # 回写台账（已处理标记）
    assert any(done.hard or done.off_band for done in rounds.rounds)  # 剪枝在链上真实发生
    assert any(done.diversity is not None for done in rounds.rounds)  # 多样性收口在链上真实发生


def test_bo_recommendations_reach_the_quality_floor(rounds):
    """宽松下限（#193）：末轮累计最优 ≥ warm-up 最优（批内零重复已在上一条钉住）。"""
    best = max(float(done.ledger["measured_value"].max()) for done in rounds.rounds)

    assert best >= rounds.warm_best, f"末轮累计最优 {best:.3f} < warm-up 最优 {rounds.warm_best:.3f}"


def test_exported_dataset_carries_only_complete_trials(chain, rounds, tmp_path):
    output = tmp_path / "dataset.parquet"

    out = chain.cli.json("bo_export_dataset", study_db=str(rounds.db), output_path=str(output))

    states = [t.state for t in chain.trials(rounds.db).values()]
    told = sum(len(done.ledger) for done in rounds.rounds)
    assert out["n_rows"] == states.count("COMPLETE")  # 只含 COMPLETE：与盘上 study 的 COMPLETE 数对账
    assert out["n_rows"] == rounds.opened["n_history"] + told  # = 历史行 + 回填行
    assert "PRUNED" in states and out["n_rows"] < len(states)  # 被剪的候选在 study 里、不在数据集里
    assert int(pandas.read_parquet(output)["round"].notna().sum()) == told  # 回填行带轮次
