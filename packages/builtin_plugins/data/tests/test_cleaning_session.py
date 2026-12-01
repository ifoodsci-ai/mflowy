"""清洗 POMDP 会话引擎契约:apply/snapshot/rollback + 观测 + 决策日志 + 预算。

环境面(转移/观测/奖励)在引擎;π 在调用方(agent 经 CLI 工具驱动)——检测与修复
分离、内生质量奖励、never_drop 守卫、目标列禁改。#89 上壳后响应 = Observation/
FinishVerdict 模型；盘上 = observation.json + decision.log（单记录版本树）。
#113/#117：菜单退役——π 读观测（observe 幂等只读）+ 词表自构动作。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mflowy.data import session as cs
from mflowy.data.session import CleaningSession, current_df
from mflowy.driver.pomdp import FinishVerdict, Observation


@pytest.fixture
def sessions_root(tmp_path, monkeypatch):
    from mflowy.utils.path import pin_task_dir, reset_task_dir

    token = pin_task_dir(str(tmp_path))  # #207 锚定链：会话根 = anchor/clean_sessions
    # ②片起 apply 走单步流 DAG（mlflow 观测/血缘）——隔离到 tmp sqlite，不碰用户库
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/tracking.db")
    yield tmp_path / "clean_sessions"
    reset_task_dir(token)


def _obs(sessions_root, observation_json) -> dict:
    """盘上观测投影（JSON 面——与域内模型面互证）。"""
    return json.loads(Path(observation_json).read_text(encoding="utf-8"))


def _log(sessions_root, observation_json) -> list:
    """盘上决策日志全量（append-only 事实流）。"""
    return [
        json.loads(line)
        for line in (Path(observation_json).parent / "decision.log").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.fixture
def dirty_csv(tmp_path) -> str:
    n = 80
    rng = np.random.default_rng(5)
    pct = rng.uniform(0, 100, n)
    df = pd.DataFrame(
        {
            "sid": [f"s{i:03d}" for i in range(n)],
            "x1": rng.normal(size=n),
            "hole": np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n)),
            "pct": [f"{v:.1f}%" for v in pct],
            "target": 0.05 * pct + rng.normal(scale=0.1, size=n),
        }
    )
    path = tmp_path / "dirty.csv"
    pd.concat([df, df.head(6)]).to_csv(path, index=False)
    return str(path)


CARD = {
    "target": "target",
    "id_columns": ["sid"],
    "unit_hints": {"pct": "%"},
}


def test_session_lifecycle_stdout_pure(sessions_root, dirty_csv, capsys):
    """M7：会话全生命周期零 stdout——stdout 是 CLI 的业务数据通道。

    start/observe/apply/rollback/finish 全走 _detect_all（观测通道）；detect
    算子去 print（见 tests/detect/test_channel_purity.py）后，引擎路径任何
    一步都不得向真实流泄漏回显。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    assert capsys.readouterr().out == ""

    CleaningSession().observe(observation_json)
    assert capsys.readouterr().out == ""

    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")
    assert capsys.readouterr().out == ""

    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    assert capsys.readouterr().out == ""

    CleaningSession().rollback(observation_json, to_version=0)
    assert capsys.readouterr().out == ""

    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    assert capsys.readouterr().out == ""

    r = CleaningSession().finish(observation_json)
    assert isinstance(r, FinishVerdict)
    assert capsys.readouterr().out == ""
    assert "plan_yaml" in r.deliverables  # 纯净之外，业务交付物照常


def test_start_session_snapshots_and_scores(sessions_root, dirty_csv):
    """start:v0 快照 + 初始错误清单 + 质量分 + DomainCard 落位（prior 冻结面）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)

    assert observation_json
    assert (Path(observation_json).parent / "v0.parquet").exists()
    assert s.biz["v"] == 0
    assert s.biz["defects"].get("high_null", 0) >= 1
    assert s.biz["defects"].get("duplicate", 0) >= 1
    assert 0.0 <= s.biz["quality"]["score"] < 1.0
    assert s.biz["quality"]["info_loss"] is None  # 初始无基线损失
    assert s.prior is not None  # 冻结卡必在
    assert s.prior["target"] == "target"  # 冻结卡进 prior
    assert s.validation.reward is None and s.validation.steps == 0


def test_apply_action_improves_quality_and_logs(sessions_root, dirty_csv):
    """apply fill_median:缺失清除、质量上升、决策日志记账、目标列不被捏造。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)

    r = CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")

    assert r.biz["v"] == 1
    assert r.biz["quality"]["score"] > s.biz["quality"]["score"]
    assert r.biz["defects"].get("high_null", 0) == 0
    # 决策日志 (s,a,r,s')——单记录版本树（v/file/sha 与走法同条）
    log = _log(sessions_root, observation_json)
    assert len(log) == 1
    assert log[0]["clean_op"] == "fill_median" and log[0]["v"] == 1
    assert log[0]["intent"] == "fix" and log[0]["reason"] == "测试决策"
    assert log[0]["quality_before"] < log[0]["quality_after"]
    assert log[0]["diff"]["cols_added"] == []  # 单一副作用:fill 只填值,不捆绑指示列
    assert r.validation.recent_decisions[-1]["clean_op"] == "fill_median"  # 观测投影 = 日志尾
    # 目标列守卫:值不被填充/修改
    df = current_df(observation_json)
    raw = pd.read_csv(dirty_csv)
    assert set(df["target"]) <= set(raw["target"])


def test_failed_apply_eats_step(sessions_root, dirty_csv):
    """失败吃步（#225 裁定 3，取代 #234「失败恒免费」——两域同生效）：清洗域
    全动作计数，失败 apply 同样吃步 + 失败决策日志条目（r=None、错误入 note），
    不落版本（v 不动——body 半改内存态丢弃）。

    不确定动作的试探面 = 「提交 → 吃步 s′ → 负 reward 即 rollback」（全量真值
    决策，试错价格明确 = 一步预算），不再有样本预览。
    """
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)

    # ②片起转移走单步流 DAG——节点异常聚合进 DAGResult.error（类型归一，消息保留）
    with pytest.raises((ValueError, RuntimeError), match="不在数据框中"):
        CleaningSession().apply(observation_json, "drop_cols", {"cols": ["nope"]}, reason="测试决策")

    log = _log(sessions_root, observation_json)
    assert len(log) == 1  # 失败尝试进决策日志（审计面记录每次尝试）
    assert log[0]["action"] == "drop_cols" and log[0]["failed"] is True and log[0]["r"] is None
    assert "不在数据框中" in log[0]["note"]

    r = CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    assert r.validation.steps == 2  # 失败尝试同样吃步
    assert r.biz["v"] == 1  # 失败尝试不落版本
    assert len(_log(sessions_root, observation_json)) == 2


def test_observation_computed_once_per_state(sessions_root, dirty_csv, monkeypatch):
    """L1 状态同一性：同指纹状态的观测不重算——纯函数备忘录化。

    同态重复的调用点：apply-before 复用上一步 after / finish（含幂等重入）复用
    终态；observe 读盘上投影零检测。计数探针打在算子组合点（detect_missing
    每次全量计算恰好被调一次）；start + 2×apply + observe + 2×finish 覆盖
    3 个不同状态 → 恰好 3 次计算，而非每次调用全量重算的 7 次。
    """
    calls = {"n": 0}
    real = cs.detect_missing

    def counting(load):
        calls["n"] += 1
        return real(load=load)

    monkeypatch.setattr(cs, "detect_missing", counting)
    # memo 已盘上化（#235：随会话目录锚定）——本测新会话即新 memo，无需跨测试隔离

    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)  # state₀ 计算 → 1
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")  # before 命中 + state₁ 计算 → 2
    CleaningSession().apply(
        observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策"
    )  # before 命中 + state₂ 计算 → 3
    CleaningSession().observe(observation_json)  # 读投影零检测 → 3
    CleaningSession().finish(observation_json, preview=True)  # 命中 state₂ → 3
    CleaningSession().finish(observation_json)  # 幂等路径命中 state₂ → 3

    assert calls["n"] == 3


def test_apply_rejects_non_clean_node(sessions_root, dirty_csv):
    """动作必须出自 clean 词表——越表 fail-loud；finish 伪动作显式拒绝。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)

    with pytest.raises(ValueError, match="clean"):
        CleaningSession().apply(observation_json, "profile", {}, reason="测试决策")
    with pytest.raises(ValueError, match="clean"):
        CleaningSession().apply(observation_json, "no_such_node", {}, reason="测试决策")
    with pytest.raises(ValueError, match="操作面"):
        CleaningSession().apply(observation_json, "finish", {}, reason="测试决策")  # #89：finish 提议走 clean_finish


def test_apply_import_failure_propagates_not_misdiagnosed(sessions_root, dirty_csv, monkeypatch):
    """词表内动作的导入失败（装了但缺依赖）原音透传——不误诊为「不在 clean 词表」。

    仅 CatalogMiss 触发 miss 改写；裸 ModuleNotFoundError 是导入失败，改写会诱导
    用户换动作名而非装依赖。
    """

    def _boom(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'fancydep'", name="fancydep")

    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    monkeypatch.setattr(cs, "get_node", _boom)
    with pytest.raises(ModuleNotFoundError, match="fancydep"):
        CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")


def test_apply_refuses_unavailable_node_before_consuming_step(sessions_root, dirty_csv, monkeypatch):
    """#261：不可用的 clean 节点在吃步之前被拒——NodeUnavailable 带原生原因，步数不动
    （预检在 apply_ctx 之前，恒免费）。"""
    import mflowy.driver.discover as discover_mod
    from mflowy.driver.discover import Resolved
    from mflowy.driver.node import NodeUnavailable

    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    real = discover_mod._DEFAULT_CATALOG
    missing = ModuleNotFoundError("No module named 'fancydep'", name="fancydep")

    class _FillMedianUnavailable:  # adapter 缝位替身：只改 fill_median 的解析结果，其余委托真目录
        def node(self, key):
            if key == "clean__fill_median":
                return Resolved(real.node(key).node, missing)
            return real.node(key)

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _FillMedianUnavailable())
    with pytest.raises(NodeUnavailable) as ei:
        CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    assert ei.value.unavailable == {"clean__fill_median": missing}
    assert CleaningSession().observe(observation_json).validation.steps == 0


def test_rollback_restores_version(sessions_root, dirty_csv):
    """rollback:v1 回 v0,质量与缺陷复原（指针回拨——工件与日志不可篡改）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    after = CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")

    r = CleaningSession().rollback(observation_json, to_version=0)

    assert r.biz["v"] == 0
    assert r.biz["quality"]["score"] == pytest.approx(s.biz["quality"]["score"])
    assert r.biz["defects"].get("high_null", 0) >= 1
    assert after.biz["v"] == 1
    # append-only：rollback 是记录不是删行
    log = _log(sessions_root, observation_json)
    assert [e.get("clean_op", e.get("action")) for e in log] == ["fill_median", "rollback"]


def test_rollback_to_abandoned_branch_keeps_artifacts(sessions_root, dirty_csv):
    """#89 M5 语义：回滚后重跑不覆写弃分支——版本号永不复用、工件永存可回。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")  # v1
    CleaningSession().rollback(observation_json, to_version=0)  # 弃 v1 分支
    r = CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")  # 新走法 → v2（不覆写 v1）

    assert r.biz["v"] == 2
    assert (Path(observation_json).parent / "v1.parquet").exists()  # 弃分支工件在盘
    assert {e["v"] for e in _log(sessions_root, observation_json) if "v" in e} == {1, 2}
    back = CleaningSession().rollback(observation_json, to_version=1)  # 弃分支可回（append-only 红利）
    assert back.biz["v"] == 1


def test_observe_is_idempotent_zero_side_effect_read(sessions_root, dirty_csv):
    """#117 observe：幂等只读零转移——回最近转移的观测本身，盘上零变化（续局锚点）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    r = CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    disk = {p.name: p.read_bytes() for p in Path(observation_json).parent.iterdir() if p.is_file()}

    o1 = CleaningSession().observe(observation_json)
    o2 = CleaningSession().observe(observation_json)

    assert isinstance(o1, Observation) and o1 == o2 == r  # 幂等：同态同观测
    assert {p.name: p.read_bytes() for p in Path(observation_json).parent.iterdir() if p.is_file()} == disk


def test_observation_carries_column_evidence(sessions_root, dirty_csv):
    """菜单退役后证据居所 = 观测：列画像带 dtype 族与数值分布读数（稳健档 vs 正态档的
    选择基于读数而非标签——原 fill 候选的 col_shape 证据上浮到观测常驻面）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    cols = s.biz["columns"]

    assert cols["hole"]["family"] == "numeric" and cols["sid"]["family"] == "categorical"
    stats = cols["hole"]
    assert {"skew", "q1", "q2", "q3", "var"} <= set(stats)
    assert stats["q1"] <= stats["q2"] <= stats["q3"]


def test_freshness_stats_evaluated_at_apply(sessions_root, tmp_path):
    """载荷求值时序:先 cap_iqr 后 fill_mean,填充值来自 cap 后状态(17.875 ≠ 原始均值 26.5)。

    手算:x=[1,2,3,100] → Q1=1.75、Q3=27.25 → 上栅栏 65.5 → cap 后均值 (1+2+3+65.5)/4=17.875。
    """
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 100.0, None]})
    path = tmp_path / "fresh.csv"
    df.to_csv(path, index=False)

    observation_json, s = CleaningSession().load_or_start(file_path=str(path), prior={})
    CleaningSession().apply(observation_json, "cap_iqr", {"cols": ["x"], "k": 1.5}, reason="测试决策")
    r = CleaningSession().apply(observation_json, "fill_mean", {"cols": ["x"]}, reason="测试决策")

    df2 = current_df(observation_json)
    assert df2["x"].iloc[4] == pytest.approx(17.875)
    assert df2["x"].iloc[4] != pytest.approx(26.5)  # 若参数在观测期烙定均值则会得到污染值
    assert r.biz["defects"].get("high_null", 0) == 0


def test_whitebox_loop_covers_load_hygiene(sessions_root, tmp_path):
    """load 中间件三黑盒动作的白盒回路（detect→π 自构→apply）：

    相一：全空行(empty_row)与全空列(missing 1.0)同屏可见;常量列因空行在场
    (nunique(dropna=False) 把 NaN 计为一个值)暂不报——中间件的内部执行顺序
    (先删空行再判常量)变成显式的 POMDP 两步。
    相二：删空行后 const 列的常量缺陷浮现。
    """
    df = pd.DataFrame(
        {
            "sid": [f"s{i}" for i in range(10)],
            "x": [float(i) for i in range(10)],
            "const": [3.0] * 10,
            "dead": [np.nan] * 10,
        }
    )
    df.loc[len(df)] = [None] * 4  # 1 条全空行
    path = tmp_path / "hygiene.csv"
    df.to_csv(path, index=False)

    observation_json, s = CleaningSession().load_or_start(file_path=str(path), prior={"id_columns": ["sid"]})
    problems = s.biz["problems"]
    assert {p["defect_type"] for p in problems} >= {"empty_row", "high_null"}  # 同屏可见
    assert "dead" in {p["column"] for p in problems if p["defect_type"] == "high_null"}
    assert "const" not in {p["column"] for p in problems if p["defect_type"] == "constant_col"}  # 空行未删,常量未浮现

    r = CleaningSession().apply(observation_json, "drop_missing_rows", {"how": "all"}, reason="测试决策")
    assert "const" in {p["column"] for p in r.biz["problems"] if p["defect_type"] == "constant_col"}


def test_budget_stops_apply(sessions_root, dirty_csv):
    """预算(max_steps)耗尽 → apply 拒绝并给出终止信号。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD, max_steps=1)
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")

    with pytest.raises(RuntimeError, match="预算"):
        CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")


def test_real_responses_are_contract_models(sessions_root, dirty_csv):
    """#30/#89 合规：真实响应即契约模型（封闭、可往返）——结构等价从对账升级为
    类型同一（clean 会话 = 会话 SDK 的活参考实现）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    assert isinstance(s, Observation)
    assert Observation.model_validate(s.model_dump()) == s  # 封闭模型往返

    assert isinstance(CleaningSession().observe(observation_json), Observation)

    r = CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    assert isinstance(r, Observation) and r.validation.reward is not None
    rb = CleaningSession().rollback(observation_json, to_version=0)
    assert isinstance(rb, Observation)

    rej = CleaningSession().finish(observation_json, min_quality=0.999)  # 拒收路
    assert isinstance(rej, FinishVerdict) and rej.accepted is False and rej.reason
    acc = CleaningSession().finish(observation_json)  # accepted 路
    assert isinstance(acc, FinishVerdict) and acc.accepted is True


def test_abandon_terminalizes_session(sessions_root, dirty_csv):
    """#30 弃局：abandon 终态化——ack 回执、决策日志追加 abandon 记录、观测带终态旗、
    动作/收局面关闭。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")

    ack = CleaningSession().abandon(observation_json, reason="改卡重开")

    assert ack == {"observation_json": observation_json, "abandoned": True, "reason": "改卡重开", "steps": 1}
    obs = _obs(sessions_root, observation_json)
    assert obs["validation"]["abandoned"] is True
    log = _log(sessions_root, observation_json)
    assert log[-1]["action"] == "abandon" and log[-1]["reason"] == "改卡重开"  # 审计进日志
    assert len(log) == 2  # apply + abandon——决策历史保留
    assert CleaningSession().observe(observation_json).validation.abandoned is True  # 终态照常可观测
    with pytest.raises(RuntimeError, match="终态"):
        CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    with pytest.raises(RuntimeError, match="终态"):
        CleaningSession().rollback(observation_json, to_version=0)  # 弃局承诺保留版本树——不可截断
    with pytest.raises(RuntimeError, match="不可收局"):
        CleaningSession().finish(observation_json)  # 弃局不可复活（终态互斥不变式）


def test_finish_reentry_recovers_deliverables(sessions_root, dirty_csv):
    """#30 review 裁定：已收局重入 finish = 幂等重导出（π 丢包自愈），弃局不可复活。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")

    first = CleaningSession().finish(observation_json)
    again = CleaningSession().finish(observation_json)  # 响应丢失后的重试
    assert isinstance(first, FinishVerdict) and isinstance(again, FinishVerdict)

    assert again.accepted is True
    assert again.deliverables == first.deliverables  # 幂等：同一 plan 与终态路径
    assert len(_log(sessions_root, observation_json)) == 2  # 双 commit 不可能——单条 finish 记录


def test_rollback_blocked_at_terminal(sessions_root, dirty_csv):
    """终态不可回滚——版本树是审计面（弃局承诺保留、收局后重放对账依赖完整树）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")
    CleaningSession().finish(observation_json)
    with pytest.raises(RuntimeError, match="终态"):
        CleaningSession().rollback(observation_json, to_version=0)


def test_abandon_after_finish_raises(sessions_root, dirty_csv):
    """已收局不可弃（终态互斥——壳的牙）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().finish(observation_json)
    with pytest.raises(RuntimeError, match="已终态"):
        CleaningSession().abandon(observation_json)


def test_start_reward_none_digest_present(sessions_root, dirty_csv):
    """#30 显式化：start 响应 reward=None（无转移）+ digest 在场（= v0 记录 digest）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    assert s.validation.reward is None
    assert s.biz["digest"] == s.biz["v0"]["digest"]


def test_apply_reward_equals_delta_quality(sessions_root, dirty_csv):
    """#30 显式化：apply 响应 reward = ΔΦ（决策记录 after−before 上浮为显式键，舍入 4 位）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    r = CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    rec = _log(sessions_root, observation_json)[-1]
    assert r.validation.reward == pytest.approx(round(rec["quality_after"] - rec["quality_before"], 4))
    assert r.biz["digest"] != s.biz["digest"]  # 状态已转移
    assert r.biz["digest"] == rec["s_next"]


def test_rollback_reward_is_recovery_delta(sessions_root, dirty_csv):
    """#30 显式化：rollback 响应 reward = 恢复 ΔΦ——撤销改进为负、no-op 回滚恰为零。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    r = CleaningSession().rollback(observation_json, to_version=0)
    assert r.validation.reward is not None and r.validation.reward < 0  # 撤掉一次质量改进
    assert r.biz["digest"] == s.biz["digest"]  # 回到 v0 状态

    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")  # 回到 v1
    noop = CleaningSession().rollback(observation_json, to_version=1)  # 回滚到当前版本 = 零转移
    assert noop.validation.reward == 0.0


def test_observe_after_finish_reports_terminal(sessions_root, dirty_csv):
    """#117 观测不是动作：收局后 observe 照常回观测（finished 旗）——与 apply 的终态拒绝互补。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    assert CleaningSession().observe(observation_json).validation.finished is False
    CleaningSession().finish(observation_json)
    assert CleaningSession().observe(observation_json).validation.finished is True


def test_version_artifact_sha_in_records(sessions_root, dirty_csv):
    """#60 工件溯源：各版本记录 artifact_sha256 = 版本 parquet 的 sha256（版本内容
    地址单键）；事后可对盘上工件独立复验；内容变 → sha 变；同数据两开局 →
    v0 sha 一致（确定性，重放对账的地基）。"""
    from mflowy.utils.file import sha256_of

    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    assert s.biz["v0"]["artifact_sha256"] == sha256_of(Path(observation_json).parent / "v0.parquet")

    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    rec = _log(sessions_root, observation_json)[0]
    assert rec["artifact_sha256"] == sha256_of(Path(observation_json).parent / "v1.parquet")
    assert rec["artifact_sha256"] != s.biz["v0"]["artifact_sha256"]  # 内容变 → 地址变

    observation_json, s2 = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    assert s2.biz["v0"]["artifact_sha256"] == s.biz["v0"]["artifact_sha256"]  # 同数据同地址


def test_finish_preview_zero_side_effects(sessions_root, dirty_csv):
    """#30 preview：零副作用只读探针——观测无 mutation、不导出 plan、θ 门不生效、会话可继续 apply。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")
    obs_before = _obs(sessions_root, observation_json)

    r = CleaningSession().finish(observation_json, preview=True, min_quality=0.999)
    assert isinstance(r, FinishVerdict)  # #235 收编：preview 同为裁决面（手拼 dict 退役）

    assert r.accepted is True and r.reason is None  # 探针非裁决（θ 门不生效）
    assert r.terminal_utility["preview"] is True and "skill" in r.terminal_utility
    assert r.terminal_utility["final_quality"]["score"] > 0  # 键名与真收局对齐
    assert r.deliverables == {}  # 不导出
    assert _obs(sessions_root, observation_json) == obs_before  # 零 mutation（finished 仍 False）
    r2 = CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")  # 会话仍活
    assert r2.biz["v"] == 2


def test_finish_terminal_utility_top_level(sessions_root, dirty_csv):
    """#30 升顶：terminal_utility 顶层键，拒收/accepted 两路一致（值域域定 payload）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    rej = CleaningSession().finish(observation_json, min_quality=0.999)
    assert isinstance(rej, FinishVerdict)
    assert rej.accepted is False and rej.reason
    assert set(rej.terminal_utility) >= {"task", "metric", "skill", "final_quality", "final_report", "steps"}

    acc = CleaningSession().finish(observation_json)  # 拒收后无门重收
    assert isinstance(acc, FinishVerdict)
    assert acc.accepted is True
    assert acc.terminal_utility == rej.terminal_utility  # 同终态同 U（seed 固定）


def test_finish_exports_plan_and_final(sessions_root, dirty_csv):
    """finish:导出清洗计划(可重放全链 flow)+ 终态 df + 全程报告。

    #89：计划从 Conf 经 flow_to_yaml 单源序列化（apply 与导出同构）；头部带
    load 节点——Builder 可独立重放（见 test_finish_plan_replays）。
    """
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")

    r = CleaningSession().finish(observation_json)
    assert isinstance(r, FinishVerdict)

    assert "- load__file:" in r.deliverables["plan_yaml"]
    assert "- clean__drop_duplicate:" in r.deliverables["plan_yaml"]
    assert "自动清洗-1" in r.deliverables["plan_yaml"]
    assert "clean__fill_median" in r.deliverables["plan_yaml"]
    from pathlib import Path

    assert Path(r.deliverables["final_path"]).exists()
    assert r.terminal_utility["steps"] == 2


def _replay_plan(plan_yaml: str, tmp_path) -> pd.DataFrame:
    """计划重放（data→driver 接缝）：plan_yaml → Builder 全量执行，回终节点 df。"""
    from mflowy.driver.builder import Builder
    from mflowy.utils.path import reset_task_dir, set_task_dir

    yml = tmp_path / "replay.yaml"
    yml.write_text("name: clean_replay\ndescription: 清洗终态计划重放\nflow:\n" + plan_yaml, encoding="utf-8")
    token = set_task_dir(yml)
    try:
        result = Builder(str(yml)).build().run()
    finally:
        reset_task_dir(token)
    assert result.status == "finished", result.error
    return result.runs[-1].value


def _artifact_sha(sessions_root, observation_json, v: int) -> str:
    return next(e["artifact_sha256"] for e in _log(sessions_root, observation_json) if e.get("v") == v)


def test_finish_plan_replays(sessions_root, dirty_csv, tmp_path):
    """接缝（data→driver）：finish 的 plan_yaml → Builder 全量执行 finished。

    与 model 侧 test_finish_plan_replays 对称——"会话终态 = 可独立重放 DAG"
    的双向兑现；计划头部 load 节点由 finish 生成端补全（缺它则 valid 门拦截）。
    mlflow 由 sessions_root 夹具隔离到 tmp sqlite（Builder 尾链 run 生命周期真实落库）。
    """
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")
    r = CleaningSession().finish(observation_json)
    assert isinstance(r, FinishVerdict)
    assert r.accepted and "- load__file:" in r.deliverables["plan_yaml"]

    replayed = _replay_plan(r.deliverables["plan_yaml"], tmp_path)

    # 对账（#30）：重放终态 ≡ 会话终态快照——CAS 闭合，重放 df 的内存指纹直接对
    # 决策日志尾记录的版本工件 sha（同值不同路径：buffer 序列化 vs 盘上文件）
    last_apply = [e for e in _log(sessions_root, observation_json) if "v" in e][-1]
    assert cs._fingerprint(replayed) == last_apply["artifact_sha256"]


def test_finish_plan_after_jump_back_to_abandoned_branch(sessions_root, dirty_csv, tmp_path):
    """#106：回拨后跳回弃分支再收局——计划 = 指针版本沿版本树的生成路径（栈回放会丢 v2）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")  # v1
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")  # v2
    CleaningSession().rollback(observation_json, to_version=1)
    CleaningSession().rollback(observation_json, to_version=2)  # 跳回弃分支

    r = CleaningSession().finish(observation_json)
    assert isinstance(r, FinishVerdict)

    assert r.deliverables["final_path"].endswith("v2.parquet")
    assert "clean__fill_median" in r.deliverables["plan_yaml"]
    replayed = _replay_plan(r.deliverables["plan_yaml"], tmp_path)
    assert cs._fingerprint(replayed) == _artifact_sha(sessions_root, observation_json, 2)  # 重放 ≡ 交付数据


def test_finish_plan_after_jump_back_then_new_apply(sessions_root, dirty_csv, tmp_path):
    """#106 延伸：跳回弃分支后新 apply（v3 父 = v2）——计划含整条生成链，重放 ≡ v3 工件。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")  # v1
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")  # v2
    CleaningSession().rollback(observation_json, to_version=1)
    CleaningSession().rollback(observation_json, to_version=2)  # 跳回弃分支
    CleaningSession().apply(observation_json, "cap_iqr", {"cols": ["x1"], "k": 0.5}, reason="测试决策")  # v3（父 v2）

    r = CleaningSession().finish(observation_json)
    assert isinstance(r, FinishVerdict)

    assert r.deliverables["final_path"].endswith("v3.parquet")
    assert "clean__fill_median" in r.deliverables["plan_yaml"]
    assert "clean__cap_iqr" in r.deliverables["plan_yaml"]
    replayed = _replay_plan(r.deliverables["plan_yaml"], tmp_path)
    assert cs._fingerprint(replayed) == _artifact_sha(sessions_root, observation_json, 3)  # 重放 ≡ 交付数据


def test_parallel_branches_log_parent_version_and_plan_follows_true_lineage(
    sessions_root, dirty_csv, tmp_path, monkeypatch
):
    """并发分支的审计轨迹（#277 同景）：A 的 body 跑到一半时 B 提交了 v1——两支都从 v0 出发，日志显式记
    ``from_v``（v1 ← v0、v2 ← v0）；A 支收局的计划沿真实血缘 v0→v2，只含 A 的算子，重放 ≡ v2 工件。

    此前日志不记父版本、计划按单指针线性重放：v2 被错挂到 v1 之后（计划 = B + A，重放结果对不上 v2）。"""
    observation_json, _ = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    original_guard = cs._guard
    fired: list[int] = []

    def interleaved(df, out, card):
        if not fired:  # 只在 A 首次经过时插入 B（B 自己的 apply 也经本守卫——一次性闸）
            fired.append(1)
            CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="分支 B 先提交")  # v1
        return original_guard(df, out, card)

    monkeypatch.setattr(cs, "_guard", interleaved)
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="分支 A 后提交")  # v2

    records = [rec for rec in _log(sessions_root, observation_json) if "v" in rec]
    assert [(rec["v"], rec["from_v"]) for rec in records] == [(1, 0), (2, 0)], "并发分支的父版本应各记各的指针"

    r = CleaningSession().finish(observation_json)
    assert isinstance(r, FinishVerdict)
    assert r.deliverables["final_path"].endswith("v2.parquet")
    plan = r.deliverables["plan_yaml"]
    assert "clean__fill_median" in plan and "clean__drop_duplicate" not in plan, "计划须沿 v2 的真实血缘，不含 B 支算子"
    replayed = _replay_plan(plan, tmp_path)
    assert cs._fingerprint(replayed) == _artifact_sha(sessions_root, observation_json, 2)  # 重放 ≡ 交付数据


def _rewrite_log(observation_json, transform) -> None:
    """手改盘上决策日志（模拟旧日志 / 截断 / 损坏）——每条记录经 transform 后原样写回。"""
    log_path = Path(observation_json).parent / "decision.log"
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    log_path.write_text(
        "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in transform(lines)), encoding="utf-8"
    )


def test_plan_export_refuses_broken_lineage(sessions_root, dirty_csv):
    """血缘断裂（日志被截断/手改：from_v 指向不在日志里的版本）→ fail-loud，不静默导出失真计划。"""
    observation_json, _ = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")  # v1
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")  # v2
    _rewrite_log(observation_json, lambda ls: [{**r, "from_v": 7} if r.get("v") == 2 else r for r in ls])

    with pytest.raises(ValueError, match="血缘断裂"):
        CleaningSession().finish(observation_json)


def test_plan_export_refuses_tail_truncated_log(sessions_root, dirty_csv):
    """日志尾部被截断（当前指针的版本记录不在）→ 带指引的 ValueError（独立 CR：此前是裸 KeyError）。"""
    observation_json, _ = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")  # v1
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")  # v2（指针在此）
    _rewrite_log(observation_json, lambda ls: [r for r in ls if r.get("v") != 2])

    with pytest.raises(ValueError, match="尾部被截断"):
        CleaningSession().finish(observation_json)


def test_plan_export_refuses_duplicate_versions(sessions_root, dirty_csv):
    """同一版本号出现多次（锁前撞号残留 / 手改）→ fail-loud，不静默取其一。"""
    observation_json, _ = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")  # v1
    CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="测试决策")  # v2
    _rewrite_log(observation_json, lambda ls: [*ls, {**ls[-1], "reason": "撞号残留"}])  # v2 再来一条

    with pytest.raises(ValueError, match="出现多次"):
        CleaningSession().finish(observation_json)


def test_plan_export_refuses_records_without_from_v(sessions_root, dirty_csv):
    """#294 前写的旧日志（记录无 from_v）不支持续作（裁定：不管旧日志）——父版本无从得知，拒绝导出而不是按
    指针猜（并发分支下猜必错且查不出）。升级前开的会话在收局时 fail-loud：弃置该会话目录重开。"""
    observation_json, _ = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")  # v1
    _rewrite_log(observation_json, lambda ls: [{k: v for k, v in r.items() if k != "from_v"} for r in ls])

    with pytest.raises(ValueError, match="旧日志"):
        CleaningSession().finish(observation_json)


def test_finish_refuses_when_a_parallel_branch_committed_meanwhile(sessions_root, dirty_csv, monkeypatch):
    """收局期间有并行分支提交（独立 CR）：质量分 / final_path 取自决策时的观测、计划取进锁后重读的观测——
    放行就是自相矛盾的回执（v1 的分 + v1+v2 的计划）。须在写任何东西之前拒绝；重新观测后再收局即一致。"""
    observation_json, _ = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")  # v1
    original_utility = cs._terminal_utility
    fired: list[int] = []

    def concurrent_commit(df, card):
        if not fired:  # 收局的裁决面算到一半时，另一支整段提交 v2
            fired.append(1)
            CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="分支 B 并发提交")
        return original_utility(df, card)

    monkeypatch.setattr(cs, "_terminal_utility", concurrent_commit)
    with pytest.raises(ValueError, match="并行分支推进"):
        CleaningSession().finish(observation_json)

    r = CleaningSession().finish(observation_json)  # 锚已指向 v2：重新收局，三样交付物同指 v2
    assert isinstance(r, FinishVerdict) and r.accepted
    assert r.deliverables["final_path"].endswith("v2.parquet")
    assert "clean__fill_median" in r.deliverables["plan_yaml"]


@pytest.fixture
def ranged_csv(tmp_path) -> str:
    n = 40
    rng = np.random.default_rng(9)
    temp = rng.uniform(10, 90, n).tolist()
    temp[3], temp[7] = 150.0, -5.0  # 注入物理越界（传感器/录入错误）
    df = pd.DataFrame(
        {
            "temp": temp,
            "x": rng.normal(size=n),
            "target": rng.normal(size=n),
        }
    )
    path = tmp_path / "ranged.csv"
    df.to_csv(path, index=False)
    return str(path)


RANGED_CARD = {
    "target": "target",
    "expected_ranges": {"temp": [0.0, 100.0]},
}


def test_expected_ranges_observable_repairable_rewarded(sessions_root, ranged_csv):
    """#65 先验观测：物理越界进缺陷清单/正奖励——问卷成本在循环内兑现。"""
    observation_json, s = CleaningSession().load_or_start(file_path=ranged_csv, prior=RANGED_CARD)

    # ① 观测：物理越界进缺陷清单（defect × count + 证据）
    assert s.biz["defects"].get("range_violation") == 1
    assert [p["column"] for p in s.biz["problems"] if p["defect_type"] == "range_violation"] == ["temp"]

    # ② 转移：修越界得正奖励（求和口径——消除缺陷不减分）
    r = CleaningSession().apply(observation_json, "range_clip", {"ranges": {"temp": [0.0, 100.0]}}, reason="测试决策")
    assert r.validation.reward is not None and r.validation.reward > 0
    assert r.biz["defects"].get("range_violation", 0) == 0


def test_clean_state_has_no_stop_suggestion_channel(sessions_root, tmp_path):
    """#120 停止建议通道退役：缺陷清零即观测自明（defects 空），π 从观测自决收局——
    观测面无引擎侧停止提议。"""
    df = pd.DataFrame({"x": [1.0, 5.0, 2.0, 8.0], "y": [9.0, 3.0, 7.0, 4.0]})
    path = tmp_path / "clean.csv"
    df.to_csv(path, index=False)

    observation_json, s = CleaningSession().load_or_start(file_path=str(path), prior={})
    o = CleaningSession().observe(observation_json)
    assert not o.biz["defects"]  # 干净起点（无缺陷可修）——收局判据在观测
    assert "should_stop" not in o.biz and "finish" not in json.dumps(dict(o.biz))


def test_problems_projection_passes_findings_through(sessions_root, dirty_csv):
    """#117 Q4：problems = Finding 六字段全量透传（投影只透传不组装）——每条携带
    finding_id/defect_type/定位键/severity/rationale(带 score 前缀)/evidence。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    problems = s.biz["problems"]

    assert problems
    p0 = next(p for p in problems if p["defect_type"] == "high_null")
    assert set(p0) == {"finding_id", "defect_type", "column", "severity", "rationale", "evidence"}
    assert p0["finding_id"].startswith("high_null::")
    assert p0["rationale"].startswith("score=")
    assert isinstance(p0["evidence"], str)  # 脱敏 str（INV-2）
    assert all(("column" in p) != ("rows" in p) for p in problems)  # 定位键互斥投影


def test_routing_hints_resident_in_digest(sessions_root, dirty_csv):
    """#117 Q1：routing_hints 常驻观测——枚举键控全键投影（提示非约束，词表全集另经
    list_nodes）；prior_conflict 处置 = keep（空推荐集）。"""
    from mflowy.data.detect.errors import DefectType

    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    hints = s.biz["routing_hints"]

    assert set(hints) == {m.value for m in DefectType}  # 键 = 枚举全集（闭包测试钉值 ⊆ 词表）
    assert hints["empty_row"] == ["drop_missing_rows"]  # #125 F4 扩展值提示
    assert hints["duplicate"] == ["drop_duplicate"]
    assert hints["collinear"] == ["drop_cols"]
    assert hints["range_violation"] == ["range_clip"]
    assert hints["prior_conflict"] == []  # 处置收敛为 keep（#116）


def test_column_profile_carries_missing_rate(sessions_root, dirty_csv):
    """#125 F1：列画像 missing_rate 常驻——低空值列不产缺陷，π 无需缺陷标签即可动手。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    cols = s.biz["columns"]

    assert 0.2 < cols["hole"]["missing_rate"] <= 0.4  # 夹具 hole ~30%（high_null 也在场）
    assert cols["x1"]["missing_rate"] == 0.0


def test_card_id_priors_feed_detector(sessions_root, tmp_path):
    """#115：卡先验分级字段喂 suspected_id 四出口——pk 列强先验直出（跳打分），
    观测 problems 即见 suspected_id(high)；反先验列冲突产 prior_conflict。"""
    n = 120
    df = pd.DataFrame(
        {
            "pk": [f"p{i:04d}" for i in range(n)],
            "loose": [f"x{i:05d}" for i in range(n - 9)] + ["x00000"] * 9,  # 唯一率 111/120 <0.95
            "v": list(range(n)),
        }
    )
    path = tmp_path / "prior.csv"
    df.to_csv(path, index=False)

    observation_json, s = CleaningSession().load_or_start(
        file_path=str(path), prior={"primary_key_columns": ["pk"], "id_columns": ["loose"]}
    )
    problems = {(p["defect_type"], p["column"]): p for p in s.biz["problems"]}
    assert problems[("suspected_id", "pk")]["severity"] == "high"  # 强先验直出
    assert ("prior_conflict", "loose") in problems  # known_id 唯一率 <0.95 → 冲突
    assert problems[("prior_conflict", "loose")]["severity"] == "medium"


# ── #113/#117/#118：决策面换血——clean_op/intent/finding_ids/reason + keep/residual/manifest ──


def test_apply_decision_surface_finding_ids_and_reason(sessions_root, dirty_csv):
    """提交面双必填：finding_ids ⊆ 当前 problems（幻觉即失败吃步，#225）、reason
    非空、日志键 clean_op + 派生 intent（drop_cols⇒drop、其余⇒fix）。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    hole_id = next(p["finding_id"] for p in s.biz["problems"] if p.get("column") == "hole")

    with pytest.raises(ValueError, match="reason"):
        CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason=" ")  # 空理由拒绝
    with pytest.raises(ValueError, match="finding_ids"):
        CleaningSession().apply(
            observation_json, "fill_median", {"cols": ["hole"]}, finding_ids=["ghost::x"], reason="r"
        )
    assert all(rec["failed"] for rec in _log(sessions_root, observation_json))  # ctx 内拒绝 = 失败条目

    r = CleaningSession().apply(
        observation_json, "fill_median", {"cols": ["hole"]}, finding_ids=[hole_id], reason="中位数填空"
    )
    rec = _log(sessions_root, observation_json)[-1]
    assert rec["finding_ids"] == [hole_id] and rec["reason"] == "中位数填空"
    assert rec["clean_op"] == "fill_median" and rec["intent"] == "fix"
    assert r.validation.steps == 2  # 幽灵 id 拒绝（吃步）+ 成功；reason 拒绝在 apply_ctx 前恒免费

    CleaningSession().apply(observation_json, "drop_cols", {"cols": ["pct"]}, reason="剔除 ID 列")
    assert _log(sessions_root, observation_json)[-1]["intent"] == "drop"  # drop_cols ⇒ drop（派生单源）


def test_apply_noop_rejected(sessions_root, tmp_path):
    """#113：no-op 步否决——不动 df 的提交拒绝（keep 走 finish 声明），不落版本；
    #225 失败吃步后拒绝同样计步 + 失败条目入日志（审计面记录每次尝试）。"""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    path = tmp_path / "deduped.csv"
    df.to_csv(path, index=False)
    observation_json, s = CleaningSession().load_or_start(file_path=str(path), prior={})

    with pytest.raises(ValueError, match="no-op"):
        CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="试探")
    log = _log(sessions_root, observation_json)
    assert len(log) == 1 and log[0]["failed"] is True  # 失败条目（吃步）
    assert CleaningSession().observe(observation_json).biz["v"] == 0  # 不落版本


def test_finish_keep_declarations_residual_manifest(sessions_root, tmp_path):
    """#113/#118：finish keep 声明——残留附理由进 residual、manifest = card 先验 +
    keep 派生；不动 df、不吃步数；幻觉 keep id fail-loud。"""
    n = 150
    df = pd.DataFrame(
        {
            "sid": [f"s{i:04d}" for i in range(n)],  # suspected_id 残留
            "x": list(range(n)),
            "target": list(range(n)),
        }
    )
    path = tmp_path / "residual.csv"
    df.to_csv(path, index=False)
    observation_json, s = CleaningSession().load_or_start(
        file_path=str(path), prior={"target": "target", "id_columns": ["sid"]}
    )
    sid_problem = next(p for p in s.biz["problems"] if p.get("column") == "sid")

    keeps = [{"finding_id": sid_problem["finding_id"], "reason": "业务键保留供 join"}]
    with pytest.raises(ValueError, match="keep"):
        CleaningSession().finish(observation_json, keeps=[{"finding_id": "ghost::x", "reason": "r"}])  # 幻觉拒绝

    r = CleaningSession().finish(observation_json, keeps=keeps)
    assert isinstance(r, FinishVerdict) and r.accepted
    tu = r.terminal_utility
    residual_map = {x["finding_id"]: x for x in tu["residual"]}
    assert residual_map[sid_problem["finding_id"]]["keep_reason"] == "业务键保留供 join"
    assert tu["manifest"]["excluded_from_features"] == ["sid"]  # card id_columns ∪ pk ∪ composite
    assert tu["manifest"]["keep_declarations"] == keeps
    assert tu["manifest"]["id_priors"]["id_columns"] == ["sid"]
    assert tu["steps"] == 0  # keep 声明不吃步数
    assert list(current_df(observation_json).columns) == ["sid", "x", "target"]  # 不动 df


def test_session_mixed_units_normalized(sessions_root, tmp_path):
    """#151 接缝：mixed_units 证据 → π 判量纲给换算表 → normalize_units 执行——
    finding 消失、列名不变、计划可重放 ≡ 交付数据。"""
    n = 40
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "sid": [f"s{i:03d}" for i in range(2 * n)],
            "wt": [f"{5 + v:.1f}kg" for v in rng.uniform(0, 10, n)] + ["500g"] * n,
            "target": rng.normal(size=2 * n),
        }
    )
    src = tmp_path / "mixed.csv"
    df.to_csv(src, index=False)

    observation_json, s = CleaningSession().load_or_start(
        file_path=str(src), prior={"target": "target", "id_columns": ["sid"]}
    )
    fid = next(p["finding_id"] for p in s.biz["problems"] if p["defect_type"] == "mixed_units")
    assert fid == "mixed_units::wt"  # 结构键路由 normalize_units（routing_hints 投影钉）

    r = CleaningSession().apply(
        observation_json,
        "normalize_units",
        {"columns": {"wt": {"to": "g", "factors": {"kg": 1000, "g": 1}}}},
        finding_ids=[fid],
        reason="同量纲质量单位统一到 g（π 判：kg/g 可换算）",
    )

    assert all(p["defect_type"] != "mixed_units" for p in r.biz["problems"])
    assert "wt" in r.biz["columns"]  # 列名不变
    verdict = CleaningSession().finish(observation_json)
    assert isinstance(verdict, FinishVerdict)
    assert "clean__normalize_units" in verdict.deliverables["plan_yaml"]
    replayed = _replay_plan(verdict.deliverables["plan_yaml"], tmp_path)
    assert cs._fingerprint(replayed) == _artifact_sha(sessions_root, observation_json, 1)  # 重放 ≡ 交付数据


def test_session_format_anomaly_single_unit_normalized(sessions_root, dirty_csv, tmp_path):
    """#152 验收：单一单位列（全 %）format_anomaly → normalize_units 恒等倍率归一。"""
    observation_json, s = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    fid = next(p["finding_id"] for p in s.biz["problems"] if p["defect_type"] == "format_anomaly")

    r = CleaningSession().apply(
        observation_json,
        "normalize_units",
        {"columns": {"pct": {"to": "%", "factors": {"%": 1}}}},
        finding_ids=[fid],
        reason="单一单位恒等归一转数值（strip_units 退役承接，#152）",
    )

    assert all(p["defect_type"] != "format_anomaly" for p in r.biz["problems"])
    assert pd.api.types.is_numeric_dtype(current_df(observation_json)["pct"])  # 会话级也钉转数值
    verdict = CleaningSession().finish(observation_json)
    assert isinstance(verdict, FinishVerdict)
    assert "clean__normalize_units" in verdict.deliverables["plan_yaml"]
    replayed = _replay_plan(verdict.deliverables["plan_yaml"], tmp_path)
    assert cs._fingerprint(replayed) == _artifact_sha(sessions_root, observation_json, 1)  # 重放 ≡ 交付数据
