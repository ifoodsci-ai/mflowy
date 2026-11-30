"""建模会话入口契约：start(cv_card yaml 明文 + 显式参数) 唯一主通道（直进九动作面）、
协议四类校验门、显式参数 > card 背景的分层缺省、越表拒绝。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mflowy.model.session import ModelingSession


@pytest.fixture
def sessions_root(tmp_path):
    from mflowy.utils.path import pin_task_dir, reset_task_dir

    token = pin_task_dir(str(tmp_path))  # #207 锚定链：会话根 = anchor/modeling_sessions
    yield tmp_path / "modeling_sessions"
    reset_task_dir(token)


@pytest.fixture
def reg_csv(tmp_path) -> str:
    n = 120
    rng = np.random.default_rng(4)
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "target": 2.0 * x + 0.1 * rng.normal(size=n)})
    p = tmp_path / "reg.csv"
    df.to_csv(p, index=False)
    return str(p)


CARD = {"domain": "测试", "target": "target"}

CV_CARD = "cv: 3"  # cv.split 配置 yaml 明文


def _start(root, csv, cv_card=CV_CARD, **kw):
    kw.setdefault("task", "regression")
    kw.setdefault("candidates", [{"method": "RF", "baseline": True}])
    kw.setdefault("max_steps", 4)
    return ModelingSession().load_or_start(file_path=csv, cv_card=cv_card, card=kw.pop("card", CARD), **kw)


def test_start_requires_cv_card(sessions_root, reg_csv):
    """cv_card（split yaml 明文）必填——协议谈判在剧本层（model-prior-survey）。"""
    with pytest.raises(ValueError, match="cv_card 必填"):
        ModelingSession().load_or_start(
            None, card=CARD
        )  # 负例：新开缺 cv_card（#226 ② 后 cv_card 可缺省 = 加载态，新开必填门在域）
    with pytest.raises(ValueError, match="cv_card 必填"):
        ModelingSession().load_or_start(file_path=reg_csv, cv_card="   ", card=CARD, task="regression")


def test_start_rejects_non_split_keys(sessions_root, reg_csv):
    """cv_card 键 ⊆ cv.split 参数面（签名即约束）——划分外协议走显式参数，fail-loud 带可用键。"""
    with pytest.raises(ValueError, match="不在 cv\\.split 参数面"):
        _start(sessions_root, reg_csv, cv_card="cv: 3\nmax_steps: 9")
    with pytest.raises(ValueError, match="yaml 映射明文"):
        _start(sessions_root, reg_csv, cv_card="just a string")


def test_start_with_protocol_enters_run_plane(sessions_root, reg_csv):
    """start(cv_card + 显式协议) 唯一主通道：D 物化冻结、单一预算起算、动作面即 run。"""
    observation_json, s = _start(sessions_root, reg_csv)

    assert s.validation.steps == 0 and s.validation.max_steps == 4
    assert s.prior is not None
    assert [c["method"] for c in s.prior["candidates"]] == ["RF"]
    assert (Path(observation_json).parent / "split.pkl").exists()


def test_control_plane_not_in_vocab(sessions_root, reg_csv):
    """控制面（rollback/finish/abandon）不是词表动作——apply 只收 run。"""
    observation_json, s = _start(sessions_root, reg_csv)

    with pytest.raises(ValueError, match="不在词表"):
        ModelingSession().apply(observation_json, "edit", {"cat": "ordinal"})
    with pytest.raises(ValueError, match="不在词表"):
        ModelingSession().apply(observation_json, "eval_mini", {})
    with pytest.raises(ValueError, match="不在词表"):
        ModelingSession().apply(observation_json, "rollback", {})


def test_start_validates_protocol_fail_loud(sessions_root, reg_csv):
    """start 即四类相容校验（原 commit_protocol 门居所迁移）——坏 metric/坏 cv 当场报。"""
    with pytest.raises(ValueError, match="不相容"):
        _start(sessions_root, reg_csv, metric="accuracy")
    with pytest.raises(ValueError, match="cv"):
        _start(sessions_root, reg_csv, cv_card="cv: 11")


def test_start_freezes_validated_protocol(sessions_root, reg_csv):
    """校验后的协议冻结进 manifest（默认值富化，非原样透传）——metric None 自动选；
    split yaml 明文与解析值随协议落盘（审计/重放面）。"""
    observation_json, s = _start(sessions_root, reg_csv, metric=None)
    m = json.loads((Path(observation_json)).read_text(encoding="utf-8"))["prior"]
    assert m["protocol"]["cv"] == 3
    assert m["protocol"]["metric"] in ("mae", "rmse", "r2", "mape")  # None → infer_metric 富化
    assert m["protocol"]["split_yaml"] == CV_CARD and m["protocol"]["split_params"] == {"cv": 3}


def test_explicit_params_override_card_background(sessions_root, reg_csv):
    """显式参数 > card（DomainCard 背景）分层缺省——覆盖冻结背景状态；
    两处都无 target/task 即 fail-loud（无静默缺省）。"""
    observation_json, s = _start(sessions_root, reg_csv, target="target", id_columns=[])
    m = json.loads((Path(observation_json)).read_text(encoding="utf-8"))["prior"]
    assert m["target"] == "target"  # 显式 > card（CARD.target 同值——形式走显式面）

    anchor2, s2 = ModelingSession().load_or_start(
        file_path=reg_csv, cv_card=CV_CARD, task="regression", target="x"
    )  # 显式覆盖 card.target
    m2 = json.loads(Path(anchor2).read_text(encoding="utf-8"))["prior"]
    assert m2["target"] == "x"

    with pytest.raises(ValueError, match="target 必填"):
        ModelingSession().load_or_start(
            file_path=reg_csv, cv_card=CV_CARD, task="regression", card={"domain": "无 target 背景"}
        )
    with pytest.raises(ValueError, match="task 必填"):
        ModelingSession().load_or_start(
            file_path=reg_csv, cv_card=CV_CARD, card={"domain": "无 task 背景", "target": "target"}
        )


def test_max_steps_zero_fail_loud(sessions_root, reg_csv):
    """max_steps=0 显式传参 fail-loud（须 ≥ 1）——绝不被 falsy 静默回退缺省（#83 单源红线）。"""
    with pytest.raises(ValueError, match="max_steps 须 ≥ 1"):
        _start(sessions_root, reg_csv, max_steps=0)


def test_absent_defaults_come_from_build_signature(sessions_root, reg_csv):
    """未传 max_steps、cv_card 不含 cv → 落 CVCard.build 签名缺省（10/5）——会话层零缺省复述（#83）。"""
    import pickle as _pickle

    observation_json, s = _start(sessions_root, reg_csv, max_steps=None, cv_card="test_size: 0.2")
    assert s.validation.max_steps == 10
    m = json.loads((Path(observation_json)).read_text(encoding="utf-8"))["prior"]
    assert m["protocol"]["cv"] == 5
    # 物化折数取冻结协议值（非 cv.split 签名缺省二落）——inner 折数与协议逐位一致
    with open(Path(observation_json).parent / "split.pkl", "rb") as f:
        assert _pickle.load(f).spec.inner.n_splits == m["protocol"]["cv"]


def test_card_id_prior_tiers_feed_feature_exclusion(sessions_root, reg_csv):
    """#112 涟漪：卡背景 id 剔除面 = known_id ∪ pk ∪ composite 成员（fk 不剔——join
    需求可见且可作类别特征）；显式 id_columns 覆盖卡背景。"""
    df = pd.read_csv(reg_csv)
    df["batch"] = [f"b{i}" for i in range(len(df))]
    df["uid"] = [f"u{i}" for i in range(len(df))]
    path = str(reg_csv) + ".with_ids.csv"
    df.to_csv(path, index=False)
    card = {
        "domain": "t",
        "target": "target",
        "id_columns": ["uid"],
        "primary_key_columns": ["batch"],
        "foreign_key_columns": [],
        "composite_keys": [["batch", "uid"]],
    }

    observation_json, s = ModelingSession().load_or_start(
        file_path=path, cv_card=CV_CARD, card=card, task="regression", metric="mae"
    )

    prior = s.prior or {}
    assert sorted(prior["id_columns"]) == ["batch", "uid"]  # known_id ∪ pk ∪ composite 成员

    anchor2, s2 = ModelingSession().load_or_start(
        file_path=path, cv_card=CV_CARD, card=card, task="regression", metric="mae", id_columns=["uid"]
    )
    assert (s2.prior or {})["id_columns"] == ["uid"]  # 显式参数覆盖


def test_load_or_start_sid_conflict_and_load_path(sessions_root, reg_csv):
    """#226 ② 域缝：observation_json+任何开局入参同传 = 参数来源冲突 fail-loud；纯锚 = 加载。"""
    observation_json, s = _start(sessions_root, reg_csv)
    with pytest.raises(ValueError, match="参数来源冲突"):
        ModelingSession().load_or_start(observation_json, file_path=reg_csv, cv_card=CV_CARD)
    with pytest.raises(ValueError, match="参数来源冲突"):
        ModelingSession().load_or_start(
            observation_json=observation_json, target="target"
        )  # 域尾巴（协议参数）与加载同传
    with pytest.raises(ValueError, match="参数来源冲突"):
        ModelingSession().load_or_start(observation_json=observation_json, card={"domain": "t"})  # 背景卡与加载同传
    anchor2, s2 = ModelingSession().load_or_start(
        observation_json=observation_json
    )  # 纯 observation_json = 加载（counts_step 随 _open 面恢复）
    assert anchor2 == observation_json and s2.biz == s.biz and s2.validation.steps == s.validation.steps


def test_load_minted_but_unstarted_orphan_fails_loud(sessions_root, reg_csv):
    """#236/#242：minted-but-unstarted 孤儿（目录在、observation.json 缺）专属报错——
    相对路径先吃壳的绝对路径门（不误报孤儿）。"""
    orphan = sessions_root / "ms_orphan"
    orphan.mkdir(parents=True)
    with pytest.raises(ValueError, match="minted-but-unstarted"):
        ModelingSession().load_or_start(str(orphan / "observation.json"))
    with pytest.raises(ValueError, match="绝对路径"):
        ModelingSession().load_or_start("relative/observation.json")  # 相对锚 → 壳绝对路径门，非孤儿误报


# ── #275 改名契约：family → method（BREAKING——动作名 select_model 不变）─────────

_LEGACY_DIR = r"#275.*旧会话目录.*弃置重开"


def test_select_model_takes_method_and_rejects_legacy_family(sessions_root, reg_csv):
    """``select_model`` 的参数名是 ``method``（动作名不变）：旧名 ``family`` 被当多余参数
    拒绝；决策日志的参数键随之为 ``method``。"""
    observation_json, s = _start(sessions_root, reg_csv, candidates=[{"method": "RF"}])
    r = ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    assert r.biz["cursor"]["m"] == "RF"
    [record] = [json.loads(x) for x in (Path(observation_json).parent / "decision.log").read_text().splitlines() if x]
    assert record["action"] == "select_model" and record["params"] == {"method": "RF"}
    with pytest.raises(ValueError, match=r"只收 method.*多余参数 \['family'\]"):
        ModelingSession().apply(observation_json, "select_model", {"family": "RF"})


def test_candidate_entry_key_is_method_and_legacy_key_is_refused(sessions_root, reg_csv):
    """候选条目键 = ``method``（卡 / 冻结协议 / 观测 prior 三处同形）；仍带旧键 ``family``
    的开局入参被拒并指明改名（不落到「候选 None 不在清单」的误导报错）。"""
    observation_json, s = _start(sessions_root, reg_csv, candidates=[{"method": "RF", "baseline": True}])
    assert s.prior is not None
    assert s.prior["candidates"] == [{"method": "RF", "baseline": True, "space_hints": {}, "seed": 42}]
    assert s.prior["protocol"]["candidates"] == s.prior["candidates"]
    with pytest.raises(ValueError, match=r"旧键 'family'.*method"):
        _start(sessions_root, reg_csv, candidates=[{"family": "RF"}])


def _to_legacy_shape(observation_json: str, *, candidates: bool, ledger: bool) -> None:
    """把盘上形状改回 #275 之前：候选条目 / 账本条目的 ``method`` 键换回 ``family``。"""

    def _legacy(entry: dict) -> dict:
        return {("family" if k == "method" else k): v for k, v in entry.items()}

    path = Path(observation_json)
    if candidates:
        obs = json.loads(path.read_text(encoding="utf-8"))
        for group in (obs["prior"]["candidates"], obs["prior"]["protocol"]["candidates"]):
            group[:] = [_legacy(c) for c in group]
        path.write_text(json.dumps(obs, ensure_ascii=False), encoding="utf-8")
    if ledger:
        board_file = path.parent / "board.json"
        board = json.loads(board_file.read_text(encoding="utf-8"))
        for entry in board["models"].values():
            entry["family"] = entry.pop("method")
        board_file.write_text(json.dumps(board, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize("stale", ["candidates", "ledger"], ids=["legacy-candidates", "legacy-ledger"])
def test_legacy_family_shaped_session_dir_fails_loud_on_continuation(sessions_root, reg_csv, stale):
    """#275 BREAKING：改名前落的会话目录（候选 / 账本条目带 ``family`` 键）续局读盘即
    fail-loud——说明是旧会话目录、须弃置重开；不做迁移，不让用户撞裸 ``KeyError``。
    弃置（abandon）本身仍可用——它正是旧目录的出路。"""
    observation_json, s = _start(sessions_root, reg_csv)
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    _to_legacy_shape(observation_json, candidates=stale == "candidates", ledger=stale == "ledger")
    before = Path(observation_json).read_text(encoding="utf-8")

    entry_points = {  # 全部读盘续局入口同门（弃置入口不在内）
        "load": lambda: ModelingSession().load_or_start(observation_json),
        "observe": lambda: ModelingSession().observe(observation_json),
        "apply": lambda: ModelingSession().apply(observation_json, "select_model", {"method": "RF"}),
        "rollback": lambda: ModelingSession().rollback(observation_json),
        "finish": lambda: ModelingSession().finish(observation_json, pdf="/no/such/report.pdf"),
        "taylor": lambda: ModelingSession().taylor_report(observation_json, ["r1"]),
        "skeleton": lambda: ModelingSession().report_skeleton(observation_json),
    }
    for name, enter in entry_points.items():
        with pytest.raises(ValueError, match=_LEGACY_DIR):  # 裸 KeyError 会在本断言处原样穿出
            enter()
        assert Path(observation_json).read_text(encoding="utf-8") == before, name  # 拒绝零副作用
    assert ModelingSession().abandon(observation_json, reason="#275 前的旧会话目录")["abandoned"] is True
