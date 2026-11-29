"""#63 CVCard（原 ProtocolCard 改名）+ candidates 结构化。

- 卡的核心是评估协议（task/metric/cv/预算），名字直说；全链改名（工具 schema、
  session start 签名、skills）
- candidates = [{method, baseline: bool, space_hints: {param: 值|[lo,hi]}, seed}]：
  baseline 是 agent 自填的透传标记（#275 裁定 2——机器不指派不校验：缺省候选全 False、
  零个 / 多个 baseline 都合法、自填值原样进观测 prior）；每候选默认随机种子
  （搜索期内冻结——换 seed = 换目标 = study 重开）
- 开局校验 fail-loud 带候选清单：hints ⊆ 签名声明空间
- hints 作为缺省 pins/narrowing 注入（select_model 时进光标），π 回合内可覆盖
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mflowy.model.protocol import CVCard
from mflowy.model.session import ModelingSession


@pytest.fixture(autouse=True)
def isolate_tracking(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/tracking.db")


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


def _cv_card(**over):
    base = {
        "target": "target",
        "task": "regression",
        "metric": "mae",
        "cv": 3,
        "max_steps": 8,
        "candidates": [
            {"method": "RF", "baseline": True},
            {"method": "XGB", "baseline": False, "space_hints": {"max_depth": [3, 6]}, "seed": 7},
        ],
    }
    base.update(over)
    return base


CV_CARD = "cv: 3"


def _start(root, csv, card=None, candidates=None):
    return ModelingSession().load_or_start(
        file_path=csv,
        cv_card=CV_CARD,
        card=card or {"domain": "t", "target": "target"},
        task="regression",
        metric="mae",
        max_steps=8,
        candidates=(
            candidates
            if candidates is not None
            else [
                {"method": "RF", "baseline": True},
                {"method": "XGB", "baseline": False, "space_hints": {"max_depth": [3, 6]}, "seed": 7},
            ]
        ),
    )


# ── 卡校验（fail-loud 带候选清单） ─────────────────────────────────────────


def test_cv_card_build_validates_candidates(reg_csv):
    df = pd.read_csv(reg_csv)
    card = CVCard.build(df, **_cv_card())
    d = card.as_dict()
    assert d["candidates"][0] == {"method": "RF", "baseline": True, "space_hints": {}, "seed": 42}
    assert d["candidates"][1]["space_hints"] == {"max_depth": {"kind": "continuous", "lo": 3, "hi": 6, "step": None}}
    assert d["candidates"][1]["seed"] == 7


def test_cv_card_default_candidates_assign_no_baseline(reg_csv):
    """缺省路径：candidates 空 = 全部当前环境可用的已声明方法开放（字典序）——机器不
    指派 baseline（#275 裁定 2：baseline 是 agent 自填的透传标记，缺省候选全 False）。"""
    from mflowy.model.registry import modeling_methods

    df = pd.read_csv(reg_csv)
    card = CVCard.build(df, target="target", task="regression", metric="mae", cv=3)
    methods = sorted(modeling_methods())
    assert [c["method"] for c in card.candidates] == methods
    assert [c["baseline"] for c in card.candidates] == [False] * len(methods)


# ── 开局准入 × 可用性（#271）：清单只含当前环境可用的方法 ───────────────────


def test_default_candidates_open_only_available_methods(reg_csv, thin_local):
    """瘦装 + local：缺省候选只开放当前环境可用的方法（XGB/LGBM/CAT 缺库不可用——不开放），
    字典序；baseline 同样不指派（全 False）。"""
    from mflowy.model.registry import modeling_methods

    df = pd.read_csv(reg_csv)
    card = CVCard.build(df, target="target", task="regression", metric="mae", cv=3)
    available = sorted(modeling_methods())
    assert not {"XGB", "LGBM", "CAT"} & set(available)
    assert [c["method"] for c in card.candidates] == available
    assert [c["baseline"] for c in card.candidates] == [False] * len(available)


def test_explicit_unavailable_candidate_reports_native_reason(reg_csv, thin_local):
    """点名了当前环境不可用的方法：开局准入报原生原因（不再误报「不在已声明方法清单」）
    并带可用清单。"""
    from mflowy.model.registry import modeling_methods

    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError) as rejected:
        CVCard.build(df, **_cv_card(candidates=[{"method": "RF", "baseline": True}, {"method": "XGB"}]))
    assert str(rejected.value) == (
        f"候选 'XGB' 当前环境不可用：No module named 'xgboost'（可用方法清单：{sorted(modeling_methods())}）"
    )


def test_undeclared_candidate_keeps_catalog_message(reg_csv, thin_local):
    """未声明的方法（不在清单也不在不可用视图）：文案维持「不在已声明方法清单」。"""
    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError, match="候选 'NO_SUCH' 不在已声明方法清单"):
        CVCard.build(df, **_cv_card(candidates=[{"method": "RF", "baseline": True}, {"method": "NO_SUCH"}]))


def test_no_available_method_reports_unavailable_reasons(reg_csv, monkeypatch):
    """当前环境一个可用方法都没有：空清单拒绝同时报出各方法的不可用原因——不留一句
    空的「可用方法清单：[]」让人无从下手。"""
    from mflowy.driver import discover
    from mflowy.driver.discover import Resolved

    real = discover._DEFAULT_CATALOG

    class _AllUnavailable:
        """真 adapter 外包一层：每个节点恒不可用（声明照读得到）。"""

        def list_all(self):
            return real.list_all()

        def node(self, key):
            return Resolved(real.node(key).node, "缺重栈")

        def find_edge(self, edge_name):
            return real.find_edge(edge_name)

        def entry(self, key):
            return real.entry(key)

    monkeypatch.setattr(discover, "_DEFAULT_CATALOG", _AllUnavailable())
    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError, match=r"可用方法清单：\[\]；当前环境不可用：.*'RF': '缺重栈'"):
        CVCard.build(df, target="target", task="regression", metric="mae", cv=3)


def test_start_default_candidates_open_all_methods(sessions_root, reg_csv):
    """开局不带 candidates（无 model-research-review 先验）走缺省开放面：全部当前环境
    可用的已声明方法（全栈环境即全部内置方法）——开局不指派 baseline。"""
    observation_json, s = ModelingSession().load_or_start(
        file_path=reg_csv, cv_card=CV_CARD, card={"domain": "t", "target": "target"}, task="regression", metric="mae"
    )
    assert s.prior is not None
    assert [c["method"] for c in s.prior["candidates"]] == sorted([c["method"] for c in s.prior["candidates"]]) and [
        c["method"] for c in s.prior["candidates"]
    ]
    assert not any(c["baseline"] for c in s.prior["candidates"])


def test_baseline_is_passthrough_not_validated(reg_csv):
    """baseline 透传（#275 裁定 2）：零个 / 两个 baseline 都不报错，agent 自填的标记原样
    进卡（未填 = False）——机器不指派、不校验「恰一」。"""
    df = pd.read_csv(reg_csv)
    for cands, flags in (
        ([{"method": "RF"}, {"method": "XGB"}], [False, False]),  # 零个（未填）
        ([{"method": "RF", "baseline": False}, {"method": "XGB", "baseline": False}], [False, False]),  # 零个
        ([{"method": "RF", "baseline": True}, {"method": "XGB", "baseline": True}], [True, True]),  # 两个
        ([{"method": "RF", "baseline": True}, {"method": "XGB"}], [True, False]),  # 一个
    ):
        card = CVCard.build(df, **_cv_card(candidates=cands))
        assert [c["baseline"] for c in card.candidates] == flags, cands


def test_baseline_passthrough_through_session_start(sessions_root, reg_csv):
    """会话面（#275 裁定 2）：开局不指派 baseline；agent 自填的标记（零个 / 两个都合法）
    原样出现在 o.prior.candidates。"""
    _, two = _start(
        sessions_root, reg_csv, candidates=[{"method": "RF", "baseline": True}, {"method": "XGB", "baseline": True}]
    )
    _, none = _start(sessions_root, reg_csv, candidates=[{"method": "RF"}, {"method": "XGB"}])
    assert two.prior is not None and none.prior is not None
    assert [(c["method"], c["baseline"]) for c in two.prior["candidates"]] == [("RF", True), ("XGB", True)]
    assert [c["baseline"] for c in none.prior["candidates"]] == [False, False]


def test_candidate_entry_unknown_key_fails_loud(reg_csv):
    """候选条目键面是封闭集（``CANDIDATE_KEYS``）：未知键 fail-loud 并列出可用键（红线 1——
    baseline 是 agent 自填的透传标记，键名打错若被静默丢弃，标记就悄悄丢了）；非对象条目
    同样拒绝并指明形状。"""
    df = pd.read_csv(reg_csv)
    cases = (
        ({"method": "RF", "basline": True}, "basline", "'baseline'"),
        ({"method": "RF", "space_hint": {}}, "space_hint", "'space_hints'"),
    )
    for bad, lost, right in cases:
        with pytest.raises(ValueError, match="未知键") as rejected:
            CVCard.build(df, **_cv_card(candidates=[bad]))
        assert lost in str(rejected.value) and right in str(rejected.value), bad
    with pytest.raises(ValueError, match="须为对象"):
        CVCard.build(df, **_cv_card(candidates=["RF"]))


@pytest.mark.parametrize("bad", ["false", "no", 0, None, 1], ids=["str-false", "str-no", "int0", "none", "int1"])
def test_baseline_non_bool_refused_not_coerced(reg_csv, bad):
    """baseline 透传不改型：非 bool 即拒——``bool("false")`` 是 True，静默改型会把 agent 自标的参照
    候选翻转（红线 1）。"""
    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError, match="baseline 须为 bool") as rejected:
        CVCard.build(df, **_cv_card(candidates=[{"method": "RF", "baseline": bad}]))
    assert repr(bad) in str(rejected.value)


def test_candidate_entry_keys_equal_declared_key_face(reg_csv):
    """归一化后的候选条目键面 = ``CANDIDATE_KEYS``（声明与构造同一张清单——单源）：agent
    自填候选（缺键补缺省）与缺省候选两条路径都钉。"""
    from mflowy.model.protocol import CANDIDATE_KEYS

    df = pd.read_csv(reg_csv)
    explicit = CVCard.build(df, **_cv_card(candidates=[{"method": "RF"}, {"method": "XGB", "seed": 7}]))
    default = CVCard.build(df, target="target", task="regression", metric="mae", cv=3)
    for card in (explicit, default):
        assert card.candidates and all(tuple(c) == CANDIDATE_KEYS for c in card.candidates)


def test_unknown_method_fail_loud(reg_csv):
    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError, match="NO_SUCH"):
        CVCard.build(df, **_cv_card(candidates=[{"method": "RF", "baseline": True}, {"method": "NO_SUCH"}]))


def test_bad_hints_fail_loud(reg_csv):
    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError, match="空间"):
        CVCard.build(df, **_cv_card(candidates=[{"method": "RF", "baseline": True, "space_hints": {"nope": 1}}]))
    with pytest.raises(ValueError, match="越出"):
        CVCard.build(
            df, **_cv_card(candidates=[{"method": "RF", "baseline": True, "space_hints": {"max_depth": [2, 99]}}])
        )
    with pytest.raises(ValueError, match="静态"):
        CVCard.build(
            df, **_cv_card(candidates=[{"method": "RF", "baseline": True, "space_hints": {"n_estimators": [10, 20]}}])
        )


# ── 开局：candidates 落 manifest + 工具面改名 ───────────────────────────────


def test_start_takes_cv_card_and_stores_candidates(sessions_root, reg_csv):
    observation_json, s = _start(sessions_root, reg_csv)
    assert isinstance(observation_json, str) and type(s.validation.steps) is int  # #89 过渡地板
    m = json.loads((Path(observation_json)).read_text(encoding="utf-8"))["prior"]
    assert [c["method"] for c in m["candidates"]] == ["RF", "XGB"]
    assert m["candidates"][0]["baseline"] is True


def test_start_rejects_dict_cv_card(sessions_root, reg_csv):
    """BREAKING：cv_card 收窄为 cv.split 配置 yaml 明文——dict 协议卡形态退役（校验门 fail-loud）。"""
    with pytest.raises((ValueError, TypeError)):
        ModelingSession().load_or_start(
            None,
            file_path=reg_csv,
            cv_card={"cv": 3, "task": "regression"},  # type: ignore[reportArgumentType]  # 负例：dict 协议卡退役
            card={"domain": "t", "target": "target"},
        )
    with pytest.raises(TypeError):
        ModelingSession().load_or_start(reg_csv, card={"domain": "t", "target": "target"}, protocol_card="cv: 3")  # type: ignore[reportCallIssue]  # 负例：旧名退役（TypeError）


# ── hints 注入与 π 覆盖 ─────────────────────────────────────────────────────


def test_hints_seed_cursor_on_select(sessions_root, reg_csv):
    """select_model 注入该候选的 hints（缺省 pins/narrowing）与 seed。"""
    observation_json, s = _start(sessions_root, reg_csv)
    r = ModelingSession().apply(observation_json, "select_model", {"method": "XGB"})
    assert r.biz["cursor"]["H"] == {"max_depth": {"kind": "continuous", "lo": 3, "hi": 6, "step": None}}
    assert r.biz["cursor"]["seed"] == 7
    board = json.loads((Path(observation_json).parent / "board.json").read_text(encoding="utf-8"))
    assert board["cursor"]["seed"] == 7  # 有效种子随候选缺省落光标（board = 光标居所）


def test_pi_override_wins_over_hints(sessions_root, reg_csv):
    """卡是先验不是边界：π set_hp/set_hp_space/set_seed 覆盖 hint 缺省。"""
    observation_json, s = _start(sessions_root, reg_csv)
    ModelingSession().apply(observation_json, "select_model", {"method": "XGB"})
    r = ModelingSession().apply(observation_json, "set_hp_space", {"max_depth": [4, 5]})
    assert r.biz["cursor"]["H"]["max_depth"] == {"kind": "continuous", "lo": 4, "hi": 5, "step": None}
    r2 = ModelingSession().apply(observation_json, "set_seed", {"seed": 123})
    assert r2.biz["cursor"]["seed"] == 123


def test_scalar_hint_pins(sessions_root, reg_csv):
    """标量 hint = pin（初始空间决策：文献知识注入搜索起点）。"""
    observation_json, s = _start(
        sessions_root,
        reg_csv,
        candidates=[{"method": "RF", "baseline": True, "space_hints": {"n_estimators": 50}}],
    )
    r = ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    assert r.biz["cursor"]["H"] == {"n_estimators": 50}


# ── 观测：baseline 标记可见（菜单退役后排序知识归 SKILL，事实归观测） ────────


def test_observe_exposes_baseline_flags(sessions_root, reg_csv):
    observation_json, s = _start(sessions_root, reg_csv)
    o = ModelingSession().observe(observation_json)
    flags = {c["method"]: c["baseline"] for c in (o.prior or {}).get("candidates") or []}
    assert flags == {"RF": True, "XGB": False}
    assert set(o.biz["face"]) == {"RF", "XGB"}  # 候选方法超参面全集可见


def test_defaults_held_only_by_build_signature():
    """#83 单源红线：cv/max_steps 缺省仅由 CVCard.build 签名持有——卡字段必填，无字段缺省拷贝。"""
    import dataclasses
    import inspect

    fields = {f.name: f for f in dataclasses.fields(CVCard)}
    assert fields["cv"].default is dataclasses.MISSING
    assert fields["max_steps"].default is dataclasses.MISSING
    params = inspect.signature(CVCard.build).parameters
    assert params["cv"].default == 5 and params["max_steps"].default == 10


# ── 外部基线对标结构化（#169/#170——建模域先验：数值+口径+出处+权威度） ────────

_EB = {"value": 0.6, "metric": "r2", "source_text": "实验室经验公式（内部报告 2024-05）", "source": "internal_history"}


def test_external_baseline_structured_into_card(reg_csv):
    df = pd.read_csv(reg_csv)
    d = CVCard.build(df, **_cv_card(external_baseline=_EB)).as_dict()
    assert d["external_baseline"] == _EB


def test_external_baseline_none_default(reg_csv):
    df = pd.read_csv(reg_csv)
    assert CVCard.build(df, **_cv_card()).as_dict()["external_baseline"] is None


def test_external_baseline_source_whitelist_fail_loud(reg_csv):
    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError, match="source 须为 literature/internal_history/manual"):
        CVCard.build(df, **_cv_card(external_baseline={**_EB, "source": "chatgpt"}))


def test_external_baseline_metric_same_domain_fail_loud(reg_csv):
    """口径须与本任务指标同域：回归卡给分类口径 f1 → 拒（对照面同尺才可标）。"""
    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError, match="不相容"):
        CVCard.build(df, **_cv_card(external_baseline={**_EB, "metric": "f1"}))


def test_external_baseline_value_numeric_fail_loud(reg_csv):
    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError, match="value 须为有限数值"):
        CVCard.build(df, **_cv_card(external_baseline={**_EB, "value": "0.6"}))
    for bad in (float("nan"), float("inf")):  # NaN/Inf 基线会让未来对照面静默失效
        with pytest.raises(ValueError, match="value 须为有限数值"):
            CVCard.build(df, **_cv_card(external_baseline={**_EB, "value": bad}))


def test_external_baseline_keys_fail_loud(reg_csv):
    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError, match="缺键"):
        CVCard.build(df, **_cv_card(external_baseline={"value": 0.6, "metric": "r2"}))
    with pytest.raises(ValueError, match="缺键"):  # 空 dict 不静默归一为「未对标」（红线 1）
        CVCard.build(df, **_cv_card(external_baseline={}))
    with pytest.raises(ValueError, match="未知键"):
        CVCard.build(df, **_cv_card(external_baseline={**_EB, "note": "x"}))


def test_external_baseline_str_retired_fail_loud(reg_csv):
    """#170 BREAKING 钉：自由文本 str 入参退役——结构化 dict 是唯一表达形态。"""
    df = pd.read_csv(reg_csv)
    with pytest.raises(ValueError, match="结构化"):
        CVCard.build(df, **_cv_card(external_baseline="经验公式 R²≈0.6"))


def test_start_external_baseline_frozen_into_protocol(sessions_root, reg_csv):
    """开局透传冻结：external_baseline 进 prior.protocol（渲染面等「波动主导差距」
    挂层毕业——现状纯存档）。"""
    observation_json, s = ModelingSession().load_or_start(
        file_path=reg_csv,
        cv_card=CV_CARD,
        card={"domain": "t", "target": "target"},
        task="regression",
        metric="mae",
        external_baseline=_EB,
    )
    assert s.prior is not None
    assert s.prior["protocol"]["external_baseline"] == _EB
