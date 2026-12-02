"""#62 建模回路与状态机契约：s 元组（光标+账本）+ 九动作面 + sqlite 增量 study。

- 配置编辑（select_model/set_hp/set_hp_space/set_seed/select_FE）：零步费零奖励，
  只改光标（m/H/seed/F——#66 单表 H：标量 = pin、dict = 空间收窄，同参数唯一槽位）
- 计算动作（run_hpo/final_train_test）：吃步；run_hpo = 增量搜索 + OOF 观察
  （reward = Δu_inner）；final_train_test = 先搜后门店 + holdout 终评恰一次 +
  combo 冻结（reward = 0）
- 账本真源 = 盘上 sqlite study（append-only）；rollback 只回退光标——board 永不与盘分叉
- done = finish（控制面独立入口，同 clean 域）
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mflowy.model import session as ms
from mflowy.model.session import ModelingSession

_K_RF = "RF|passthrough|passthrough"


# ── #89：响应即契约模型（结构等价从对账升级为类型同一） ─────────────────────


def _floor_observation(resp):
    from mflowy.driver.pomdp import Observation

    assert isinstance(resp, Observation)
    assert Observation.model_validate(resp.model_dump()) == resp  # 封闭模型往返


def _floor_verdict(v):
    from mflowy.driver.pomdp import FinishVerdict

    assert isinstance(v, FinishVerdict)
    if not v.accepted:
        assert v.reason  # 拒收必附 reason


@pytest.fixture(autouse=True)
def isolate_tracking(tmp_path, monkeypatch):
    """mlflow seam 外 fluent 直调（objective→MlflowClient）——隔离到 tmp sqlite。"""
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


@pytest.fixture
def cat_csv(tmp_path) -> str:
    n = 120
    rng = np.random.default_rng(6)
    x = rng.normal(size=n)
    c = rng.choice(["a", "b", "c"], n)
    df = pd.DataFrame({"x": x, "c": c, "target": 2.0 * x + 0.1 * rng.normal(size=n) + (c == "b") * 0.5})
    p = tmp_path / "cat.csv"
    df.to_csv(p, index=False)
    return str(p)


CARD = {"domain": "测试", "target": "target"}


CV_CARD = "cv: 3"  # cv.split 配置 yaml 明文（划分构建参数之外的协议走显式参数）


def _start(root, csv, card=CARD, methods=("RF",), max_steps=8, metric="mae", **kw):
    return ModelingSession().load_or_start(
        file_path=csv,
        cv_card=CV_CARD,
        card=card,
        task="regression",
        metric=metric,
        max_steps=max_steps,
        candidates=[{"method": method, "baseline": i == 0} for i, method in enumerate(methods)],
        **kw,
    )


def _state(root, observation_json):
    """盘上状态合并视图：observation（prior/split/steps）+ board（cursor/models/verdict）。"""
    o = json.loads(Path(observation_json).read_text(encoding="utf-8"))
    b = json.loads((Path(observation_json).parent / "board.json").read_text(encoding="utf-8"))
    return {
        **o["prior"],
        "split": o["biz"]["split"],
        "cursor": b["cursor"],
        "snapshots": b["snapshots"],
        "models": b["models"],
        "verdict": b.get("verdict"),
        "steps": o["validation"]["steps"],
        "max_steps": o["validation"]["max_steps"],
    }


def _log(root, observation_json):
    return [
        json.loads(x)
        for x in (Path(observation_json).parent / "decision.log").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def _hpo(root, csv, fe=(), **params):
    """最短合法链：start → select_model → [select_FE …] → run_hpo。

    ``fe`` = agent 显式选的 FE 节点序列（如含类别列数据的 ``("ordinal_encoder",)``——结构门
    只放行或拒绝、不代装配，#275 裁定 3）。"""
    observation_json, s = _start(root, csv)
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    for node in fe:
        ModelingSession().apply(observation_json, "select_FE", {"node": node})
    return (
        observation_json,
        s,
        ModelingSession().apply(observation_json, "run_hpo", {"n_trials": params.pop("n_trials", 2), **params}),
    )


def _pdf(tmp_path, name="final_report.pdf") -> str:
    """π 产终局报告替身（引擎收编不验内容——报告是给人看的便当）。"""
    p = tmp_path / name
    p.write_bytes(b"%PDF-1.4 test")
    return str(p)


# ── 开局：光标就位 ───────────────────────────────────────────────────────────


def test_start_cursor_and_budget(sessions_root, reg_csv):
    """start：光标空位（m=None/H/seed 空、F 双 passthrough——#66 单表 H 无 h_space 成员）+ split 物化。"""
    observation_json, s = _start(sessions_root, reg_csv)
    _floor_observation(s)
    assert s.validation.reward is None and s.validation.steps == 0 and s.validation.max_steps == 8
    assert s.biz["cursor"] == {
        "m": None,
        "H": {},
        "seed": None,
        "F": {"cat": "passthrough", "num": "passthrough"},
    }
    assert (Path(observation_json).parent / "split.pkl").exists()
    m = _state(sessions_root, observation_json)
    assert m["split"]["run_id"]  # #66 划分身份 = run_id 引用（终训 plan 的 from_run_id 源）


# ── 九动作面：状态转移 ───────────────────────────────────────────────────────


def test_select_model_sets_cursor_zero_cost(sessions_root, reg_csv):
    observation_json, s = _start(sessions_root, reg_csv)
    r = ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    _floor_observation(r)
    assert r.biz["cursor"]["m"] == "RF" and r.validation.steps == 0 and r.validation.reward == 0  # 配置编辑零步费零奖励
    with pytest.raises(ValueError, match="候选"):
        ModelingSession().apply(observation_json, "select_model", {"method": "NOPE"})


def test_set_hp_pins_scalar(sessions_root, reg_csv):
    observation_json, s = _start(sessions_root, reg_csv)
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    r = ModelingSession().apply(observation_json, "set_hp", {"n_estimators": 25})
    assert r.biz["cursor"]["H"] == {"n_estimators": 25} and r.validation.steps == 0
    with pytest.raises(ValueError, match="not_a_param"):
        ModelingSession().apply(observation_json, "set_hp", {"not_a_param": 1})
    with pytest.raises(ValueError, match="set_seed"):
        ModelingSession().apply(observation_json, "set_hp", {"random_state": 5})  # 种子走专用动作
    sid2, s2 = _start(sessions_root, reg_csv)
    with pytest.raises(RuntimeError, match="select_model"):
        ModelingSession().apply(sid2, "set_hp", {"n_estimators": 25})  # 未选模型


def test_set_hp_space_narrows_and_switch_clears_pins(sessions_root, reg_csv):
    observation_json, s = _start(sessions_root, reg_csv, methods=("RF", "XGB"))
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    r = ModelingSession().apply(observation_json, "set_hp_space", {"max_depth": [3, 5]})
    assert r.biz["cursor"]["H"]["max_depth"] == {"kind": "continuous", "lo": 3, "hi": 5, "step": None}
    with pytest.raises(ValueError, match="静态"):
        ModelingSession().apply(observation_json, "set_hp_space", {"n_estimators": [10, 20]})  # RF 缺省静态常量
    # 切方法清 pin/空间（另一方法签名不适用）；同方法重选保留
    ModelingSession().apply(observation_json, "set_hp", {"n_estimators": 25})
    r2 = ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    assert r2.biz["cursor"]["H"] == {
        "n_estimators": 25,
        "max_depth": {"kind": "continuous", "lo": 3, "hi": 5, "step": None},
    }
    r3 = ModelingSession().apply(observation_json, "select_model", {"method": "XGB"})
    assert r3.biz["cursor"]["H"] == {}


def test_cursor_single_table_last_write_wins(sessions_root, reg_csv):
    """#66 单表 H：set_hp/set_hp_space 写同一槽位——覆盖显式可观测（note 记前后值）、
    rollback 弹栈回退；同参数不可能同时持有 pin 与空间两份值。"""
    observation_json, s = _start(sessions_root, reg_csv)
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    ModelingSession().apply(observation_json, "set_hp_space", {"max_depth": [3, 5]})
    r = ModelingSession().apply(observation_json, "set_hp", {"max_depth": 4})  # 空间 → pin（显式覆盖）
    assert r.biz["cursor"]["H"]["max_depth"] == 4  # 唯一槽位，空间值不再并存
    note = _log(sessions_root, observation_json)[-1]["note"]
    assert "max_depth" in note and "pin 4" in note and "空间" in note  # 覆盖前后值入决策日志

    r2 = ModelingSession().apply(observation_json, "set_hp_space", {"max_depth": [4, 6]})  # pin → 空间（显式覆盖）
    assert r2.biz["cursor"]["H"]["max_depth"] == {"kind": "continuous", "lo": 4, "hi": 6, "step": None}
    note2 = _log(sessions_root, observation_json)[-1]["note"]
    assert "pin 4" in note2 and "空间" in note2

    rr = ModelingSession().rollback(observation_json)  # 弹栈回退最后一次写（set_hp_space）
    assert rr.biz["cursor"]["H"]["max_depth"] == 4
    manifest = _state(sessions_root, observation_json)
    assert "h_space" not in manifest["cursor"] and all("h_space" not in snap for snap in manifest["snapshots"])


def test_set_seed_updates_cursor(sessions_root, reg_csv):
    observation_json, s = _start(sessions_root, reg_csv)
    r = ModelingSession().apply(observation_json, "set_seed", {"seed": 7})
    assert r.biz["cursor"]["seed"] == 7 and r.validation.steps == 0
    with pytest.raises((TypeError, ValueError)):
        ModelingSession().apply(observation_json, "set_seed", {"seed": "bad"})


def test_select_fe_guards_and_slot_update(sessions_root, cat_csv):
    """FE = 光标槽位：守卫按 cursor.m 的 structure；零步费。"""
    observation_json, s = _start(sessions_root, cat_csv)
    with pytest.raises(RuntimeError, match="select_model"):
        ModelingSession().apply(observation_json, "select_FE", {"node": "onehot_encoder"})
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    ModelingSession().apply(observation_json, "select_FE", {"node": "ordinal_encoder"})
    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    r = ModelingSession().apply(observation_json, "select_FE", {"node": "onehot_encoder"})
    assert r.biz["cursor"]["F"]["cat"] == "onehot" and r.validation.steps == 1  # 只有 run_hpo 吃步
    with pytest.raises(ValueError, match="已是"):
        ModelingSession().apply(observation_json, "select_FE", {"node": "onehot_encoder"})
    with pytest.raises(ValueError, match="冗余"):
        ModelingSession().apply(observation_json, "select_FE", {"node": "standard_scaler"})  # RF scaling_need=False
    with pytest.raises(ValueError, match="词表"):
        ModelingSession().apply(observation_json, "select_FE", {"node": "nope_encoder"})


def test_run_hpo_refuses_encode_method_with_empty_cat_slot_without_rewriting_cursor(sessions_root, cat_csv):
    """run_hpo 的结构门只放行或拒绝（#275 裁定 3——自动装配退役）：需编码的方法（RF，
    design_hint ``cat_support=encode``）× 数据含类别列 × 类别槽为空 → 拒绝，文案带触发它的
    那条先验与修法；光标 ``F.cat`` 不被机器改写（此前悄悄改成 ordinal）。计算动作拒绝
    同样吃步（#225）。"""
    observation_json, s = _start(sessions_root, cat_csv)
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    with pytest.raises(ValueError, match="cat_support=encode") as rejected:
        ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    message = str(rejected.value)
    assert "`RF`" in message and "select_FE" in message and "ordinal_encoder" in message, message
    state = _state(sessions_root, observation_json)
    assert state["cursor"]["F"] == {"cat": "passthrough", "num": "passthrough"}  # 光标原值
    assert state["models"] == {}  # 未入账
    assert state["steps"] == 1  # 计算动作拒绝同样吃步
    rec = _log(sessions_root, observation_json)[-1]
    assert rec["action"] == "run_hpo" and rec["failed"] is True and "cat_support=encode" in rec["note"]

    ModelingSession().apply(observation_json, "select_FE", {"node": "ordinal_encoder"})  # 按修法设类别槽
    r = ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    assert r.biz["board"]["RF|ordinal|passthrough"]["u_inner"] is not None


def test_method_unavailable_mid_session_face_shrinks_and_select_refuses(sessions_root, reg_csv, request):
    """开局可用、会话中途不可用（#271 清单只含可用 + #275 裁定 1 机器面只出可用）：

    - 观测面 ``face`` 随当前可用性缩（候选面本身不缩——冻结协议照旧）
    - 点名卡内已声明、当前不可用的方法 → 拒绝并报原生原因（不是「未在卡声明」）
    - 已在光标上的方法变得不可用：结构声明照读得到（``registry.method_meta`` 单方法
      读取——FE 守卫按声明裁决），拒绝归计算动作——不产生裸 KeyError
    """
    from mflowy.model import registry

    observation_json, s = _start(sessions_root, reg_csv, methods=("RF", "XGB"))
    ModelingSession().apply(observation_json, "select_model", {"method": "XGB"})  # 开局时可用
    request.getfixturevalue("thin_local")  # 中途切换：瘦装 + local——XGB 不可用
    assert "XGB" not in registry.modeling_methods()

    assert set(ModelingSession().observe(observation_json).biz["face"]) == {"RF"}
    with pytest.raises(ValueError, match="原生类别支持"):  # 光标方法的声明读得到——FE 守卫按声明裁决
        ModelingSession().apply(observation_json, "select_FE", {"node": "onehot_encoder"})
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    with pytest.raises(ValueError, match=r"候选 'XGB' 当前环境不可用：No module named 'xgboost'"):
        ModelingSession().apply(observation_json, "select_model", {"method": "XGB"})  # 不可点选
    assert ModelingSession().observe(observation_json).biz["cursor"]["m"] == "RF"


def test_not_in_card_error_lists_only_available_candidates(sessions_root, reg_csv, request):
    """「未在卡 candidates 声明」的报错清单只取可用面（#275 裁定 1——与 ``face``、点名拒绝同
    口径）：卡内含当前不可用的 XGB 时，清单里只出现可点选的 RF。"""
    observation_json, s = _start(sessions_root, reg_csv, methods=("RF", "XGB"))
    request.getfixturevalue("thin_local")  # 中途切换：瘦装 + local——XGB 不可用

    with pytest.raises(ValueError, match=r"未在卡 candidates 声明（可用候选：\['RF'\]）") as rejected:
        ModelingSession().apply(observation_json, "select_model", {"method": "SVM"})
    assert "XGB" not in str(rejected.value)


def test_select_model_method_in_card_but_no_longer_declared_reports_true_cause(sessions_root, reg_csv, monkeypatch):
    """卡内有、但当前不在已声明方法清单（方法模块装载失败被跳过 / 所在插件已卸载）：点名它的
    报错说真实原因，不冒充「未在卡 candidates 声明」；候选清单照旧只取可用面。"""
    import mflowy.driver.discover as discover_mod

    observation_json, s = _start(sessions_root, reg_csv, methods=("RF", "XGB"))
    real = discover_mod._DEFAULT_CATALOG

    class _XGBUnreadable:  # adapter 缝位替身：只让 XGB 读不到条目，其余委托真目录
        def node(self, key):
            if key == "model__XGB":
                raise ImportError("No module named 'inside_xgboost'")
            return real.node(key)

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _XGBUnreadable())
    with pytest.raises(ValueError, match="在卡 candidates 内") as rejected:
        ModelingSession().apply(observation_json, "select_model", {"method": "XGB"})
    message = str(rejected.value)
    assert "`XGB`" in message and "可用候选：['RF']" in message and "未在卡" not in message, message


def test_run_hpo_returns_delta_reward_and_writes_study(sessions_root, reg_csv):
    """run_hpo：新键 reward = u_inner；study sqlite 落会话目录；OOF 观察面挂 run。"""
    observation_json, s, r = _hpo(sessions_root, reg_csv, n_trials=2)
    _floor_observation(r)
    assert r.validation.reward is not None and r.validation.steps == 1
    assert r.biz["board"][_K_RF]["u_inner"] == r.validation.reward
    m = _state(sessions_root, observation_json)
    assert (Path(observation_json).parent / m["models"][_K_RF]["study"]).exists()
    oof = m["models"][_K_RF]["oof"]
    assert oof["run_id"]  # OOF 工件挂父 run 工件树（#95 项4）——真源 = run_artifacts 清单
    from mflowy.utils.mlflow import run_artifacts

    assert "oof_y_pred.parquet" in run_artifacts(oof["run_id"])
    entry = m["models"][_K_RF]
    assert entry["u"] is None and entry["run_id"] is None and not entry["frozen"]  # no-peeking：无 holdout 面
    assert "holdout_y_pred" not in json.dumps(entry)


def test_compute_action_keeps_stdout_clean_for_the_observation(sessions_root, reg_csv, capsys, caplog):
    """通道纪律（红线 4）：计算动作期间节点的过程输出收进节点链输出窗口——会话工具的
    stdout 只回观测 JSON 的单文档（CLI 调用方按文档解析；local 形态下曾混入节点 print，
    #263 真跑钉出），诊断不丢：窗口收口转 logger。"""
    observation_json, s = _start(sessions_root, reg_csv)
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    capsys.readouterr()  # 清窗：只收计算动作期间
    with caplog.at_level(logging.INFO, logger=ms.__name__):
        r = ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})

    assert r.validation.steps == 1
    assert capsys.readouterr().out == ""
    assert "run_hpo" in caplog.text and "节点链输出" in caplog.text


def test_taylor_report_keeps_stdout_clean_for_the_observation(sessions_root, cls_csv, capsys, caplog):
    """通道纪律第二入口：泰勒的 y_test 回源重构在进程内直跑 x_y（任务类型推断打印）——
    不借 provider 桥，同一节点链输出窗口收口：stdout 只回结果，过程输出转 logger。"""
    observation_json, s, _ = _cls_hpo(sessions_root, cls_csv, "RF")
    ModelingSession().apply(observation_json, "final_train_test")
    run_id = _state(sessions_root, observation_json)["models"][_K_RF]["run_id"]
    capsys.readouterr()  # 清窗：只收泰勒门面期间
    with caplog.at_level(logging.INFO, logger=ms.__name__):
        out = ModelingSession().taylor_report(observation_json, [run_id])

    assert out["figure"] is None  # 分类交付不出统计面
    assert capsys.readouterr().out == ""
    assert "taylor_report" in caplog.text and "节点链输出" in caplog.text


def test_final_train_test_reports_holdout_utility_on_the_session_metric(sessions_root, reg_csv):
    """终评效用与内层搜索同尺：会话 metric ≠ 任务缺省（回归缺省 MAE）时终训计划须携带
    scoring——否则 holdout u 退回 −MAE、与 u_inner（R²）不同尺，板面名次与收局
    terminal_utility 失真，且本地路径与按会话指标重算的远程路径不一致（#264 全流程链
    原型钉出）。"""
    observation_json, s = _start(sessions_root, reg_csv, metric="r2")
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 2})
    ModelingSession().apply(observation_json, "final_train_test")
    entry = _state(sessions_root, observation_json)["models"][_K_RF]

    assert entry["u"] == round(entry["metrics"]["target"]["r2"], 4)  # 代表指标直取
    assert entry["u"] != -round(entry["metrics"]["target"]["mae"], 4)  # 不是任务缺省的 −MAE（不同尺）
    [plan] = (Path(observation_json).parent / "plans").glob("final_*.yaml")
    assert "scoring: r2" in plan.read_text(encoding="utf-8")  # 执行合同携带代表指标：重放与执行事实同一


def test_run_hpo_trials_stay_pure_search_evidence(sessions_root, reg_csv):
    """objective 纯度（θ* 探针裁定的对偶面）：trial user_attrs 只携带搜索证据
    （scores）——诊断类读写（train 折分等）不进搜索热路径，体征证据住 θ* 探针。"""
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=2)
    m = _state(sessions_root, observation_json)
    import optuna

    study_file = m["models"][_K_RF]["study"]
    study = optuna.load_study(study_name=_K_RF, storage=f"sqlite:///{Path(observation_json).parent / study_file}")
    best = study.best_trial
    assert set(best.user_attrs) == {"scores"}  # 纯搜索证据——诊断零残留


def test_final_train_test_freezes_and_reads_holdout_once(sessions_root, reg_csv, monkeypatch):
    """final_train_test：先搜后店 + holdout 恰一次 + combo 冻结（同键不可再搜索）。

    #66：终训走 modeling 工具（JobProvider DAG）——u_full/副产物指针/plan 同一工件
    （交付的 plan_yaml 就是那次终训本身，重放承诺与执行事实同一）。"""
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=2)
    r = ModelingSession().apply(observation_json, "final_train_test")
    _floor_observation(r)
    assert r.validation.reward == 0 and r.validation.steps == 2
    m = _state(sessions_root, observation_json)
    entry = m["models"][_K_RF]
    assert entry["frozen"] and entry["u"] is not None and entry["run_id"]
    # 副产物指针（s 自描述）：X_test/y_test/y_pred parquet 随终训 run 落 mlflow 工件
    assert entry["byproducts"] == {"y_pred": "y_pred.parquet"}  # 对齐裁定二轮：X_test/y_test 退役
    from mflowy.utils.mlflow import run_artifacts

    arts = run_artifacts(entry["run_id"])
    assert {"y_pred.parquet"} <= set(arts) and "X_test.parquet" not in arts and "y_test.parquet" not in arts
    assert (Path(observation_json).parent / f"loader_{_K_RF.replace('|', '__')}_v1.pkl").exists()
    with pytest.raises(RuntimeError, match="冻结"):
        ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    with pytest.raises(RuntimeError, match="冻结"):
        ModelingSession().apply(observation_json, "final_train_test")


def test_final_train_test_delivers_search_time_evidence(sessions_root, reg_csv):
    """story 11：终训交付的恒是被 inner CV 评估过的证据配置——搜后误改 pin 不进
    唯一一次 holdout 读（final_params = 搜索时刻快照 ∪ θ*，plan 同源）。"""
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=2)
    m_before = _state(sessions_root, observation_json)
    evidence = dict(m_before["models"][_K_RF]["evidence"])
    ModelingSession().apply(observation_json, "set_hp", {"n_estimators": 999})  # 搜后改 pin（噪声注入）
    ModelingSession().apply(observation_json, "final_train_test")
    entry = _state(sessions_root, observation_json)["models"][_K_RF]
    assert entry["final_params"]["n_estimators"] == evidence["n_estimators"]  # 快照胜出
    assert entry["final_params"]["n_estimators"] != 999
    assert set(entry["final_params"]) >= set(entry["best_params"])  # θ* 并入


def test_final_train_test_requires_prior_search(sessions_root, reg_csv):
    """先搜后门店：未搜直训不合法（候选清单带已搜键）。"""
    observation_json, s = _start(sessions_root, reg_csv)
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    with pytest.raises(ValueError, match="先搜后店"):
        ModelingSession().apply(observation_json, "final_train_test")
    with pytest.raises(RuntimeError, match="select_model"):
        sid2, _s2 = _start(sessions_root, reg_csv)
        ModelingSession().apply(sid2, "final_train_test")


def test_id_columns_same_data_face(sessions_root, reg_csv, tmp_path):
    """id_columns 同数据面（CR 修订）：x_y 物化期剔除（划分/搜索/终训同一 X），
    终训 plan 显式携带 id_columns——DAG 重放面与会话面逐位同一，ID 泄漏结构性消失。"""
    df = pd.read_csv(reg_csv)
    df.insert(0, "row_id", np.arange(len(df)))  # 泄漏代理列（行号）；insert 值面收 ndarray
    p = tmp_path / "reg_id.csv"
    df.to_csv(p, index=False)

    observation_json, s = ModelingSession().load_or_start(
        file_path=str(p),
        cv_card=CV_CARD,
        card=CARD,
        task="regression",
        id_columns=["row_id"],
        candidates=[{"method": "RF", "baseline": True}],
        max_steps=8,
    )
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    ModelingSession().apply(observation_json, "set_hp", {"n_estimators": 15})
    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    r = ModelingSession().apply(observation_json, "final_train_test")

    import pickle as _pkl

    with open(Path(observation_json).parent / "split.pkl", "rb") as f:
        ts = _pkl.load(f)
    assert "row_id" not in ts.X_train.columns and "row_id" not in ts.X_test.columns  # 会话面剔除
    v = ModelingSession().finish(observation_json, pdf=_pdf(tmp_path))
    yml_text = v.deliverables[_K_RF]["plan_yaml"]
    assert "id_columns:" in yml_text and "row_id" in yml_text  # plan 面显式携带（重放同面）
    assert r.biz["board"][_K_RF]["u"] is not None  # 终训 DAG 正常跑通（x_y 剔除后无 ID 列）


# ── 门：预算 / 终态 / 词表 ───────────────────────────────────────────────────


def test_budget_only_counts_compute_actions(sessions_root, reg_csv):
    observation_json, s = _start(sessions_root, reg_csv, max_steps=1)
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    ModelingSession().apply(observation_json, "set_seed", {"seed": 3})  # 零步费——预算不吃
    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    with pytest.raises(RuntimeError, match="预算"):
        ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})


def test_terminal_empty_action_face(sessions_root, reg_csv, tmp_path):
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=1)
    ModelingSession().apply(observation_json, "final_train_test")
    ModelingSession().finish(observation_json, pdf=_pdf(tmp_path))
    assert ModelingSession().observe(observation_json).validation.finished is True  # 终态照常可观测（观测不是动作）
    with pytest.raises(RuntimeError, match="终态"):
        ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    with pytest.raises(RuntimeError, match="终态"):
        ModelingSession().apply(observation_json, "select_model", {"method": "RF"})


def test_word_list_is_nine_action_faces(sessions_root, reg_csv):
    """词表 = 九动作面（done=finish 控制面独立入口）；旧词表词（方法名直 apply）退役。"""
    observation_json, s = _start(sessions_root, reg_csv)
    with pytest.raises(ValueError, match="词表"):
        ModelingSession().apply(observation_json, "RF", {"n_trials": 1})
    with pytest.raises(ValueError, match="词表"):
        ModelingSession().apply(observation_json, "ordinal_encoder")


def test_run_hpo_rejects_extra_params(sessions_root, reg_csv):
    """run_hpo 参数面 = n_trials——pin/收窄走配置动作（防第三入口）。计算动作
    拒绝同样吃步（#225 失败吃步）：失败条目进决策日志（r=None、错误入 note）。"""
    observation_json, s = _start(sessions_root, reg_csv)
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    with pytest.raises(ValueError, match="set_hp"):
        ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1, "max_depth": 4})
    rec = _log(sessions_root, observation_json)[-1]
    assert rec["action"] == "run_hpo" and rec["failed"] is True and rec["r"] is None
    assert "set_hp" in rec["note"]
    r = ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    assert r.validation.steps == 2  # 失败尝试 + 成功尝试各吃一步


# ── 增量 study：目标同一性判据 ───────────────────────────────────────────────


def test_rerun_deepens_reuses_trials(sessions_root, reg_csv):
    """重跑加深 = 增量续跑：trial 数累计（2+3=5），不从头。"""
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=2)
    r2 = ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 3})
    m = _state(sessions_root, observation_json)
    assert m["models"][_K_RF]["n_trials_at_last_eval"] == 5
    assert r2.validation.steps == 2


def test_space_narrowing_continues_but_seed_reopens(sessions_root, reg_csv):
    """空间收窄继续（判据=目标同一性）；seed 变 = 目标变 = study 重开（trial 清零）。"""
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=2)
    ModelingSession().apply(observation_json, "set_hp_space", {"max_depth": [3, 5]})
    r2 = ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 2})
    m = _state(sessions_root, observation_json)
    assert m["models"][_K_RF]["n_trials_at_last_eval"] == 4  # 收窄继续

    ModelingSession().apply(observation_json, "set_seed", {"seed": 99})
    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    m2 = _state(sessions_root, observation_json)
    assert m2["models"][_K_RF]["n_trials_at_last_eval"] == 1  # seed 变重开
    assert r2.validation.reward is not None


def test_delta_reward_relative_to_last_eval(sessions_root, reg_csv, monkeypatch):
    """Δu_inner 数值断言：第二次 run 的 reward = 新最优 − 账本上次最优。"""
    observation_json, s, r1 = _hpo(sessions_root, reg_csv, n_trials=2)
    m = _state(sessions_root, observation_json)
    prev = m["models"][_K_RF]["u_inner"]
    r2 = ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 4})
    m2 = _state(sessions_root, observation_json)
    assert r2.validation.reward == pytest.approx(m2["models"][_K_RF]["u_inner"] - prev, abs=1e-6)
    assert r1.validation.reward == prev  # 新键 reward = u_inner


# ── rollback：光标回退、账本与盘一致 ────────────────────────────────────────


def test_rollback_cursor_only_board_never_diverges(sessions_root, reg_csv):
    """rollback：光标（H/F）回退、study/账本保留——盘上 append-only 真源不分叉。"""
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=2)
    ModelingSession().apply(observation_json, "set_hp", {"n_estimators": 55})
    r = ModelingSession().rollback(observation_json)
    assert r.biz["cursor"]["H"] == {}  # set_hp 回退
    m = _state(sessions_root, observation_json)
    assert m["models"][_K_RF]["n_trials_at_last_eval"] == 2  # 账本不动
    assert (Path(observation_json).parent / m["models"][_K_RF]["study"]).exists()  # study 保留


def test_rollback_restores_fe_slot(sessions_root, cat_csv):
    observation_json, s, _ = _hpo(sessions_root, cat_csv, fe=("ordinal_encoder",), n_trials=1)
    ModelingSession().apply(observation_json, "select_FE", {"node": "onehot_encoder"})
    r = ModelingSession().rollback(observation_json)
    assert r.biz["cursor"]["F"]["cat"] == "ordinal" and r.validation.steps == 1  # 步数不回补


# ── finish（done）：verdict 从账本聚合 ───────────────────────────────────────


def test_finish_delivers_frozen_combos_idempotent(sessions_root, reg_csv, tmp_path):
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=2)
    ModelingSession().apply(observation_json, "final_train_test")
    v = ModelingSession().finish(observation_json, pdf=_pdf(tmp_path))
    again = ModelingSession().finish(observation_json, pdf=_pdf(tmp_path))  # 同报告源重入 = 幂等重导出
    _floor_verdict(v)
    assert v.accepted is True
    assert v.terminal_utility["u"][_K_RF] is not None
    assert v.deliverables[_K_RF]["loader"] and v.deliverables[_K_RF]["plan_yaml"]
    assert v.terminal_utility["report"]["file"] == "deliverables/final_report.pdf"  # 收编报告进交付面
    assert again.deliverables == v.deliverables  # 重入幂等


def test_finish_requires_frozen_combo(sessions_root, reg_csv):
    """无 final_train_test 过的 combo → 拒收 verdict（拒收后可续局——与 data 域 θ 门
    同一契约路；文件检查在冻结面之后，拒收不触达）。"""
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=1)
    rej = ModelingSession().finish(observation_json, pdf="/no/such/report.pdf")
    assert rej.accepted is False and "final_train_test" in (rej.reason or "")
    assert rej.deliverables == {} and rej.decision_log  # 无交付面、审计面在场
    # 拒收后可续局：终训后同 pdf 路径收局成功（文件此时才被检查）
    ModelingSession().apply(observation_json, "final_train_test")
    with pytest.raises(ValueError, match="报告文件不存在"):
        ModelingSession().finish(observation_json, pdf="/no/such/report.pdf")


def test_finish_plan_replays(sessions_root, reg_csv, tmp_path):
    """接缝（model→driver）：终训即 plan 执行——交付的 plan_yaml（from_run_id 引用
    会话划分 + 证据配置全 pin）重放走 training 行为，产物与账本指针同一。"""
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=2)
    ModelingSession().apply(observation_json, "final_train_test")
    v = ModelingSession().finish(observation_json, pdf=_pdf(tmp_path))
    yml_text = v.deliverables[_K_RF]["plan_yaml"]
    m = _state(sessions_root, observation_json)
    assert "- cv__load:" in yml_text and m["split"]["run_id"] in yml_text  # 划分按引用复用
    assert "target: " in yml_text and "targets:" not in yml_text  # 单目标任务面

    from mflowy.driver.builder import Builder
    from mflowy.utils.path import reset_task_dir, set_task_dir

    yml = tmp_path / "replay.yaml"
    yml.write_text("name: replay\ndescription: 会话终态计划重放\nflow:\n" + yml_text, encoding="utf-8")
    token = set_task_dir(yml)
    try:
        result = Builder(str(yml)).build().run()
    finally:
        reset_task_dir(token)
    assert result.status == "finished", result.error


def test_abandon_closes_all_planes(sessions_root, reg_csv):
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=1)
    ack = ModelingSession().abandon(observation_json, reason="改协议重开")
    assert ack["abandoned"] is True
    assert ModelingSession().observe(observation_json).validation.abandoned is True
    with pytest.raises(RuntimeError, match="终态"):
        ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    with pytest.raises(RuntimeError, match="弃局"):  # 壳 finish_ctx 的弃局门（改协议重开走新会话）
        ModelingSession().finish(observation_json, pdf="/no/such/report.pdf")


# ── observe：读时投影（#117/#120——菜单退役，π 读观测自构动作） ──────────────


def test_findings_drive_only_same_combo(sessions_root, cat_csv):
    """#66 story 17：观测的 findings 只投影本 combo 键（规则与 LLM 同粒度）——π 读到的
    证据不来自另一个 FE 组合。

    #84 注记：确定性依赖 run_hpo 的 search study sampler 带 seed（节点 ``random_state`` →
    ``search_ml`` → ``TPESampler(seed=…)``）——
    曾走未钉缺省 sampler，θ* 每进程漂移导致本用例非确定性失败。"""
    observation_json, s = _start(sessions_root, cat_csv)
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    ModelingSession().apply(observation_json, "select_FE", {"node": "ordinal_encoder"})
    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})  # RF|ordinal
    ModelingSession().apply(observation_json, "select_FE", {"node": "onehot_encoder"})
    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})  # RF|onehot
    k_ordinal = "RF|ordinal|passthrough"
    ModelingSession().apply(
        observation_json,
        "report_findings",
        {
            "key": k_ordinal,
            "findings": [{"kind": "fold_std", "severity": 0.9, "evidence": {"cv": 0.5}, "message": "折间不稳-ordinal"}],
        },
    )  # #236：report_findings 收编九动作面（工具面 modeling_report_findings 薄别名）
    o = ModelingSession().observe(observation_json)  # 光标在 RF|onehot
    assert all(f.get("message") != "折间不稳-ordinal" for f in o.biz["findings"])  # 证据不跨 FE 组合
    ModelingSession().apply(observation_json, "select_FE", {"node": "ordinal_encoder"})  # 光标回 RF|ordinal
    o2 = ModelingSession().observe(observation_json)
    assert any(f.get("message") == "折间不稳-ordinal" and f["key"] == k_ordinal for f in o2.biz["findings"])


def test_run_hpo_theta_deterministic_across_studies(sessions_root, cat_csv):
    """#84 随机源钉测：同 seed 两个全新会话（各自全新 study）首 trial 建议逐位一致
    ——sampler 随 seed 建（曾未钉：每个新 study 的缺省 TPESampler 各自吃熵，θ* 漂移）。"""
    thetas = []
    for _ in range(2):
        observation_json, s = _start(sessions_root, cat_csv)
        ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
        ModelingSession().apply(observation_json, "select_FE", {"node": "ordinal_encoder"})
        ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
        thetas.append(_state(sessions_root, observation_json)["models"]["RF|ordinal|passthrough"]["best_params"])
    assert thetas[0] == thetas[1], thetas


def test_observe_projection_covers_decision_faces(sessions_root, reg_csv):
    """观测读时投影 = π 的决策面（原菜单的证据上浮）：开局 = 候选方法超参面（动态维可收窄 /
    静态常量可 pin）；选模型后 = combo 键；搜索后 = 账本摘要（θ*/u_inner/冻结旗）。
    #226 ③ 计算语义：observe 对真态只读（决策日志/真态工件逐字节不动）、观测派生
    面（observation.json）写盘。"""
    observation_json, s = _start(sessions_root, reg_csv, methods=("RF", "XGB"))
    o = ModelingSession().observe(observation_json)
    _floor_observation(o)
    assert set(o.biz["face"]) == {"RF", "XGB"}  # 候选方法超参面全集（不截断选项）
    assert set(o.biz["face"]["RF"]) == {"dynamic", "static"}
    assert o.biz["combo_key"] is None and o.biz["models"] == {}

    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    assert ModelingSession().observe(observation_json).biz["combo_key"] == _K_RF

    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    disk = {
        p.name: p.read_bytes()
        for p in Path(observation_json).parent.iterdir()
        if p.is_file()
        if p.name != "observation.json"
    }
    entry = ModelingSession().observe(observation_json).biz["models"][_K_RF]
    assert entry["u_inner"] is not None and entry["best_params"] and entry["frozen"] is False
    assert {
        p.name: p.read_bytes()
        for p in Path(observation_json).parent.iterdir()
        if p.is_file()
        if p.name != "observation.json"
    } == disk  # 零转移：真态工件与决策日志逐字节不动

    ModelingSession().apply(observation_json, "final_train_test")
    assert ModelingSession().observe(observation_json).biz["models"][_K_RF]["frozen"] is True  # 冻结事实可见


# ── split 身份 tag 落 run ───────────────────────────────────────────────────


def test_run_tags_carry_split_identity(sessions_root, reg_csv):
    """mlflow 拿血缘认证不拿工件：run tag 补划分身份（run_id 引用/session 归属）。

    #275 改名契约（BREAKING）：方法标签键 = ``mflowy.method``（旧键 ``mflowy.family`` 不再写），
    账本条目与观测摘要的方法键 = ``method``。"""
    observation_json, s, _ = _hpo(sessions_root, reg_csv, n_trials=1)
    m = _state(sessions_root, observation_json)
    import mlflow

    entry = m["models"][_K_RF]
    assert entry["method"] == "RF" and "family" not in entry  # 账本条目键
    assert ModelingSession().observe(observation_json).biz["models"][_K_RF]["method"] == "RF"  # 观测摘要键
    tags = mlflow.get_run(entry["oof"]["run_id"]).data.tags
    assert tags["mflowy.split_run_id"] == m["split"]["run_id"]
    assert tags["mflowy.method"] == "RF" and "mflowy.family" not in tags  # 血缘 tag 键（run_hpo）
    assert (
        tags["mflowy.session_id"] == Path(observation_json).parent.name
    )  # tag 面短名（内部寻址），锚 = 状态文件绝对路径
    split_tags = mlflow.get_run(m["split"]["run_id"]).data.tags
    assert split_tags["mflowy.method"] == ""  # 开局血缘 tag 同键（非模型步 run：方法留空）


# ── B2 分类会话回归钉（#72）：run_hpo 的 OOF proba 路径（sklearn encode=True 传
#    标签编码 ndarray y）五个内置方法必经——此前会话测试全 task="regression" 漏网 ──────────


@pytest.fixture
def cls_csv(tmp_path) -> str:
    """三分类合成数据（30/类 × 3，可分簇心）——iris 同构小规模。"""
    n_per = 30
    rng = np.random.default_rng(11)
    rows, labels = [], []
    centers = [rng.normal(size=4) * 3 for _ in range(3)]
    for k, c in enumerate(centers):
        for _ in range(n_per):
            rows.append(c + rng.normal(size=4))
            labels.append(k)
    df = pd.DataFrame(
        rows, columns=pd.Index([f"f{i}" for i in range(4)])
    )  # 显式 Index：list[str] 在 stub 重载怪癖下不过
    df["target"] = labels
    p = tmp_path / "cls.csv"
    df.to_csv(p, index=False)
    return str(p)


def _cls_hpo(root, csv, method: str):
    """最短分类合法链：start(classification) → select_model → run_hpo。"""
    observation_json, s = ModelingSession().load_or_start(
        file_path=csv,
        cv_card=CV_CARD,
        card={"domain": "分类测试", "target": "target"},
        task="classification",
        metric="f1",
        max_steps=8,
        candidates=[{"method": f, "baseline": f == method} for f in ("RF", "XGB", "LGBM", "CAT")],
    )
    ModelingSession().apply(observation_json, "select_model", {"method": method})
    return observation_json, s, ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})


@pytest.mark.parametrize("method", ["RF", "XGB", "LGBM", "CAT"])
def test_classification_run_hpo_all_methods(sessions_root, cls_csv, method):
    """分类会话 run_hpo 方法面回归：搜索 + OOF（含 proba encode 路径）全绿，产物落 run。"""
    observation_json, s, r = _cls_hpo(sessions_root, cls_csv, method)
    key = f"{method}|passthrough|passthrough"
    m = _state(sessions_root, observation_json)
    entry = m["models"][key]
    assert entry["u_inner"] is not None and entry["oof"]["run_id"]
    from mflowy.utils.mlflow import download_run_artifact

    oof_path = download_run_artifact(entry["oof"]["run_id"], entry["oof"]["y_pred"])
    assert len(pd.read_parquet(oof_path)) == 72  # train 侧逐行 OOF（#95 项4：寻址走 run 工件树）
    assert r.validation.reward is not None


def test_classification_run_hpo_mlp(sessions_root, cls_csv):
    """分类会话 run_hpo MLP（torch 环境守卫）：全 pin 退化形（n_trials=1）+ OOF proba。"""
    pytest.importorskip("torch")
    observation_json, s = ModelingSession().load_or_start(
        file_path=cls_csv,
        cv_card=CV_CARD,
        card={"domain": "分类测试", "target": "target"},
        task="classification",
        metric="f1",
        max_steps=8,
        candidates=[{"method": "MLP", "baseline": True}],
    )
    ModelingSession().apply(observation_json, "select_model", {"method": "MLP"})
    ModelingSession().apply(observation_json, "set_hp", {"max_epochs": 2, "batch_size": 16, "hidden_dims": [8]})
    r = ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 1})
    m = _state(sessions_root, observation_json)
    entry = m["models"]["MLP|passthrough|passthrough"]
    assert entry["u_inner"] is not None and r.validation.reward is not None


def test_catboost_category_nan_fail_loud():
    """P1-5 守卫：类别列 NaN 入 CAT —— 指路 ValueError，不再直达 CatBoostError 内部异常。"""
    from mflowy.model.model._catboost import model_cls
    from mflowy.model.model.types import TASKTYPE

    X = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0],
            "cat": pd.Categorical(["a", None, "b", "a"]),  # 类别列含 NaN
        }
    )
    y = pd.DataFrame({"target": [0, 1, 0, 1]})
    est = model_cls[TASKTYPE.CLASSIFICATION](iterations=2)
    with pytest.raises(ValueError, match="NaN"):
        est.fit(X, y)


def test_rollback_after_rerun_preserves_deliverables(sessions_root, reg_csv, tmp_path):
    """#89 ④片 M5 验收（model 侧）：冻结 combo 的 loader/plan 在回滚与重跑后完好。

    append-only 账本 + freeze-once（同键不可再终训）⇒ 已交付/将交付指针永不
    悬空——loader/plan 文件名带冻结世代 _v{n}（规格字面：freeze-once ⇒ 恒 v1，
    世代位显式留名与 data 域 v{n}.parquet 同纪律），光标回退不动账本与冻结面。
    """
    from mflowy.utils.file import sha256_of

    observation_json, s = _start(sessions_root, reg_csv, methods=("RF", "XGB"))
    ModelingSession().apply(observation_json, "select_model", {"method": "RF"})
    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 2})
    ModelingSession().apply(observation_json, "final_train_test")  # RF 冻结 + loader/plan 落盘
    loader_file = Path(observation_json).parent / f"loader_{_K_RF.replace('|', '__')}_v1.pkl"
    plan_file = Path(observation_json).parent / "plans" / f"final_{_K_RF.replace('|', '__')}_v1.yaml"
    sha_before = sha256_of(loader_file)
    assert plan_file.exists()

    ModelingSession().rollback(observation_json)  # 光标回退（账本/冻结面不动——盘上 append-only）
    ModelingSession().apply(observation_json, "select_model", {"method": "XGB"})  # 重跑另一 combo
    ModelingSession().apply(observation_json, "set_hp", {"n_estimators": 15})
    ModelingSession().apply(observation_json, "run_hpo", {"n_trials": 2})
    ModelingSession().apply(observation_json, "final_train_test")

    # 旧分支工件零变更；指针仍可载
    assert sha256_of(loader_file) == sha_before
    assert ms.load_loader(Path(observation_json).parent.name, _K_RF) is not None  # loader 寻址面 = 会话目录名（id）

    v = ModelingSession().finish(observation_json, pdf=_pdf(tmp_path))
    delivered = v.deliverables
    assert set(delivered) == {_K_RF, "XGB|passthrough|passthrough"}  # 双冻结 combo 全交付
    assert Path(delivered[_K_RF]["loader"]) == loader_file  # 绝对路径直传（#242 债清偿），文件名自带世代指针
    assert loader_file.is_file()
