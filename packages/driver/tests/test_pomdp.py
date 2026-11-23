"""pomdp 契约：pydantic 投影类型（四件封闭模型）/ POMDPSessionHandle 服务面 + 倒置契约。

seam 即 interface，测试即消费方（先例：test_reflect.py）——只测外部行为。
样本即独立真源：issue #29 类型表 + #89 会话基座设计 + #117/#120 换血（propose
出局、observe 入局）+ #226 基座重构（① Observation 四件/session_id 出观测；
② load_or_start 生命周期；⑧ 先验生命周期契约）+ #226 2026-11-19 倒置裁定集
（Handler[S,P] / Action / Settlement / Observation[S,P] 泛型）+ #260 裁定集
（ObservationManager 能力视图 / SetObservationCallback——set(o′) 契内 commit 缝；
StepResult[S] 退役），非实现回填。
"""

import importlib
import inspect
import typing
from contextlib import AbstractContextManager
from typing import Any, TypeVar

import pytest
from mflowy.driver.pomdp import (
    TOP_K_DECISIONS,
    Action,
    FinishVerdict,
    Handler,
    Observation,
    ObservationManager,
    ObservationValidation,
    POMDPSessionHandle,
    SetObservationCallback,
    Settlement,
)
from pydantic import BaseModel, ConfigDict, ValidationError


def _type_params(protocol: type) -> tuple[TypeVar, TypeVar]:
    """协议的两个 PEP 695 类型参（S, P）——收窄为 TypeVar 以构造类型别名。"""
    return typing.cast("tuple[TypeVar, TypeVar]", protocol.__type_params__)


def _hints(protocol: type, member: str) -> dict[str, Any]:
    """协议方法注解求值（类型参经 localns 注入）——按独立构造的类型对象比对，不回抄
    源码字符串。"""
    s_type, p_type = _type_params(protocol)
    return typing.get_type_hints(getattr(protocol, member), localns={"S": s_type, "P": p_type})


class TestExports:
    def test_contract_surface(self):
        """会话 SDK 契约面：两投影模型 + validation 子模型 + TOP_K + Handle 齐备
        （机制住 session 模块）；菜单候选模型 Activation 随规则引擎退役（#120）；
        倒置契约面（#245：Action/Settlement/Handler；#260：ObservationManager/
        SetObservationCallback——set(o′) 缝）入面——Handle 过渡保留至 #246/#247
        两域搬迁；StepResult[S] 随 #260 退役（转移返回值形态被 set 缝取代，防回潮）。"""
        import mflowy.driver.pomdp as m

        for name in (
            "Observation",
            "ObservationValidation",
            "FinishVerdict",
            "TOP_K_DECISIONS",
            "POMDPSessionHandle",
            "Action",
            "Settlement",
            "Handler",
            "ObservationManager",
            "SetObservationCallback",
        ):
            assert hasattr(m, name), name
        assert not hasattr(m, "Activation")
        assert not hasattr(m, "StepResult")

    def test_rule_sdk_retired(self):
        """规则引擎 SDK 整模块退役（#120）——菜面两域全灭，零存活消费者，防回潮。"""
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("mflowy.driver.rule")

    def test_handle_six_ops(self):
        """Handle = 无状态 observation_json 寻址服务面（#242 状态文件本体锚）：六操作（start→load_or_start ②，#117 observe
        入局）。具名核心 + ``*args: Any`` 域尾巴；observe 带 *args 更新先验（⑧）。"""
        for op in ("load_or_start", "observe", "apply", "rollback", "finish", "abandon"):
            assert hasattr(POMDPSessionHandle, op), op
        for gone in ("start", "propose"):
            assert not hasattr(POMDPSessionHandle, gone)
        sig = inspect.signature(POMDPSessionHandle.apply)
        assert list(sig.parameters)[:3] == ["self", "observation_json", "action"]
        assert any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        los = inspect.signature(POMDPSessionHandle.load_or_start)
        assert list(los.parameters) == ["self", "observation_json", "args"]
        observe = inspect.signature(POMDPSessionHandle.observe)
        assert list(observe.parameters) == ["self", "observation_json", "args"]
        assert observe.return_annotation in (Observation, "Observation")  # 幂等：回观测本身


def _observation(**over):
    """合法观测样本——独立真源：#29/#89/#226① 类型表（四件）。"""
    base = {
        "prior": {"target": "y"},
        "biz": {"defects": {"missing": 3}, "current_v": 2},
        "actions": ["fill_median", "drop_cols"],
        "validation": {"steps": 2, "max_steps": 15, "reward": 0.42},
    }
    base.update(over)
    return base


class TestObservationModel:
    def test_valid_and_json_roundtrip(self):
        o = Observation.model_validate(_observation())
        assert o.biz["current_v"] == 2 and o.prior == {"target": "y"}
        assert o.actions == ["fill_median", "drop_cols"]
        assert o.validation.steps == 2 and o.validation.reward == 0.42
        assert Observation.model_validate(o.model_dump(mode="json")) == o  # 盘上往返等价

    def test_four_part_defaults(self):
        """四件缺省面：prior/actions/recent_decisions 可缺省；biz 空映射；reward None
        白名单（仅 start）；validation 只收引擎事实（① 收口清单外无键）。"""
        o = Observation.model_validate({"validation": {"max_steps": 15}})
        assert o.validation.steps == 0 and o.biz == {} and o.actions == []
        assert o.prior is None and o.validation.reward is None
        assert o.validation.finished is False and o.validation.abandoned is False
        assert o.validation.recent_decisions == []
        assert TOP_K_DECISIONS == 5  # 观测有界常量

    def test_extra_forbidden_and_retired_keys(self):
        """封闭契约（每层 extra=forbid）：顶层未知键、退役键（session_id/state_digest/
        顶层 recent_decisions/should_stop/report）与 validation 层未知键全拒。"""
        with pytest.raises(ValidationError):
            Observation.model_validate(_observation(session_id="s1"))  # ① session_id 出观测——寻址不是观测
        with pytest.raises(ValidationError):
            Observation.model_validate(_observation(state_digest={"v": 0}))  # ① 更名 biz
        with pytest.raises(ValidationError):
            Observation.model_validate(_observation(recent_decisions=[]))  # ① 并入 validation
        with pytest.raises(ValidationError):
            Observation.model_validate(_observation(should_stop=True))
        with pytest.raises(ValidationError):
            Observation.model_validate(_observation(report={"shape": [10, 2]}))
        with pytest.raises(ValidationError):
            Observation.model_validate(_observation(validation={"max_steps": 15, "n_trials": 3}))  # 层内封闭

    def test_strict_numeric_faces_reject_bool_and_str(self):
        """strict 数值面：bool 不冒充步数/奖励，str 不软转 float（旧 verify 牙齿的模型承接）。"""
        with pytest.raises(ValidationError):
            Observation.model_validate(_observation(validation={"max_steps": 15, "steps": True}))
        with pytest.raises(ValidationError):
            Observation.model_validate(_observation(validation={"max_steps": "15"}))
        with pytest.raises(ValidationError):
            Observation.model_validate(_observation(validation={"max_steps": 15, "reward": True}))
        with pytest.raises(ValidationError):
            Observation.model_validate(_observation(validation={"max_steps": 15, "reward": "0.4"}))

    def test_validate_assignment_teeth(self):
        """赋值期校验：顶层与 validation 层改坏值/置未知属性，当场拒绝。"""
        o = Observation.model_validate(_observation())
        with pytest.raises(ValidationError):
            o.validation.steps = "3"  # type: ignore[reportAttributeAccessIssue]  # 负例：直赋 str 当场拒收（setattr 同走 __setattr__ 校验）
        with pytest.raises(ValidationError):
            o.should_stop = True  # type: ignore[attr-defined]
        with pytest.raises(ValidationError):
            o.validation.unknown = 1  # type: ignore[attr-defined]


def _verdict(**over):
    """合法结算样本——独立真源：#29 类型表。"""
    base = {
        "accepted": True,
        "terminal_utility": {"skill": 0.31},
        "deliverables": {"plan_yaml": "/tmp/s1/plan.yaml"},
        "decision_log": [{"step": 1, "action": "clean__drop_missing"}],
    }
    base.update(over)
    return base


class TestFinishVerdictModel:
    def test_valid_accepted_passes(self):
        assert FinishVerdict.model_validate(_verdict()).accepted is True

    def test_rejection_with_reason_passes(self):
        """拒收合法形态：accepted=False + reason 附带（拒收后可续局）。"""
        v = FinishVerdict.model_validate(_verdict(accepted=False, reason="skill 未过 θ 门"))
        assert v.reason == "skill 未过 θ 门"

    def test_rejection_without_reason_raises(self):
        """拒收不附 reason = π 无从决策——模型级硬规则。"""
        with pytest.raises(ValidationError, match="reason"):
            FinishVerdict.model_validate(_verdict(accepted=False))

    def test_type_teeth(self):
        with pytest.raises(ValidationError):
            FinishVerdict.model_validate(_verdict(accepted=1))  # int 不冒充 bool
        with pytest.raises(ValidationError):
            FinishVerdict.model_validate(_verdict(deliverables="x"))
        with pytest.raises(ValidationError):
            FinishVerdict.model_validate(_verdict(decision_log={"step": 1}))


class TestObservationValidationModel:
    def test_validation_only_engine_facts(self):
        """① validation 只收引擎事实（steps/max_steps/reward/finished/abandoned/
        recent_decisions）——finish 前置条件预读不进（拒收面 = FinishVerdict.reason）。"""
        v = ObservationValidation.model_validate({"steps": 1, "max_steps": 8, "reward": 0.0})
        assert v.steps == 1 and v.finished is False and v.abandoned is False
        with pytest.raises(ValidationError):
            ObservationValidation.model_validate({"max_steps": 8, "deliverable_ready": True})


# ── 倒置契约（#226 2026-11-19 裁定集，#245 doubles-only 落地）────────────────


class _FakeBiz(BaseModel):
    """doubles 域状态样本（typed S——盘上 schema = 域模型 schema）。"""

    model_config = ConfigDict(extra="forbid")
    v: int = 0


class _FakePrior(BaseModel):
    """doubles 域先验样本（agent-native P——按 schema 构造）。"""

    model_config = ConfigDict(extra="forbid")
    target: str = "y"


class TestActionModel:
    def test_defaults_and_forbid(self):
        """③ 声明一体：动作词 + 吃步标记同声明（counts_step 谓词退役）——缺省吃步。"""
        a = Action.model_validate({"name": "clean__x"})
        assert a.name == "clean__x" and a.counts_step is True
        assert Action.model_validate({"name": "peek", "counts_step": False}).counts_step is False
        with pytest.raises(ValidationError):
            Action.model_validate({"name": "x", "bonus": 1})  # 封闭契约
        with pytest.raises(ValidationError):
            Action.model_validate({"counts_step": True})  # name 必填


class TestSetObservationCallbackProtocol:
    def test_single_commit_point_full_payload(self):
        """set(o′) 缝 = 单一显式 commit 点、全载荷（#260 裁定集 1）：o′ 位次专属核心，
        reward/record 关键字专属、缺省 None（归因走 record 开放槽——不增设命名
        kwargs）；无返回值。"""
        call = inspect.signature(SetObservationCallback.__call__)
        params = list(call.parameters)
        assert params == ["self", "o", "reward", "record"]
        assert call.parameters["o"].kind is inspect.Parameter.POSITIONAL_ONLY
        assert [call.parameters[k].kind for k in ("reward", "record")] == [
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.KEYWORD_ONLY,
        ]
        assert call.parameters["reward"].default is None and call.parameters["record"].default is None
        assert call.return_annotation in (None, "None")


class TestObservationManagerProtocol:
    def test_two_capability_faces(self):
        """ObservationManager = read/lock 两能力面（#260 裁定集 5）：read 锁外快照读；
        lock 产出 (o, set) 二元组的上下文（o = 锁内盘上事实重读，set = 提交缝）。"""
        assert sorted(n for n in vars(ObservationManager) if not n.startswith("_")) == ["lock", "read"]
        S, P = _type_params(ObservationManager)
        assert _hints(ObservationManager, "read")["return"] == Observation[S, P]
        lock_ret = _hints(ObservationManager, "lock")["return"]
        assert typing.get_origin(lock_ret) is AbstractContextManager
        ((yielded,),) = typing.get_args(lock_ret)
        assert typing.get_origin(yielded) is tuple
        o_type, set_type = typing.get_args(yielded)  # (o, set) 二元组
        assert o_type == Observation[S, P]  # pydantic 参数化子类按 (origin, args) 缓存——同参即同类
        assert typing.get_origin(set_type) is SetObservationCallback and typing.get_args(set_type) == (S, P)

    def test_session_structurally_implements_manager(self):
        """ObservationManager = POMDPSession 透传 self：壳即能力视图（read/lock 两面
        在位——类型面结构检查由 pyright 承担，此处钉运行期面存在）。"""
        from mflowy.driver.session import POMDPSession

        assert callable(POMDPSession.read) and callable(POMDPSession.lock)


class TestSettlementModel:
    def test_accepted_passes(self):
        s = Settlement.model_validate(
            {"accepted": True, "terminal_utility": {"skill": 0.3}, "deliverables": {"plan": "/tmp/p.yaml"}}
        )
        assert s.accepted is True and s.reason is None

    def test_rejection_needs_reason(self):
        """拒收必附 reason（域无关硬规则，同 FinishVerdict——π 据此续局）。"""
        s = Settlement.model_validate(
            {"accepted": False, "terminal_utility": None, "deliverables": {}, "reason": "skill 未过 θ 门"}
        )
        assert s.reason == "skill 未过 θ 门"
        with pytest.raises(ValidationError, match="reason"):
            Settlement.model_validate({"accepted": False, "terminal_utility": None, "deliverables": {}})

    def test_type_teeth(self):
        with pytest.raises(ValidationError):
            Settlement.model_validate({"accepted": 1, "terminal_utility": None, "deliverables": {}})  # int 不冒充 bool
        with pytest.raises(ValidationError):
            Settlement.model_validate({"accepted": True, "terminal_utility": None, "deliverables": "x"})


class TestHandlerProtocol:
    def test_four_members_with_domain_tail(self):
        """Handler[S,P] 无状态领域接口：state（唯一 S 产出口，prior 必填）/ transition /
        rollback / settle + actions 声明——统一「具名核心 + *args 域尾巴」；位次沿
        #245、o → mgr（#260 裁定集 6）：transition/rollback 提交经 set(o′)（返回
        None），settle 只读能力；state 双缝 = 开局 state(prior) 裸 prior / observe
        更新 state(prior, mgr)（mgr 进域尾巴位）。"""
        for member in ("state", "transition", "rollback", "settle", "actions"):
            assert hasattr(Handler, member), member
        assert list(inspect.signature(Handler.state).parameters)[:2] == ["self", "prior"]  # prior 具名核心
        assert list(inspect.signature(Handler.transition).parameters)[:4] == ["self", "mgr", "action", "params"]
        S, P = _type_params(Handler)
        assert _hints(Handler, "state")["return"] == S | None  # 开局缝返回 S₀；observe 缝返回 None
        for member in ("transition", "rollback", "settle"):
            assert list(inspect.signature(getattr(Handler, member)).parameters)[1] == "mgr"  # 位次沿 #245
            mgr_type = _hints(Handler, member)["mgr"]
            assert typing.get_origin(mgr_type) is ObservationManager and typing.get_args(mgr_type) == (S, P)
        assert _hints(Handler, "transition")["return"] is type(None)  # 提交经 set(o′)
        assert _hints(Handler, "rollback")["return"] is type(None)
        assert _hints(Handler, "settle")["return"] is Settlement
        assert isinstance(inspect.getattr_static(Handler, "actions"), property)  # 声明面 = property


class TestObservationGeneric:
    def test_unparameterized_keeps_legacy_mapping_form(self):
        """过渡兼容（#246/#247 搬迁前两域零改动）：未参数化 = legacy Mapping 形。"""
        o = Observation.model_validate({"prior": {"target": "y"}, "biz": {"v": 0}, "validation": {"max_steps": 3}})
        assert o.prior == {"target": "y"} and o.biz == {"v": 0}

    def test_parameterized_validates_domain_schema(self):
        """① 盘上 schema = 域模型 schema：参数化后 prior/biz 按域 pydantic 模型校验，
        extra=forbid 延续到域层。"""
        typed = Observation[_FakeBiz, _FakePrior]
        o = typed.model_validate({"prior": {"target": "z"}, "biz": {"v": 2}, "validation": {"max_steps": 3}})
        assert isinstance(o.prior, _FakePrior) and isinstance(o.biz, _FakeBiz) and o.biz.v == 2
        with pytest.raises(ValidationError):
            typed.model_validate(
                {"prior": {"target": "z"}, "biz": {"v": 2, "rogue": 1}, "validation": {"max_steps": 3}}
            )  # 域层封闭

    def test_parameterized_roundtrip_keeps_domain_schema(self):
        typed = Observation[_FakeBiz, _FakePrior]
        o = typed.model_validate({"prior": {"target": "z"}, "biz": {"v": 2}, "validation": {"max_steps": 3}})
        assert typed.model_validate(o.model_dump()) == o
