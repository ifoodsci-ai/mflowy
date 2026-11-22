"""POMDPSession[S, P] Handler 模式契约测试（#226 2026-11-19 倒置裁定集，#245 doubles-only）。

以 FakeHandler 假域钉壳契约（生产域搬迁归 #246/#247——data 先行作契约探针；
legacy ctx 面与 POMDPSessionHandle 过渡保留，其钉测见 test_pomdp_session.py /
test_pomdp.py）：转移/回滚/结算、``actions`` 声明查表计步（counts_step 谓词与
actions_projector 两个裸 callable 退役）、未知动作 fail-loud 带候选、执行必入账
（no-op = reward 0 的真实决策记录——无 veto）、先验冻结牙、⑧ state() 双缝（开局
S₀ + observe 先验更新重推导写观测派生面）、commit 缝 = 转移返回 → log.append
（r 代 stamp——域「先置 r 再 append」纪律消失）→ 原子写、失败吃步、键控合并、
框架盘面不变量（observation.json + decision.log 之外零盘面、零 mlflow import）。
"""

import json
from pathlib import Path

import pytest
from mflowy.driver.pomdp import Action, Observation, Settlement, StepResult
from mflowy.driver.session import DECISION_LOG_FILE, OBSERVATION_FILE, POMDPSession
from pydantic import BaseModel, ConfigDict, Field


# ── doubles：假域（typed S/P + FakeHandler）─────────────────────────────────


class Biz(BaseModel):
    """假域状态 S：版本计数 + 先验敏感分级面（observe 重推导对象）。"""

    model_config = ConfigDict(extra="forbid")
    v: int = 0
    graded: dict[str, str] = Field(default_factory=dict)


class Prior(BaseModel):
    """假域先验 P（agent-native）：observe 更新 severity → 分级面随之重推导。"""

    model_config = ConfigDict(extra="forbid")
    target: str = "y"
    severity: dict[str, str] = Field(default_factory=dict)


class FakeHandler:
    """doubles 假域：三动作词表（noop/bump 计步、peek 免费）；state() 双缝——
    开局 state(prior) 推导 S₀、observe state(prior, o) 保留版本历史重推导分级面。

    行为开关：``fail_actions``（transition 抛——失败吃步）、``settle_reason``
    （结算拒收——拒收后可续局）。
    """

    def __init__(self) -> None:
        self.calls: list[tuple] = []  # 调用轨迹（state 双缝入参形态断言面）
        self.fail_actions: set[str] = set()
        self.settle_reason: str | None = None

    @property
    def actions(self) -> list[Action]:
        return [Action(name="noop"), Action(name="bump"), Action(name="peek", counts_step=False)]

    def state(self, prior: Prior, *args: object, **kwargs: object) -> Biz:
        self.calls.append(("state", prior.model_copy(deep=True), args[0] if args else None))
        graded = {k: f"g:{v}" for k, v in prior.severity.items()}
        if args:  # observe 缝：带当前 o——版本历史保留、先验敏感面重推导
            o = args[0]
            assert isinstance(o, Observation)
            return Biz(v=o.biz.v, graded=graded)
        return Biz(v=0, graded=graded)  # 开局 S₀

    def transition(self, o: Observation[Biz, Prior], action: str, params: dict | None, *args: object, **kwargs: object) -> StepResult[Biz]:
        if action in self.fail_actions:
            raise RuntimeError(f"动作过激: {action}")
        if action == "noop":  # 执行必入账：no-op = reward 0 的真实决策记录
            return StepResult[Biz](biz=o.biz.model_copy(), reward=0, record={})
        if action == "peek":  # 免费动作：不吃步、仍入账（r=None）
            return StepResult[Biz](biz=o.biz.model_copy(), reward=None, record={"peek": True})
        assert action == "bump"
        return StepResult[Biz](
            biz=Biz(v=o.biz.v + 1, graded=o.biz.graded), reward=0.5, record={"v": o.biz.v + 1}
        )

    def rollback(self, o: Observation[Biz, Prior], *args: object, **kwargs: object) -> StepResult[Biz]:
        return StepResult[Biz](biz=Biz(v=0, graded=o.biz.graded), reward=-0.1, record={"to_v": 0})

    def settle(self, o: Observation[Biz, Prior], *args: object, **kwargs: object) -> Settlement:
        if self.settle_reason is not None:
            return Settlement(
                accepted=False, terminal_utility=None, deliverables={}, reason=self.settle_reason
            )
        return Settlement(
            accepted=True, terminal_utility={"final_v": o.biz.v}, deliverables={"plan": "p.yaml"}
        )


def _start(root, handler: FakeHandler | None = None, *, prior: Prior | None = None, max_steps: int = 3) -> POMDPSession[Biz, Prior]:
    """Handler 模式最小开局：load_or_start 新建（state(prior) 推导 S₀）。"""
    return POMDPSession[Biz, Prior].load_or_start(
        root=root, handler=handler or FakeHandler(), prior=prior or Prior(), max_steps=max_steps
    )


# ── 构造面：参数化别名 / 双模互斥 fail-loud 矩阵 ────────────────────────────


class TestConstructionFailLoud:
    def test_parameterized_alias_mints_session(self, tmp_path):
        """POMDPSession[S, P](root, handler=...) = Handler 模式构造面：mint 目录 +
        空决策日志；别名缓存稳定（同 (S, P) 同类——open/load_or_start 类方法共用）。"""
        ss = POMDPSession[Biz, Prior](tmp_path, prefix="h_", handler=FakeHandler())
        assert ss.id.startswith("h_") and ss.dir == tmp_path / ss.id
        assert ss.observation_json == str(ss.dir / OBSERVATION_FILE)
        assert (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8") == ""
        assert type(POMDPSession[Biz, Prior](tmp_path, handler=FakeHandler())) is type(ss)

    def test_handler_without_parameterization_fails(self, tmp_path):
        """Handler 模式必须参数化——盘上 typed prior/biz 装载所需（S/P 类运行期在位）。"""
        with pytest.raises(ValueError, match="参数化"):
            POMDPSession(tmp_path, handler=FakeHandler())

    def test_parameterization_without_handler_fails(self, tmp_path):
        """参数化别名只服务 Handler 模式——legacy ctx 面走裸 POMDPSession（#246/#247 退役）。"""
        with pytest.raises(ValueError, match="handler"):
            POMDPSession[Biz, Prior](tmp_path)

    def test_handler_excludes_legacy_bare_callables(self, tmp_path):
        """③ 声明查表计步：handler 与 counts_step/actions_projector 两裸 callable 互斥
        （构造/open/load_or_start 三入口一致 fail-loud——宁拒不错配）。"""
        with pytest.raises(ValueError, match="互斥"):
            POMDPSession[Biz, Prior](tmp_path, handler=FakeHandler(), counts_step=lambda a: True)
        with pytest.raises(ValueError, match="互斥"):
            POMDPSession[Biz, Prior](tmp_path, handler=FakeHandler(), actions_projector=lambda: ["a"])

    def test_class_getitem_arity_and_bound(self):
        with pytest.raises(TypeError, match="双类型参数"):
            POMDPSession[Biz]  # type: ignore[invalid-type-form]
        with pytest.raises(TypeError, match="BaseModel"):
            POMDPSession[Biz, dict]  # type: ignore[type-var]

    def test_load_or_start_anchor_with_start_params_conflicts(self, tmp_path):
        """⑧ 参数来源冲突：observation_json + 开局入参（prior/max_steps/root/prefix）
        同传 fail-loud——续局带新认知 = 旧产物路径 + 新 prior 开新局（集链语义）。"""
        anchor = str(tmp_path / OBSERVATION_FILE)
        with pytest.raises(ValueError, match="参数来源冲突"):
            POMDPSession[Biz, Prior].load_or_start(
                observation_json=anchor, handler=FakeHandler(), prior=Prior()
            )
        with pytest.raises(ValueError, match="参数来源冲突"):
            POMDPSession[Biz, Prior].load_or_start(
                observation_json=anchor, handler=FakeHandler(), max_steps=3
            )
        with pytest.raises(ValueError, match="参数来源冲突"):
            POMDPSession[Biz, Prior].load_or_start(
                observation_json=anchor, handler=FakeHandler(), root=tmp_path
            )

    def test_load_or_start_new_requires_prior_and_max_steps(self, tmp_path):
        """Handler 模式新建：prior（state() 唯一 S 产出口必填）+ max_steps（预算门）
        缺一 fail-loud。"""
        with pytest.raises(ValueError, match="prior"):
            POMDPSession[Biz, Prior].load_or_start(root=tmp_path, handler=FakeHandler(), max_steps=3)
        with pytest.raises(ValueError, match="max_steps"):
            POMDPSession[Biz, Prior].load_or_start(root=tmp_path, handler=FakeHandler(), prior=Prior())


class TestLegacyFaceFailLoud:
    def test_legacy_load_or_start_rejects_handler_start_params(self, tmp_path):
        """红线 1（静默丢弃 = 缺陷）：legacy 面收到 Handler 模式开局入参
        （prior/max_steps）fail-loud——legacy 不吃开局入参（域缝自管）。"""
        ss = POMDPSession(tmp_path)
        with pytest.raises(ValueError, match="Handler 模式开局入参"):
            POMDPSession.load_or_start(observation_json=ss.observation_json, prior={"target": "y"})
        with pytest.raises(ValueError, match="Handler 模式开局入参"):
            POMDPSession.load_or_start(observation_json=ss.observation_json, max_steps=3)
# ── 开局：state() 缝（⑧ 双缝之一——S₀ 推导）─────────────────────────────────


class TestStartSeam:
    def test_start_derives_s0_via_state_and_commits_typed(self, tmp_path):
        """开局 commit：state(prior) 唯一 S 产出口（无 o 入参——区别于 observe 缝）；
        盘上 schema = 域模型 schema；actions = 声明 names 投影；steps=0/reward=None。"""
        h = FakeHandler()
        prior = Prior(target="z", severity={"missing": "high"})
        ss = _start(tmp_path, h, prior=prior)
        assert h.calls == [("state", prior, None)]  # 开局缝入参形态：state(prior)——o 不入参
        disk = json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8"))
        assert disk["prior"] == {"target": "z", "severity": {"missing": "high"}}
        assert disk["biz"] == {"v": 0, "graded": {"missing": "g:high"}}  # S₀ = 先验敏感初值
        assert disk["actions"] == ["noop", "bump", "peek"]  # ④ names 投影（不带吃步标记）
        assert disk["validation"]["steps"] == 0 and disk["validation"]["max_steps"] == 3
        assert disk["validation"]["reward"] is None
        assert "recent_decisions" not in disk["validation"]  # 组装面不落盘

    def test_rehydrate_via_anchor_loads_typed(self, tmp_path):
        """锚重水化：load_or_start(observation_json=...) 同会话、typed 装载
        （biz/prior = 域模型实例——盘上域 schema 回读）。"""
        ss = _start(tmp_path, prior=Prior(target="z"))
        again = POMDPSession[Biz, Prior].load_or_start(
            observation_json=ss.observation_json, handler=FakeHandler()
        )
        assert again.observation_json == ss.observation_json
        o = again.observation
        assert isinstance(o.biz, Biz) and isinstance(o.prior, Prior) and o.prior.target == "z"
        assert o.validation.steps == 0  # 盘上事实（非重开局）
