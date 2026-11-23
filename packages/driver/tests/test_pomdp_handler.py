"""POMDPSession[S, P] Handler 模式契约测试（#226 2026-11-19 倒置裁定集，#245 doubles-only；
#260 裁定集——ObservationManager 能力视图 + set(o′) 契内 commit 缝）。

以 FakeHandler 假域钉壳契约（生产域搬迁归 #246/#247——data 先行作契约探针；
legacy ctx 面与 POMDPSessionHandle 过渡保留，其钉测见 test_pomdp_session.py /
test_pomdp.py）：转移/回滚/结算经 ``lock()`` + ``set(o′)`` 契内提交（StepResult
退役）、``actions`` 声明查表计步、未知动作 fail-loud 带候选、执行必入账（no-op =
reward 0 的真实决策记录）、先验冻结牙（缝位 = set）、⑧ state() 双缝（开局 S₀ +
observe 先验更新重推导写观测派生面）、分派表（动作入账计步 / observe 零日志零
计步 / finish·abandon 壳侧缝）、缝位守卫（终态复检 + 严格性五件，拒绝恒免费）、
失败吃步、并行分支交错（biz 不回退、审计不混入）、框架盘面不变量
（observation.json + decision.log 之外零盘面、零 mlflow import）。
"""

import json
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest
from mflowy.driver.pomdp import Action, ObservationManager, Settlement
from mflowy.driver.session import DECISION_LOG_FILE, OBSERVATION_FILE, POMDPSession
from pydantic import BaseModel, ConfigDict, Field

# ── doubles：假域（typed S/P + FakeHandler）─────────────────────────────────


class Biz(BaseModel):
    """假域状态 S：版本游标 v（并行可变键——域侧不变量反例素材：慢面不拿它做推导）
    + 先验敏感分级面 graded（observe 重推导对象）+ 分支不相交双键 left/right
    （b1/b2 各写一键——机械合并前提，#260 裁定集 16）。"""

    model_config = ConfigDict(extra="forbid")
    v: int = 0
    graded: dict[str, str] = Field(default_factory=dict)
    left: int = 0
    right: int = 0


class Prior(BaseModel):
    """假域先验 P（agent-native）：observe 更新 severity → 分级面随之重推导。"""

    model_config = ConfigDict(extra="forbid")
    target: str = "y"
    severity: dict[str, str] = Field(default_factory=dict)


class FakeHandler:
    """doubles 假域（#260 裁定集 17 两段式）：read → 锁外慢推导（immutable 输入）→
    lock → 盘上 fresh 合并 → set。四动作词表（noop/bump/tamper 计步、peek 免费）；
    bump 的 params = {"side": "left"|"right"}——各分支只写自己的键，v 在锁内自盘上
    fresh 值推进（慢面读到的 v 仅入 record，不进合并面）。state() 双缝：开局
    state(prior) 推导 S₀、observe state(prior, mgr) 重推导分级面、非派生键盘上直通。

    行为开关：``fail_actions``（转移慢面抛——失败吃步）、``settle_reason``
    （结算拒收——拒收后可续局）、``record_collision``（record 携框架代管键——
    单源负例）、``rollback_tampers``（回滚内改先验——冻结牙负例）、
    ``on_transition_slow``/``on_in_lock``/``on_settle``/``on_state_observe``
    （慢面内 / 锁内回调——交错测试）。

    契约负例开关（严格性 / 缝位，#260 裁定集 12）：``violation`` 作用于 bump——
    ``exit_without_set``（① 改 o 未 set 退出锁）/ ``double_set``（② 单锁二次 set）/
    ``no_set``（④ 开锁未改、正常返回）/ ``nested_lock``（⑤ 同实例嵌套 lock）/
    ``set_then_raise``（set 后抛）/ ``stale_set``（set 回调带出 with 体）/
    ``swallow_then_stale_set``（吞掉 ① 拒绝后拿旧回调提交）/
    ``swallow_clash_then_retry``（吞掉代管键拒绝后同锁二次 set）/
    ``two_locks_two_sets``（同操作两把锁各一次 set）/
    ``commit_then_mutate_in_second_lock``（首锁提交后第二把锁改 o 未 set）；
    ``observe_set_kwargs``（③ observe 模式 set 的载荷——缺省空）；
    ``observe_exits_clean``（observe 缝开锁未改未 set 即返回）；
    ``observe_swallows_rejection``（observe 缝吞掉 ③ 拒绝后返回）；
    ``settle_opens_lock``（settle 内开锁——只读能力面无提交缝）；
    ``rollback_skips_set``（rollback 未 set）；``tampers_validation``（域改
    validation——引擎事实壳取盘上现值，域改写不生效）；``rederive_tag``（分级面
    尾标——派生面变而先验未变的重推导素材）；``stale_merge``（合并基底取慢面
    陈旧快照而非锁内 fresh o——域侧前提反例）。
    """

    def __init__(self) -> None:
        self.calls: list[tuple] = []  # 调用轨迹（state 双缝入参形态断言面）
        self.fail_actions: set[str] = set()
        self.settle_reason: str | None = None
        self.record_collision: str | None = None
        self.rollback_tampers = False
        self.violation: str | None = None
        self.observe_set_kwargs: dict[str, Any] = {}
        self.observe_exits_clean = False
        self.observe_swallows_rejection = False
        self.observe_double_set = False  # observe 缝无变化零提交后同锁二次 set
        self.settle_opens_lock = False
        self.rollback_skips_set = False
        self.tampers_validation = False
        self.rederive_tag = ""  # 分级面尾标——模拟重推导读到新工件（派生面变而先验未变）
        self.stale_merge = False  # 域侧反例：拿慢面陈旧快照做合并基底（机械合并前提的反面素材）
        self.mutates_params = False  # 转移内改写入参 params（剥元数据键）——审计快照的鉴别面
        self.stale_prior = False  # 域侧反例：拿锁外旧读数的 prior 构造 o′（陈旧 o′ 提交）
        self.on_transition_slow: Callable[[], Any] | None = None
        self.on_in_lock: Callable[[], Any] | None = None
        self.on_settle: Callable[[], Any] | None = None
        self.on_state_observe: Callable[[], Any] | None = None
        self.rollback_raises = False  # 回滚体自抛（未 set）——回滚面恒免费的鉴别面
        self.bad_reward: Any = None  # set 带非数值 reward（bool/str 冒充）——严格数值面的鉴别面

    @property
    def actions(self) -> list[Action]:
        return [
            Action(name="noop"),
            Action(name="bump"),
            Action(name="tamper"),
            Action(name="peek", counts_step=False),
        ]

    def state(self, prior: Prior, *args: Any, **kwargs: Any) -> Biz | None:
        self.calls.append(("state", prior.model_copy(deep=True), args[0] if args else None))
        graded = {k: f"g:{v}{self.rederive_tag}" for k, v in prior.severity.items()}
        if not args:
            return Biz(v=0, graded=graded)  # 开局缝：S₀（裸 prior，无能力视图）
        mgr: ObservationManager[Biz, Prior] = args[0]  # observe 更新缝：state(prior, mgr)
        mgr.read()
        if self.on_state_observe is not None:
            self.on_state_observe()
        with mgr.lock() as (o, set):
            if self.observe_exits_clean:
                return None  # 开了锁、没改、没 set 即返回
            if self.observe_swallows_rejection:
                try:
                    set(o, **self.observe_set_kwargs)
                except ValueError:
                    pass  # 吞掉 ③ 的拒绝后正常返回
                return None
            if self.tampers_validation:  # 契约负例：引擎事实域改不生效
                o.validation.steps = 99
                o.validation.finished = True
            # 派生键（graded）重推导；非派生键（v/left/right）取锁内盘上现值直通
            o.biz = Biz(v=o.biz.v, graded=graded, left=o.biz.left, right=o.biz.right)
            set(o, **self.observe_set_kwargs)
            if self.observe_double_set:
                set(o, **self.observe_set_kwargs)  # 无变化零提交后的二次 set
        return None  # 提交经 set——返回值不消费

    def transition(
        self,
        mgr: ObservationManager[Biz, Prior],
        action: str,
        params: Mapping[str, Any] | None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if self.mutates_params and isinstance(params, dict):
            params.pop("load", None)  # 域侧惯例：剥寻址元数据键（data 域 apply 同形）——成败两路同形
        snap = mgr.read()  # 锁外快照读——慢面输入源（只吃 prior 与不可变量）
        seen_v = snap.biz.v  # 慢面锚到的旧游标：仅入 record（审计素材），不进合并面
        if self.on_transition_slow is not None:
            self.on_transition_slow()
        if action in self.fail_actions:
            raise RuntimeError(f"动作过激: {action}")  # 慢面抛（交错钩子之后）——失败吃步
        if action == "noop":  # 执行必入账：no-op = reward 0 的真实决策记录
            if self.violation == "no_set":
                return  # ④ 变体：全程未开锁、未 set
            with mgr.lock() as (o, set):
                set(o, reward=0)
        elif action == "peek":  # 免费动作：不吃步、仍入账（r=None）
            with mgr.lock() as (o, set):
                set(o, reward=None, record={"peek": True})
        elif action == "tamper":  # 契约负例：锁内改先验（⑧ 动作面冻结）
            with mgr.lock() as (o, set):
                o.prior = Prior(target="rogue")
                set(o, reward=0)
        else:
            assert action == "bump"
            side = (params or {}).get("side", "left")
            reward = 0.5 if side == "left" else 0.25  # 分支专属奖励——审计混入的鉴别面
            record: dict[str, Any] = {"side": side, "seen_v": seen_v}
            if self.record_collision is not None:
                record[self.record_collision] = "rogue"
            if self.violation == "no_set":
                with mgr.lock():  # ④：开了锁、没改、没 set
                    pass
                return
            if self.violation == "two_locks_two_sets":
                with mgr.lock() as (o, set):
                    o.biz = Biz(v=o.biz.v + 1)
                    set(o, reward=reward)
                with mgr.lock() as (o, set):  # 不嵌套的第二次锁——同操作二次提交
                    o.biz = Biz(v=o.biz.v + 1)
                    set(o, reward=reward)
                return
            if self.violation == "swallow_clash_then_retry":
                with mgr.lock() as (o, set):
                    o.biz = Biz(v=o.biz.v + 1)
                    try:
                        set(o, reward=reward, record={"r": 1})  # 代管键冲突——被拒（零提交）
                    except ValueError:
                        pass  # 吞掉拒绝后重试
                    set(o, reward=reward, record=record)  # 同锁内二次 set——首次被拒亦拒
                return
            if self.violation == "commit_then_mutate_in_second_lock":
                with mgr.lock() as (o, set):
                    o.biz = Biz(v=o.biz.v + 1)
                    set(o, reward=reward)
                with mgr.lock() as (o, set):  # 同操作的第二把锁：改 o 未 set 即退出
                    o.biz = Biz(v=o.biz.v + 1)
                return
            if self.violation == "swallow_then_stale_set":
                try:
                    with mgr.lock() as (o, set):
                        o.biz = Biz(v=o.biz.v + 1)  # 改了没 set → ① 锁退出点拒绝
                except RuntimeError:
                    pass  # 吞掉 ①
                set(o, reward=reward)  # 锁已释放——旧回调不得再提交
                return
            with mgr.lock() as (o, set):  # 盘上 fresh 合并：只写本分支键，v 自 fresh 值推进
                if self.on_in_lock is not None:
                    self.on_in_lock()
                if self.violation == "nested_lock":
                    with mgr.lock():
                        pass
                if self.stale_prior:
                    o.prior = snap.prior  # o′ 携锁外旧读数的 prior
                if self.tampers_validation:  # 契约负例：引擎事实域改不生效
                    o.validation.steps = 99
                    o.validation.finished = True
                base = snap if self.stale_merge else o  # 合并基底 = 锁内盘上 fresh o（反例 = 慢面陈旧快照）
                o.biz = Biz(
                    v=base.biz.v + 1,
                    graded=base.biz.graded,
                    left=base.biz.left + (1 if side == "left" else 0),
                    right=base.biz.right + (1 if side == "right" else 0),
                )
                if self.violation != "exit_without_set":
                    set(o, reward=self.bad_reward if self.bad_reward is not None else reward, record=record)
                if self.violation == "double_set":
                    set(o, reward=reward, record=record)
            if self.violation == "set_then_raise":
                raise RuntimeError("收尾崩")
            if self.violation == "stale_set":
                set(o, reward=reward)  # 锁已释放——回调带出 with 体

    def rollback(self, mgr: ObservationManager[Biz, Prior], *args: Any, **kwargs: Any) -> None:
        if self.rollback_raises:
            raise RuntimeError("回滚过激")  # 域自抛且未 set
        with mgr.lock() as (o, set):
            if self.rollback_tampers:  # 契约负例：回滚内改先验（⑧ 动作面冻结）
                o.prior = Prior(target="rogue")
            o.biz = Biz(v=o.biz.v, graded=o.biz.graded)  # 指针回拨：分支键清零
            if not self.rollback_skips_set:
                set(o, reward=-0.1, record={"to_v": 0})

    def settle(self, mgr: ObservationManager[Biz, Prior], *args: Any, **kwargs: Any) -> Settlement:
        o = mgr.read()
        if self.settle_opens_lock:  # 契约负例：结算只读——拿到能力视图也开不出提交缝
            with mgr.lock():
                pass
        if self.on_settle is not None:
            self.on_settle()
        if self.settle_reason is not None:
            return Settlement(accepted=False, terminal_utility=None, deliverables={}, reason=self.settle_reason)
        return Settlement(accepted=True, terminal_utility={"final_v": o.biz.v}, deliverables={"plan": "p.yaml"})


def _start(
    root, handler: FakeHandler | None = None, *, prior: Prior | None = None, max_steps: int = 3
) -> POMDPSession[Biz, Prior]:
    """Handler 模式最小开局：load_or_start 新建（state(prior) 推导 S₀）。"""
    return POMDPSession[Biz, Prior].load_or_start(
        root=root, handler=handler or FakeHandler(), prior=prior or Prior(), max_steps=max_steps
    )


def _reopen(ss: POMDPSession[Biz, Prior]) -> POMDPSession[Biz, Prior]:
    """盘上事实重水化（独立实例——不走被测实例的内存面）。"""
    return POMDPSession[Biz, Prior].open(ss.observation_json, handler=FakeHandler())


@contextmanager
def _pinned_ino(ss: POMDPSession[Biz, Prior]) -> Iterator[int]:
    """钉住 observation.json 现有 inode（持 fd 至退出）并产出之：观测落盘走 tmp+rename
    原子写（红线 3），重写必换新 inode（旧 inode 被钉不可复用）——「零提交 = 零写」
    由真实文件系统判别，不打桩壳内部。"""
    with open(ss.dir / OBSERVATION_FILE, "rb") as held:
        yield os.fstat(held.fileno()).st_ino


def _ino(ss: POMDPSession[Biz, Prior]) -> int:
    return os.stat(ss.dir / OBSERVATION_FILE).st_ino


def _log_lines(ss) -> list[dict]:
    return [json.loads(x) for x in (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()]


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

    def test_legacy_session_rejects_handler_ops_fail_loud(self, tmp_path):
        """双模互斥的实例面：legacy 会话误用 Handler 操作（observe/apply/rollback/
        finish）fail-loud 带去处（ctx 面过渡保留）。"""
        ss = POMDPSession(tmp_path, prefix="t_")
        for op in ("observe", "apply", "rollback", "finish"):
            call = getattr(ss, op)
            with pytest.raises(RuntimeError, match="Handler 模式操作面"):
                call() if op != "apply" else call("bump")

    def test_load_or_start_anchor_with_start_params_conflicts(self, tmp_path):
        """⑧ 参数来源冲突：observation_json + 开局入参（prior/max_steps/root/prefix）
        同传 fail-loud——续局带新认知 = 旧产物路径 + 新 prior 开新局（集链语义）。"""
        anchor = str(tmp_path / OBSERVATION_FILE)
        with pytest.raises(ValueError, match="参数来源冲突"):
            POMDPSession[Biz, Prior].load_or_start(observation_json=anchor, handler=FakeHandler(), prior=Prior())
        with pytest.raises(ValueError, match="参数来源冲突"):
            POMDPSession[Biz, Prior].load_or_start(observation_json=anchor, handler=FakeHandler(), max_steps=3)
        with pytest.raises(ValueError, match="参数来源冲突"):
            POMDPSession[Biz, Prior].load_or_start(observation_json=anchor, handler=FakeHandler(), root=tmp_path)
        with pytest.raises(ValueError, match="参数来源冲突"):
            POMDPSession[Biz, Prior].load_or_start(observation_json=anchor, handler=FakeHandler(), prefix="cs_")

    def test_load_or_start_new_requires_prior_and_max_steps(self, tmp_path):
        """Handler 模式新建：prior（state() 唯一 S 产出口必填）+ max_steps（预算门）
        缺一 fail-loud。"""
        with pytest.raises(ValueError, match="prior"):
            POMDPSession[Biz, Prior].load_or_start(root=tmp_path, handler=FakeHandler(), max_steps=3)
        with pytest.raises(ValueError, match="max_steps"):
            POMDPSession[Biz, Prior].load_or_start(root=tmp_path, handler=FakeHandler(), prior=Prior())


# ── 开局：state() 缝（⑧ 双缝之一——S₀ 推导，裸 prior 无能力视图）───────────


class TestStartSeam:
    def test_start_derives_s0_via_state_and_commits_typed(self, tmp_path):
        """开局 commit：state(prior) 唯一 S 产出口（无 mgr 入参——区别于 observe 缝）；
        盘上 schema = 域模型 schema；actions = 声明 names 投影；steps=0/reward=None。"""
        h = FakeHandler()
        prior = Prior(target="z", severity={"missing": "high"})
        ss = _start(tmp_path, h, prior=prior)
        assert h.calls == [("state", prior, None)]  # 开局缝入参形态：state(prior)——mgr 不入参
        disk = json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8"))
        assert disk["prior"] == {"target": "z", "severity": {"missing": "high"}}
        assert disk["biz"] == {"v": 0, "graded": {"missing": "g:high"}, "left": 0, "right": 0}  # S₀
        assert "actions" not in disk  # ④ names 投影 load 时组装（不落盘——真源 = Handler.actions 声明）
        assert ss.observation.actions == ["noop", "bump", "tamper", "peek"]  # 内存面 = 声明投影（纯词、不带吃步标记）
        assert disk["validation"]["steps"] == 0 and disk["validation"]["max_steps"] == 3
        assert disk["validation"]["reward"] is None
        assert "recent_decisions" not in disk["validation"]  # 组装面不落盘

    def test_rehydrate_via_anchor_loads_typed(self, tmp_path):
        """锚重水化：load_or_start(observation_json=...) 同会话、typed 装载
        （biz/prior = 域模型实例——盘上域 schema 回读）。"""
        ss = _start(tmp_path, prior=Prior(target="z"))
        again = POMDPSession[Biz, Prior].load_or_start(observation_json=ss.observation_json, handler=FakeHandler())
        assert again.observation_json == ss.observation_json
        o = again.observation
        assert isinstance(o.biz, Biz) and isinstance(o.prior, Prior) and o.prior.target == "z"
        assert o.validation.steps == 0  # 盘上事实（非重开局）

    def test_actions_assembled_from_current_declaration_never_stale(self, tmp_path):
        """actions 不落盘的词表收口：会话比 agent 上下文与包版本长寿——重水化时
        词表恒随**当前** Handler 声明（域代码演化后旧会话不携带陈旧词表；
        unknown-action 查表同源，陈旧词即被候选清单暴露）。"""

        class _RenamedHandler(FakeHandler):
            @property
            def actions(self) -> list[Action]:
                return [Action(name="noop"), Action(name="bump_v2")]  # 词表演化：bump → bump_v2

        ss = _start(tmp_path)
        o = POMDPSession[Biz, Prior].open(ss.observation_json, handler=_RenamedHandler()).observation
        assert o.actions == ["noop", "bump_v2"]  # 恒新——非盘上陈旧清单
        with pytest.raises(ValueError, match=r"候选.*bump_v2"):
            POMDPSession[Biz, Prior].open(ss.observation_json, handler=_RenamedHandler()).apply("bump")


# ── apply：契内 commit 缝 / 声明查表计步 / 执行必入账 / 失败吃步 / 冻结牙 ──────


class TestApplyTransition:
    def test_transition_commits_via_set_inside_lock(self, tmp_path):
        """commit 缝 = 域在 lock() 内 set(o′) → 壳 log.append（action/params/r 自操作
        上下文 stamp + record）→ 原子写：biz 取自 o′、reward 面同步、计步动作 +1。"""
        ss = _start(tmp_path, prior=Prior(severity={"missing": "high"}))
        o = ss.apply("bump", {"side": "left"})
        assert isinstance(o.biz, Biz) and o.biz.v == 1 and o.biz.left == 1
        assert o.biz.graded == {"missing": "g:high"}
        assert o.validation.steps == 1 and o.validation.reward == 0.5
        assert _log_lines(ss) == [{"side": "left", "seen_v": 0, "action": "bump", "params": {"side": "left"}, "r": 0.5}]
        disk = json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8"))
        assert sorted(disk) == ["biz", "prior", "validation"] and sorted(disk["validation"]) == [
            "abandoned",
            "finished",
            "max_steps",
            "reward",
            "steps",
        ]  # o 契约零新增字段——last_action 退役（#260 裁定集 2）：action/params 只走日志条目

    def test_log_params_snapshot_at_acceptance(self, tmp_path):
        """params 受理即快照：域转移内改写入参 params（如剥元数据键）不污染审计——
        日志条目记 agent 递交的载荷（壳上下文单源，#260 裁定集 2）。成功与失败两路同源。"""
        h = FakeHandler()
        h.mutates_params = True
        ss = _start(tmp_path, h)
        ss.apply("bump", {"side": "left", "load": "v0.parquet"})
        h.fail_actions = {"bump"}
        with pytest.raises(RuntimeError, match="动作过激"):
            ss.apply("bump", {"side": "right", "load": "v1.parquet"})
        recs = _log_lines(ss)
        assert recs[0]["params"] == {"side": "left", "load": "v0.parquet"}
        assert recs[1]["params"] == {"side": "right", "load": "v1.parquet"}  # 失败条目同源

    def test_step_accounting_by_declaration_lookup(self, tmp_path):
        """③ 声明查表计步：noop/bump/tamper 计步、peek 免费（Action.counts_step）；
        预算门只界计步动作——免费动作预算耗尽仍可用。"""
        ss = _start(tmp_path, max_steps=2)
        ss.apply("peek")
        ss.apply("peek")
        assert ss.observation.validation.steps == 0
        ss.apply("bump")
        ss.apply("bump")
        assert ss.observation.validation.steps == 2
        with pytest.raises(RuntimeError, match="预算耗尽"):
            ss.apply("bump")
        assert len(_log_lines(ss)) == 4  # 两条 peek + 两条 bump——预门拒绝恒免费零日志（门拒绝在转移前）
        assert ss.apply("peek").validation.steps == 2  # 免费动作过预算门

    def test_unknown_action_fails_loud_with_candidates(self, tmp_path):
        """词表单源 = Handler.actions：未知动作 fail-loud 带候选清单（顺带收掉
        o.actions 不刷新的不对称——投影与查表同源）。"""
        ss = _start(tmp_path)
        with pytest.raises(ValueError, match=r"候选.*bump.*noop.*peek.*tamper"):
            ss.apply("clean__drop")
        assert ss.observation.actions == ["noop", "bump", "tamper", "peek"]

    def test_duplicate_action_names_fail_loud(self, tmp_path):
        """红线 1（静默覆盖 = 缺陷）：``actions`` 声明撞名（同名两 Action）——查表
        与词表投影共用 ``_action_vocab`` 去重缝，撞名在**首个词表触点**（开局写点）
        fail-loud 带撞名清单（不后者静默覆盖前者）。"""

        class _DupeHandler(FakeHandler):
            @property
            def actions(self) -> list[Action]:
                return [Action(name="bump"), Action(name="peek", counts_step=False), Action(name="bump")]

        with pytest.raises(ValueError, match=r"撞名.*bump"):
            POMDPSession[Biz, Prior].load_or_start(root=tmp_path, handler=_DupeHandler(), prior=Prior(), max_steps=3)

    def test_execution_always_recorded_noop_is_reward_zero(self, tmp_path):
        """执行必入账（无 veto）：no-op = reward 0 的真实决策记录——状态未变仍
        吃步入账（预算已耗必记账；no-op veto 机制随 #246 data 搬迁退役）。"""
        ss = _start(tmp_path)
        o = ss.apply("noop")
        assert o.biz.v == 0  # 状态未变
        assert o.validation.steps == 1 and o.validation.reward == 0  # 但吃了步、入了账
        assert _log_lines(ss) == [{"action": "noop", "params": None, "r": 0}]

    def test_failed_transition_eats_step_and_logs_failure(self, tmp_path):
        """失败吃步（#225 裁定 3）：计数动作转移抛且未 set = steps 提交 + 失败决策
        条目（action/params 入条目、r=None、错误入 note）后 re-raise；盘上状态不推进
        （转移半改不落盘）。"""
        h = FakeHandler()
        h.fail_actions = {"bump"}
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="动作过激"):
            ss.apply("bump", {"side": "right"})
        o = _reopen(ss).observation
        assert o.validation.steps == 1 and o.validation.reward is None and o.biz.v == 0
        rec = _log_lines(ss)[0]
        assert rec["action"] == "bump" and rec["params"] == {"side": "right"} and rec["failed"] is True
        assert rec["r"] is None and rec["steps"] == 1 and rec["budget_left"] == 2
        assert "RuntimeError: 动作过激" in rec["note"]
        assert set(rec) == {"action", "params", "failed", "r", "steps", "budget_left", "note"}  # 失败条目键集

    def test_free_action_failure_stays_free(self, tmp_path):
        """免费动作失败零日志零计步（确定性拒绝无重试环风险——门/免费面恒免费）。"""
        h = FakeHandler()
        h.fail_actions = {"peek"}
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="动作过激"):
            ss.apply("peek")
        assert (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8") == ""
        assert ss.observation.validation.steps == 0

    def test_terminal_gate_blocks_apply_free_of_charge(self, tmp_path):
        """终态门（abandon 后动作面为空）：拒绝发生在转移前——恒免费零日志。"""
        ss = _start(tmp_path)
        ss.abandon(reason="改协议")
        with pytest.raises(RuntimeError, match="已终态"):
            ss.apply("bump")
        assert _log_lines(ss) == [{"action": "abandon", "reason": "改协议"}]
        assert ss.observation.validation.steps == 0

    def test_prior_frozen_in_transition_guard_is_free(self, tmp_path):
        """⑧ 动作面先验冻结牙（缝位 = set）：锁内改 prior 后 set（tamper）= 契约
        违规 fail-loud；守卫拒绝恒免费——零日志零计步、盘上先验不变。"""
        ss = _start(tmp_path, prior=Prior(target="y"))
        with pytest.raises(ValueError, match="冻结"):
            ss.apply("tamper")
        assert (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8") == ""
        o = ss.observation
        assert o.prior is not None and o.prior.target == "y" and o.validation.steps == 0

    def test_record_stamp_keys_are_framework_owned(self, tmp_path):
        """壳上下文 stamp 单源：record 携 action/params/r 框架代管键 = 冲突
        fail-loud（宁拒一次合法输入，绝不静默改写语义）、恒免费零日志。"""
        for key in ("r", "action", "params"):
            h = FakeHandler()
            h.record_collision = key
            ss = _start(tmp_path / key, h)
            with pytest.raises(ValueError, match="框架代 stamp"):
                ss.apply("bump")
            assert (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8") == ""
            assert ss.observation.validation.steps == 0

    def test_interleaved_branch_steps_merge_from_disk(self, tmp_path):
        """键控合并：分支 A 慢面期间分支 B 完整提交——A 的 set 自盘上事实推进
        （B 的 steps/v 保留），非陈旧整写覆盖（分支间可交换）。"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_transition_slow = lambda: ss_b.apply("bump", {"side": "right"})
        o = ss_a.apply("bump", {"side": "left"})
        assert o.validation.steps == 2  # 盘上 1（B 已提交）+ 1（A）
        assert (o.biz.v, o.biz.left, o.biz.right) == (2, 1, 1)  # 双方推进均在——零回退
        assert _reopen(ss_a).observation.validation.steps == 2


# ── 框架盘面不变量（#226 2026-11-19 补充铁律）───────────────────────────────


class TestFrameworkBoardInvariants:
    def test_handler_session_board_is_two_files_plus_lock(self, tmp_path):
        """框架盘面不变量：壳只管 observation.json + decision.log 两件盘面
        （+.commit.lock 机制件）——全生命周期（含 finish/abandon 两终态）零其他
        盘面、零工件触碰（工件先行降格域侧纪律——壳不物化不迁移任何工件；
        memo.json 随 #246 data 搬迁内化域侧后新局面零残留）。"""
        ss = _start(tmp_path)
        ss.apply("bump")
        ss.observe(Prior(severity={"missing": "high"}))
        ss.apply("peek")
        ss.rollback()
        ss.finish()
        ss2 = _start(tmp_path / "ab")
        ss2.abandon(reason="改协议")
        for s in (ss, ss2):
            assert sorted(p.name for p in s.dir.iterdir()) == [
                ".commit.lock",
                DECISION_LOG_FILE,
                OBSERVATION_FILE,
            ]

    def test_shell_modules_never_import_mlflow(self):
        """壳零 mlflow import（mlflow seam 全在 utils/driver 之外——POMDPSession
        与 run 工件零接触的 import 面钉测）。"""
        import subprocess
        import sys

        code = (
            "import sys; import mflowy.driver.session, mflowy.driver.pomdp; "
            "leak = [m for m in sys.modules if m.startswith('mlflow')]; "
            "assert not leak, leak"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


# ── observe：⑧ 双缝之二——先验更新重推导写观测派生面 ─────────────────────────


class TestObserveSeam:
    def test_observe_updates_prior_rederives_biz_projection(self, tmp_path):
        """⑧ observe 缝：state(prior, mgr) 重推导——先验敏感面（graded）随新 prior
        更新、非派生面（v/left/right）盘上直通；入参 prior 由壳 stage 落盘。"""
        h = FakeHandler()
        ss = _start(tmp_path, h, prior=Prior(severity={"missing": "low"}))
        ss.apply("bump", {"side": "left"})
        o = ss.observe(Prior(target="y", severity={"missing": "high", "outlier": "mid"}))
        assert o.prior is not None and o.prior.severity == {"missing": "high", "outlier": "mid"}
        assert (o.biz.v, o.biz.left) == (1, 1) and o.biz.graded == {"missing": "g:high", "outlier": "g:mid"}
        assert h.calls[1][0] == "state" and h.calls[1][2] is ss  # 双缝入参形态：state(prior, mgr)——壳透传 self
        disk = json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8"))
        assert disk["biz"]["graded"] == {"missing": "g:high", "outlier": "g:mid"}  # 派生面写盘

    def test_observe_zero_transfer_boundary(self, tmp_path):
        """③ 零转移边界：observe 决策日志零追加、不吃步（步数恒盘读）。"""
        ss = _start(tmp_path)
        ss.apply("bump")
        o = ss.observe(Prior(severity={"missing": "high"}))
        assert len(_log_lines(ss)) == 1 and o.validation.steps == 1

    def test_observe_without_prior_is_pure_read_zero_write(self, tmp_path):
        """纯读（prior 缺省 = 无更新语义）：零写零重推导——终态会话照常可观测
        （re-orientation 锚点，观测不是动作）。"""
        ss = _start(tmp_path, prior=Prior(target="y"))
        ss.apply("bump")
        before = (ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8")
        o = ss.observe()
        assert o.prior is not None and o.prior.target == "y" and o.biz.v == 1
        assert (ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8") == before
        # 终态照常可观测
        ss.finish()
        assert ss.observe().validation.finished is True

    def test_observe_pure_read_rejects_domain_tail(self, tmp_path):
        """红线 1（静默丢弃 = 缺陷）：纯读路径不吃域尾巴——prior 缺省 + args/kwargs
        同传 = 参数来源冲突 fail-loud（尾巴只随先验更新缝走 state）。"""
        ss = _start(tmp_path)
        with pytest.raises(ValueError, match="参数来源冲突"):
            ss.observe(None, "extra")
        with pytest.raises(ValueError, match="参数来源冲突"):
            ss.observe(None, refresh=True)

    def test_observe_terminal_flags_and_steps_from_disk(self, tmp_path):
        """③ 终态旗/步数恒盘读：并行提交的终态与步数不被 observe 内存态覆盖。"""
        ss = _start(tmp_path, max_steps=1)
        ss_b = _reopen(ss)
        ss_b.apply("bump")  # 分支 B 完整提交（steps 0→1）
        o = ss.observe(Prior(severity={"missing": "high"}))
        assert o.validation.steps == 1  # 盘读（B 的提交不被覆盖回退）


# ── rollback / finish（结算）/ abandon ──────────────────────────────────────


class TestRollbackFinishAbandon:
    def test_rollback_appends_record_never_truncates(self, tmp_path):
        """回滚 commit：指针回拨 + rollback 记录（不删行、不吃步——回滚非转移
        预算面）；action/r 自操作上下文 stamp、params 缺省 None。"""
        ss = _start(tmp_path)
        ss.apply("bump", {"side": "left"})
        o = ss.rollback()
        assert (o.biz.v, o.biz.left) == (1, 0) and o.validation.steps == 1 and o.validation.reward == -0.1
        recs = _log_lines(ss)
        assert [r["action"] for r in recs] == ["bump", "rollback"]  # 不删行
        assert recs[1] == {"to_v": 0, "action": "rollback", "params": None, "r": -0.1}

    def test_rollback_prior_frozen_guard_is_free(self, tmp_path):
        """⑧ 冻结牙覆盖回滚面：rollback 内改 prior = 契约违规 fail-loud、恒免费
        零日志（盘上先验不变）。"""
        h = FakeHandler()
        h.rollback_tampers = True
        ss = _start(tmp_path, h, prior=Prior(target="y"))
        ss.apply("bump")
        with pytest.raises(ValueError, match="冻结"):
            ss.rollback()
        o = ss.observation
        assert o.prior is not None and o.prior.target == "y"
        assert [r["action"] for r in _log_lines(ss)] == ["bump"]  # 零追加

    def test_rollback_failure_stays_free_zero_log(self, tmp_path):
        """回滚非转移预算面：域自抛异常（未 set）原音透传——恒免费零日志，盘上不动。"""
        h = FakeHandler()
        h.rollback_raises = True
        ss = _start(tmp_path, h)
        ss.apply("bump")
        board_before = ((ss.dir / OBSERVATION_FILE).read_bytes(), (ss.dir / DECISION_LOG_FILE).read_bytes())
        with pytest.raises(RuntimeError, match="回滚过激"):
            ss.rollback()
        assert ((ss.dir / OBSERVATION_FILE).read_bytes(), (ss.dir / DECISION_LOG_FILE).read_bytes()) == board_before

    def test_finish_settles_and_marks_terminal(self, tmp_path):
        """结算：settle 只读受收 → 壳侧缝提交 finish 记录 + 终态投影 +
        FinishVerdict（decision_log 壳单源组装——含 finish 条目）；终态后动作面
        为空。"""
        ss = _start(tmp_path)
        ss.apply("bump")
        v = ss.finish()
        assert v.accepted is True and v.terminal_utility == {"final_v": 1}
        assert v.deliverables == {"plan": "p.yaml"} and v.reason is None
        assert [r["action"] for r in v.decision_log] == ["bump", "finish"]
        assert ss.is_terminal is True
        assert _log_lines(ss)[-1] == {"action": "finish"}  # 终局非转移——r 面不携带（条目保持裸）
        with pytest.raises(RuntimeError, match="已终态"):
            ss.apply("bump")

    def test_finish_rejection_keeps_session_continuable(self, tmp_path):
        """拒收（accepted=False 附 reason）= verdict 透传 + 会话保留可续局（零提交）。"""
        h = FakeHandler()
        h.settle_reason = "skill 未过 θ 门"
        ss = _start(tmp_path, h)
        v = ss.finish()
        assert v.accepted is False and v.reason == "skill 未过 θ 门"
        assert ss.is_terminal is False
        assert _log_lines(ss) == []  # 零提交
        assert ss.apply("bump").validation.steps == 1  # 续局可用
        h.settle_reason = None
        assert ss.finish().accepted is True

    def test_finish_reentry_settle_query_zero_writes(self, tmp_path):
        """已收局重入 = settle 结算查询面（幂等重导出）：verdict 等价重建、零写
        零追加（双 commit 由构造杜绝）。"""
        ss = _start(tmp_path)
        ss.apply("bump")
        v1 = ss.finish()
        obs_before = (ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8")
        log_before = (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8")
        v2 = _reopen(ss).finish()
        assert v2.accepted is True and v2.terminal_utility == v1.terminal_utility
        assert v2.decision_log == v1.decision_log
        assert (ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8") == obs_before
        assert (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8") == log_before

    def test_finish_on_abandoned_raises(self, tmp_path):
        ss = _start(tmp_path)
        ss.abandon(reason="改协议")
        with pytest.raises(RuntimeError, match="弃局"):
            ss.finish()

    def test_abandon_shared_face_idempotent(self, tmp_path):
        """弃局 = 双模共用面：日志记录 + 观测置 abandoned + ack（observation_json
        寻址）；幂等；已收局不可弃（二终态互斥）。"""
        ss = _start(tmp_path)
        ack = ss.abandon(reason="改协议重开")
        assert ack == {
            "observation_json": ss.observation_json,
            "abandoned": True,
            "reason": "改协议重开",
            "steps": 0,
        }
        board_before = ((ss.dir / OBSERVATION_FILE).read_bytes(), (ss.dir / DECISION_LOG_FILE).read_bytes())
        assert ss.abandon(reason="改协议重开") == ack  # 幂等 no-op 回执
        assert ((ss.dir / OBSERVATION_FILE).read_bytes(), (ss.dir / DECISION_LOG_FILE).read_bytes()) == board_before
        assert ss.is_terminal is True
        ss2 = _start(tmp_path / "f")
        ss2.finish()
        with pytest.raises(RuntimeError, match="不可弃"):
            ss2.abandon()


class TestLegacyFaceFailLoud:
    def test_legacy_load_or_start_rejects_handler_start_params(self, tmp_path):
        """红线 1（静默丢弃 = 缺陷）：legacy 面收到 Handler 模式开局入参
        （prior/max_steps）fail-loud——legacy 不吃开局入参（域缝自管）。"""
        ss = POMDPSession(tmp_path)
        with pytest.raises(ValueError, match="Handler 模式开局入参"):
            POMDPSession.load_or_start(observation_json=ss.observation_json, prior={"target": "y"})
        with pytest.raises(ValueError, match="Handler 模式开局入参"):
            POMDPSession.load_or_start(observation_json=ss.observation_json, max_steps=3)


class TestInterleavedFinishSingleCommit:
    def test_interleaved_finish_single_commit(self, tmp_path):
        """finish 双 commit 守卫：settle 窗口内并行分支已收局——锁内重读后不
        重复 append finish 条目（键控合并；一次尝试一条记录）。"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_settle = lambda: ss_b.finish()  # settle 窗口内 B 完整收局
        v = ss_a.finish()
        assert v.accepted is True
        assert [r["action"] for r in _log_lines(ss_a)].count("finish") == 1  # 双 commit 由锁内重读杜绝
        assert _reopen(ss_a).is_terminal


# ── 能力面与缝位守卫（#260 裁定集 5/12）──────────────────────────────────────


class TestObservationManagerFaces:
    def test_read_is_lockfree_snapshot(self, tmp_path):
        """read() = 锁外快照读：取盘上事实（typed 装载 + 投影组装）。读不加锁的
        互斥面见 TestLockHeldAcrossMergeAndCommit（跨进程）。"""
        ss = _start(tmp_path)
        ss.apply("bump", {"side": "left"})
        o = ss.read()
        assert isinstance(o.biz, Biz) and (o.biz.v, o.biz.left, o.validation.steps) == (1, 1, 1)

    def test_lock_outside_operation_fails_loud(self, tmp_path):
        """缝位守卫：无活跃操作上下文时 lock() fail-loud——提交缝只随
        transition/rollback/observe 更新缝开启。"""
        ss = _start(tmp_path)
        with pytest.raises(RuntimeError, match="活跃提交操作"):
            with ss.lock():
                pass
        assert _log_lines(ss) == []

    def test_settle_cannot_open_commit_seam(self, tmp_path):
        """settle 拿到能力视图（壳透传 self）也开不出提交缝——结算只读能力面。"""
        h = FakeHandler()
        h.settle_opens_lock = True
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="活跃提交操作"):
            ss.finish()
        assert ss.is_terminal is False and _log_lines(ss) == []

    def test_settle_lock_rejection_inside_nested_transition_is_free(self, tmp_path):
        """缝位守卫拒绝恒免费（嵌套面）：计步转移内嵌套同实例 finish、其 settle 开锁被拒
        ——原音透传且零日志零计步（不因嵌套在动作帧内而吃步）。"""
        h = FakeHandler()
        h.settle_opens_lock = True
        ss = _start(tmp_path, h)
        h.on_transition_slow = ss.finish  # 转移慢面内嵌套 finish（同实例）
        with pytest.raises(RuntimeError, match="活跃提交操作"):
            ss.apply("bump")
        assert _log_lines(ss) == [] and ss.observation.validation.steps == 0


class TestStrictnessSeams:
    """严格性五件全 fail-loud（#260 裁定集 12）——缝位守卫拒绝恒免费：零日志、
    零提交、零计步（#245「守卫拒绝在 append 前」原则延续）。"""

    def test_1_modified_o_without_set_rejected_at_lock_exit(self, tmp_path):
        """① 域改锁内 o 未调 set 即退出 lock →「变更未提交」（改写不落盘）。"""
        h = FakeHandler()
        h.violation = "exit_without_set"
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="变更未提交"):
            ss.apply("bump", {"side": "left"})
        assert _log_lines(ss) == []
        o = _reopen(ss).observation
        assert o.validation.steps == 0 and (o.biz.v, o.biz.left) == (0, 0)

    def test_2_second_set_in_single_lock_rejected_first_commit_stands(self, tmp_path):
        """② 单锁内二次 set →「单锁单 commit」——首次提交已成立（一条审计、一步）。"""
        h = FakeHandler()
        h.violation = "double_set"
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="单锁单 commit"):
            ss.apply("bump", {"side": "left"})
        o = _reopen(ss).observation
        assert o.validation.steps == 1 and (o.biz.v, o.biz.left) == (1, 1)
        assert [r["action"] for r in _log_lines(ss)] == ["bump"]

    def test_second_lock_in_same_operation_cannot_commit_twice(self, tmp_path):
        """单次尝试至多一次提交（跨锁上下文亦然）：首锁已提交后，同操作再开一把锁
        （不嵌套）二次 set → 拒绝；首锁的提交已成立（一条审计、一步）。"""
        h = FakeHandler()
        h.violation = "two_locks_two_sets"
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="单锁单 commit"):
            ss.apply("bump")
        o = _reopen(ss).observation
        assert [r["action"] for r in _log_lines(ss)] == ["bump"] and o.validation.steps == 1 and o.biz.v == 1

    @pytest.mark.parametrize("payload", [{"reward": 1.0}, {"record": {"why": "regrade"}}])
    def test_3_observe_set_with_reward_or_record_rejected(self, tmp_path, payload):
        """③ observe 模式 set 带 reward/record → fail（零转移：不入账不计步——
        归因面属动作）；拒绝恒免费——零日志、观测不落盘（先验未更新）。"""
        h = FakeHandler()
        h.observe_set_kwargs = payload
        ss = _start(tmp_path, h, prior=Prior(target="y"))
        before = (ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8")
        with pytest.raises(ValueError, match="observe 模式 set 不吃"):
            ss.observe(Prior(target="z"))
        assert _log_lines(ss) == []
        assert (ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8") == before

    def test_second_set_rejected_even_after_rejected_first(self, tmp_path):
        """② 按字面：单锁内二次 set 即拒——首次 set 被守卫拒绝（零提交）后域吞掉拒绝、在
        同锁内重试，同样拒绝（一次尝试至多一次 set 调用——修正载荷后重新 apply）；拒绝
        恒免费：零日志零计步、转移不落盘。"""
        h = FakeHandler()
        h.violation = "swallow_clash_then_retry"
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="二次 set"):
            ss.apply("bump")
        o = _reopen(ss).observation
        assert _log_lines(ss) == [] and o.validation.steps == 0 and o.biz.v == 0

    def test_modified_o_without_set_rejected_in_later_lock_of_same_operation(self, tmp_path):
        """① 按锁判：同操作的首锁已提交后，第二把锁内改 o 未 set 即退出——同样「变更未提交」
        （首锁的提交已成立，第二把锁的改写不落盘）。"""
        h = FakeHandler()
        h.violation = "commit_then_mutate_in_second_lock"
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="变更未提交"):
            ss.apply("bump")
        o = _reopen(ss).observation
        assert [r["action"] for r in _log_lines(ss)] == ["bump"] and o.validation.steps == 1 and o.biz.v == 1

    def test_4_transition_returning_without_set_rejected(self, tmp_path):
        """④ transition 正常返回但全程未调 set（开锁与否不论）→「转移未提交——
        执行必入账」；守卫拒绝恒免费——零日志零计步。rollback 同规。"""
        h = FakeHandler()
        h.violation = "no_set"
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="转移未提交"):
            ss.apply("bump")  # 开了锁、没改、没 set
        with pytest.raises(RuntimeError, match="转移未提交"):
            ss.apply("noop")
        assert _log_lines(ss) == [] and ss.observation.validation.steps == 0
        h2 = FakeHandler()
        h2.rollback_skips_set = True
        ss2 = _start(tmp_path / "rb", h2)
        with pytest.raises(RuntimeError, match="回滚未提交"):
            ss2.rollback()
        assert _log_lines(ss2) == []

    def test_5_nested_lock_same_instance_rejected(self, tmp_path):
        """⑤ 同一 session 实例同一操作内嵌套二次 lock → fail（单锁单 commit）。"""
        h = FakeHandler()
        h.violation = "nested_lock"
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="嵌套二次 lock"):
            ss.apply("bump")
        assert _log_lines(ss) == [] and ss.observation.validation.steps == 0

    def test_5_cross_instance_nesting_stays_usable(self, tmp_path):
        """⑤ 反面：跨实例嵌套可用——A 锁内驱动另一会话实例 B 完整提交（目录级锁
        进程内可重入不动），不触嵌套守卫。"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_in_lock = lambda: ss_b.apply("peek")
        ss_a.apply("bump")
        assert [r["action"] for r in _log_lines(ss_a)] == ["peek", "bump"]  # B 先提交、A 后提交
        assert _reopen(ss_a).observation.validation.steps == 1  # peek 免费、bump 计步

    def test_set_callback_carried_out_of_lock_rejected(self, tmp_path):
        """set 回调不得带出 with 体：锁已释放后的 set fail-loud（锁内已成立的那次
        提交不被重复）。"""
        h = FakeHandler()
        h.violation = "stale_set"
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match=r"lock\(\) 上下文内"):
            ss.apply("bump")
        o = _reopen(ss).observation
        assert [r["action"] for r in _log_lines(ss)] == ["bump"] and o.validation.steps == 1

    def test_set_callback_after_swallowed_lock_exit_rejection_rejected(self, tmp_path):
        """set 回调有效性 = 锁上下文在开（不依赖退出路径）：域吞掉 ① 的拒绝后拿旧
        回调提交——锁已释放，fail-loud 且转移不落盘（无锁提交不可达）。"""
        h = FakeHandler()
        h.violation = "swallow_then_stale_set"
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match=r"lock\(\) 上下文内"):
            ss.apply("bump")
        o = _reopen(ss).observation
        assert _log_lines(ss) == [] and o.validation.steps == 0  # 缝位守卫拒绝恒免费
        assert o.biz.v == 0  # 转移未落盘


class TestTerminalGateSetRecheck:
    """终态门 set 复检 = 强制拒绝（#260 裁定集 10）——转移不能提交进已收局/已弃局
    会话（un-finish race 修复）；乐观并发输家 = 晚到提交者，浪费无解药。"""

    @pytest.mark.parametrize("terminal", ["finish", "abandon"])
    def test_late_set_into_terminal_session_rejected(self, tmp_path, terminal):
        """转移慢面期间他分支收局/弃局——晚到 set 被拒：零日志零提交（既无动作
        条目也无失败条目）、不计步，会话保持终态，转移不落盘。"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_transition_slow = ss_b.finish if terminal == "finish" else ss_b.abandon
        with pytest.raises(RuntimeError, match="已终态"):
            ss_a.apply("bump", {"side": "left"})
        assert [r["action"] for r in _log_lines(ss_a)] == [terminal]  # 仅终态条目
        o = _reopen(ss_a).observation
        assert (o.validation.finished, o.validation.abandoned) == (terminal == "finish", terminal == "abandon")
        assert o.validation.steps == 0 and (o.biz.v, o.biz.left) == (0, 0)


class TestFailurePaths:
    """失败路径（#260 裁定集 13）：转移抛且未 set = 失败吃步入账；set 后抛不追加
    第二条（该 commit 已成立）——判据 = 本操作是否 set，非决策日志长度。"""

    def test_set_then_raise_keeps_commit_without_second_entry(self, tmp_path):
        """set 后抛：该 commit 已成立——不追加失败条目、不重复计步（一次尝试一条审计）。"""
        h = FakeHandler()
        h.violation = "set_then_raise"
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="收尾崩"):
            ss.apply("bump", {"side": "left"})
        recs = _log_lines(ss)
        assert [r["action"] for r in recs] == ["bump"] and "failed" not in recs[0]
        o = _reopen(ss).observation
        assert o.validation.steps == 1 and (o.biz.v, o.biz.left) == (1, 1)

    def test_parallel_branch_commit_does_not_swallow_local_failure_audit(self, tmp_path):
        """审计不混入：A 慢面期间 B 提交、随后 A 抛且未 set——B 的条目是 B 的审计，
        A 另入自己的失败条目（不因日志已增长而免记）。"""
        h_a = FakeHandler()
        h_a.fail_actions = {"bump"}
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_transition_slow = lambda: ss_b.apply("bump", {"side": "right"})
        with pytest.raises(RuntimeError, match="动作过激"):
            ss_a.apply("bump", {"side": "left"})
        recs = _log_lines(ss_a)
        assert [r["action"] for r in recs] == ["bump", "bump"]
        assert recs[0]["params"] == {"side": "right"} and "failed" not in recs[0]  # B 的条目
        assert recs[1]["failed"] is True and recs[1]["params"] == {"side": "left"}  # A 的失败条目
        o = _reopen(ss_a).observation
        assert o.validation.steps == 2 and (o.biz.v, o.biz.left, o.biz.right) == (1, 0, 1)  # A 未落盘


# ── 并行分支交错（#260 裁定集 15–17 doubles 矩阵）───────────────────────────


class TestObserveMergesParallelCommit:
    def test_observe_merges_parallel_commit_inside_lock(self, tmp_path):
        """observe × transition 交错：state() 重推导期间（锁外慢面）B 完整提交——域
        锁内 fresh 合并保留 transition 键（v/right），先验 staging 落盘，零日志
        零计步。"""
        h = FakeHandler()
        ss = _start(tmp_path, h, max_steps=3, prior=Prior(severity={"missing": "low"}))
        ss_b = _reopen(ss)
        h.on_state_observe = lambda: ss_b.apply("bump", {"side": "right"})  # 重推导窗口内 B 完整提交
        o = ss.observe(Prior(target="z", severity={"missing": "high"}))
        assert o.validation.steps == 1 and (o.biz.v, o.biz.right) == (1, 1)  # B 的提交原样保留
        assert o.prior is not None and o.prior.target == "z" and o.biz.graded == {"missing": "g:high"}
        assert [r["action"] for r in _log_lines(ss)] == ["bump"]  # observe 零追加


class TestObserveDispatch:
    """observe 更新缝分派（#260 裁定集 3/8/9）：仅 o′ 有变才提交（零日志零计步）；
    入参 prior 由壳 staging 且先于变更检测——先验更新恒计为变更；validation 零
    语义改写（恒盘上现值）。"""

    def test_prior_update_commits_even_when_derived_face_unchanged(self, tmp_path):
        """先验更新即观测事件：派生面零变化（graded 同）也落盘——域 set 的 o′ 未带
        prior，壳 staging 先于检测使本次 set 恒计为变更。"""
        h = FakeHandler()
        ss = _start(tmp_path, h, prior=Prior(target="y", severity={"missing": "low"}))
        ss.apply("bump", {"side": "left"})
        biz_before = json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8"))["biz"]
        o = ss.observe(Prior(target="z", severity={"missing": "low"}))  # 仅 target 变——graded 不变
        assert o.prior is not None and o.prior.target == "z" and o.biz.graded == {"missing": "g:low"}
        disk = json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8"))
        assert disk["prior"] == {"target": "z", "severity": {"missing": "low"}} and disk["biz"] == biz_before
        assert len(_log_lines(ss)) == 1 and o.validation.steps == 1  # 零日志零计步

    def test_no_change_set_zero_commit(self, tmp_path):
        """set 无变化零提交（observe 模式）：先验逐字未变 + 派生面零变化 = 零写。
        对照两路各有其一即写一次：派生面单独有变（先验未变——重推导读到了新工件）
        / 先验单独有变（派生面未变）。"""
        h = FakeHandler()
        prior = Prior(target="y", severity={"missing": "low"})
        ss = _start(tmp_path, h, prior=prior)
        with _pinned_ino(ss) as ino:
            ss.observe(prior)
            assert _ino(ss) == ino  # 零提交 = 零写（observation.json 未被重写）
            h.rederive_tag = "!"  # 派生面变、先验未变
            ss.observe(prior)
            assert _ino(ss) != ino and _reopen(ss).observation.biz.graded == {"missing": "g:low!"}
        h.rederive_tag = ""  # 派生面复原、先验变（仅 target）
        ss.observe(Prior(target="z", severity={"missing": "low"}))
        o = _reopen(ss).observation
        assert o.prior == Prior(target="z", severity={"missing": "low"}) and o.biz.graded == {"missing": "g:low"}

    def test_observe_seam_returning_without_set_rejected(self, tmp_path):
        """observe 更新缝必 set（④ 的观测侧对偶——先验更新不得静默丢弃）：域正常
        返回而未调 set →「先验更新未提交」fail-loud；守卫拒绝恒免费——零写零日志，
        先验与派生面保持原状。"""
        h = FakeHandler()
        h.observe_exits_clean = True
        ss = _start(tmp_path, h, prior=Prior(severity={"missing": "low"}))
        h.rederive_tag = "!"
        with _pinned_ino(ss) as ino:
            with pytest.raises(RuntimeError, match="先验更新未提交"):
                ss.observe(Prior(severity={"missing": "high"}))
            assert _ino(ss) == ino and _log_lines(ss) == []
        o = _reopen(ss).observation
        assert o.prior == Prior(severity={"missing": "low"}) and o.biz.graded == {"missing": "g:low"}

    def test_observe_seam_must_get_a_set_accepted(self, tmp_path):
        """「必 set」判据 = 有一次 set 被受理：域吞掉 ③ 的拒绝后正常返回——同样
        「先验更新未提交」fail-loud（唯一一次 set 被拒 = 先验仍未落盘）。"""
        h = FakeHandler()
        h.observe_swallows_rejection = True
        h.observe_set_kwargs = {"reward": 1.0}
        ss = _start(tmp_path, h, prior=Prior(target="y"))
        with pytest.raises(RuntimeError, match="先验更新未提交"):
            ss.observe(Prior(target="z"))
        assert _reopen(ss).observation.prior == Prior(target="y") and _log_lines(ss) == []

    def test_second_set_after_no_change_set_rejected(self, tmp_path):
        """无变化零提交的 set 仍是「已受理」：同锁内二次 set 拒绝（零写零日志）。"""
        h = FakeHandler()
        h.observe_double_set = True
        prior = Prior(severity={"missing": "low"})
        ss = _start(tmp_path, h, prior=prior)
        with _pinned_ino(ss) as ino:
            with pytest.raises(RuntimeError, match="单锁单 commit"):
                ss.observe(prior)
            assert _ino(ss) == ino and _log_lines(ss) == []

    def test_transition_domain_validation_write_ignored(self, tmp_path):
        """validation 是引擎事实：转移锁内域改 steps/终态旗不生效——壳取盘上现值
        （steps = 盘上 + 1、终态旗盘读）落盘。"""
        h = FakeHandler()
        h.tampers_validation = True
        ss = _start(tmp_path, h)
        ss.apply("bump", {"side": "left"})
        o = _reopen(ss).observation
        assert (o.validation.steps, o.validation.finished, o.validation.reward) == (1, False, 0.5)
        assert o.biz.v == 1  # biz 取自 o′（域写生效）

    def test_observe_domain_validation_write_ignored(self, tmp_path):
        """validation 零语义改写（裁定集 9）：observe 缝域改 steps/终态旗不生效。"""
        h = FakeHandler()
        h.tampers_validation = True
        ss = _start(tmp_path, h, prior=Prior(severity={"missing": "low"}))
        ss.apply("bump", {"side": "left"})
        o = ss.observe(Prior(severity={"missing": "high"}))
        assert (o.validation.steps, o.validation.finished, o.validation.reward) == (1, False, 0.5)
        assert o.biz.graded == {"missing": "g:high"}  # 派生键照常重推导


class TestInterleavedTransitions:
    """b1/b2 transition 交错 + 锁内 set（#260 裁定集 2/15–17）：无 biz 回退、无审计混入。"""

    def test_disjoint_keys_merge_and_audit_stays_per_branch(self, tmp_path):
        """b1.read → b2 完整提交（transition + 锁内 set）→ b1.transition → b1 锁内 set：
        不相交双键各自落盘、v 自盘上 fresh 值推进（零回退、零丢更新）；两条审计各
        stamp 本分支的 action/params/r/record（零混入）。"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_transition_slow = lambda: ss_b.apply("bump", {"side": "right"})
        ss_a.apply("bump", {"side": "left"})
        o = _reopen(ss_a).observation
        assert (o.biz.v, o.biz.left, o.biz.right) == (2, 1, 1) and o.validation.steps == 2
        assert _log_lines(ss_a) == [
            {"side": "right", "seen_v": 0, "action": "bump", "params": {"side": "right"}, "r": 0.25},
            {"side": "left", "seen_v": 0, "action": "bump", "params": {"side": "left"}, "r": 0.5},
        ]

    def test_stale_merge_is_domain_side_premise_not_framework_check(self, tmp_path):
        """机械合并是域侧前提（裁定集 16——框架不设键冲突检测）：域若拿慢面陈旧快照
        整写 biz（无视锁内 fresh o），他分支的更新即静默丢失——锁内 fresh o 是唯一
        正确合并基底；引擎事实面（steps 键控合并）不受域侧违规影响。"""
        h_a = FakeHandler()
        h_a.stale_merge = True
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_transition_slow = lambda: ss_b.apply("bump", {"side": "right"})
        ss_a.apply("bump", {"side": "left"})
        o = _reopen(ss_a).observation
        assert (o.biz.v, o.biz.left, o.biz.right) == (1, 1, 0)  # B 的 v/right 被陈旧整写回退
        assert o.validation.steps == 2  # steps 仍自盘上推进

    def test_prior_updated_during_transition_rejects_stale_commit(self, tmp_path):
        """检测牙 × 并行先验更新：转移慢面期间他分支 observe 改卡——本转移基于旧先验
        推导（推导输入 prior 已陈旧），锁内 set 被拒且恒免费；先验不回退，基于新先验
        重试即可。"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_transition_slow = lambda: ss_b.observe(Prior(target="z"))
        with pytest.raises(ValueError, match="并行更新"):
            ss_a.apply("bump")
        assert _log_lines(ss_a) == []
        o = _reopen(ss_a).observation
        assert o.prior is not None and o.prior.target == "z" and o.validation.steps == 0
        assert ss_a.apply("bump").validation.steps == 1  # 基于新先验重试可用

    def test_stale_o_cannot_regress_parallel_prior_update(self, tmp_path):
        """observe 缝 = 唯一合法改卡点（裁定集 7/8）：转移慢面期间他分支 observe 改卡，
        域若拿锁外旧读数构造 o′（o′.prior ≡ 进操作快照——冻结牙的 o′ 比对放过）提交——
        盘上先验已变即拒，旧 prior 不被写回（先验不回退、恒免费）。"""
        h_a = FakeHandler()
        h_a.stale_prior = True
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_transition_slow = lambda: ss_b.observe(Prior(target="z"))
        with pytest.raises(ValueError, match="并行更新"):
            ss_a.apply("bump")
        assert _log_lines(ss_a) == []
        o = _reopen(ss_a).observation
        assert o.prior is not None and o.prior.target == "z" and o.validation.steps == 0

    def test_steps_merge_from_disk_not_from_lock_entry_snapshot(self, tmp_path):
        """键控合并取盘上事实（非锁入场所发 o）：取锁后、set 前另有实例嵌套提交
        （目录级锁进程内可重入）——本分支 steps 仍 = 盘上 + 1，两条审计俱在。
        （biz 合并基底 = 锁内所发 o 是域侧前提，此处只钉引擎事实面。）"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_in_lock = lambda: ss_b.apply("bump", {"side": "right"})
        ss_a.apply("bump", {"side": "left"})
        o = _reopen(ss_a).observation
        assert o.validation.steps == 2
        assert [(r["action"], r["params"]) for r in _log_lines(ss_a)] == [
            ("bump", {"side": "right"}),
            ("bump", {"side": "left"}),
        ]


class TestBudgetPreGateOnly:
    """预算门 = 预门 only（#260 裁定集 11）：撤销 set 时预算复检——延迟扣减下拒绝
    **成功的**转移 = 浪费 + 零审计 + 诱发重试环；set 提交 steps = 盘上 + 1 可超 max
    （上界 = max + 并行分支数），budget_left 允许负值。"""

    def test_parallel_commit_lands_beyond_max_steps(self, tmp_path):
        """超额消费：预门放行（steps 0 < max 1）后他分支先提交——本分支 set 照常提交，
        steps = 盘上 + 1 = 2 > max 持久化；此后预门关死（串行快失败），免费动作照常。"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a, max_steps=1)
        ss_b = _reopen(ss_a)
        h_a.on_transition_slow = lambda: ss_b.apply("bump", {"side": "right"})
        o = ss_a.apply("bump", {"side": "left"})
        assert (o.validation.steps, o.validation.max_steps) == (2, 1)
        assert _reopen(ss_a).observation.validation.steps == 2  # 超额持久化
        assert [r["action"] for r in _log_lines(ss_a)] == ["bump", "bump"]  # 成功转移不因超额被拒
        h_a.on_transition_slow = None  # 交错钩子只服务首步
        with pytest.raises(RuntimeError, match="预算耗尽"):
            ss_a.apply("bump")
        assert len(_log_lines(ss_a)) == 2  # 预门拒绝恒免费零日志（门拒绝在转移前）
        assert ss_a.apply("peek").validation.steps == 2  # 免费动作过预算门

    def test_failed_attempt_beyond_max_records_negative_budget_left(self, tmp_path):
        """失败吃步同自盘上推进：budget_left 允许负值（不截断、不拒绝入账）。"""
        h_a = FakeHandler()
        h_a.fail_actions = {"bump"}
        ss_a = _start(tmp_path, h_a, max_steps=1)
        ss_b = _reopen(ss_a)
        h_a.on_transition_slow = lambda: ss_b.apply("bump")
        with pytest.raises(RuntimeError, match="动作过激"):
            ss_a.apply("bump")
        rec = _log_lines(ss_a)[1]
        assert rec["failed"] is True and (rec["steps"], rec["budget_left"]) == (2, -1)
        assert _reopen(ss_a).observation.validation.steps == 2


class TestShellSideSeams:
    """finish 壳侧缝（#260 裁定集 14）：无 set——锁内盘上重读，biz 恒盘上现值，
    settle 窗口内的并行提交不回退（abandon 无 set 壳侧，属过渡保留面不在本票改动）。"""

    def test_finish_commit_keeps_parallel_commit_made_during_settle(self, tmp_path):
        """第三踩踏窗：settle 慢面期间他分支提交——finish 写盘上重读的观测（非 settle
        前旧 o），并行转移的 biz/steps 不回退。"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a)
        ss_b = _reopen(ss_a)
        h_a.on_settle = lambda: ss_b.apply("bump", {"side": "right"})
        v = ss_a.finish()
        assert v.accepted is True and v.decision_log[-1] == {"action": "finish"}
        o = _reopen(ss_a).observation
        assert o.validation.finished is True and (o.validation.steps, o.biz.v, o.biz.right) == (1, 1, 1)
        assert [r["action"] for r in _log_lines(ss_a)] == ["bump", "finish"]


class TestLockHeldAcrossMergeAndCommit:
    def test_domain_lock_context_holds_directory_lock_cross_process(self, tmp_path):
        """单次锁获取贯穿域合并与框架记账（#260 裁定集 2——跨进程面）：子进程的域身处
        lock() 体内（合并 → set 之间）即持有会话目录提交锁——本进程 commit_lock 直至
        域 set 完成、锁释放才取到，取到那一刻提交已在盘上。read() 不加锁（裁定集 5）
        ——他进程持锁期间照常快照读。（进程内交错用例不经 flock——目录锁可重入，须由
        跨进程面钉互斥；握手靠 go 信号文件，不依赖计时。）"""
        import signal
        import subprocess
        import sys
        from pathlib import Path

        def _alarm(*_: object) -> None:
            raise TimeoutError("read() 阻塞在会话目录锁上（读不应加锁）")

        ss = _start(tmp_path)
        go = tmp_path / "go"
        child = subprocess.Popen(  # 退出码与 stderr 在下方显式核对
            [
                sys.executable,
                "-c",
                "import os, sys, time\n"
                f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
                "import test_pomdp_handler as t\n"
                "from mflowy.driver.session import POMDPSession\n"
                "\n"
                "class HoldingHandler(t.FakeHandler):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.on_in_lock = self._hold  # 身处锁内（合并 → set 之间）\n"
                "\n"
                "    def _hold(self):\n"
                "        print('held', flush=True)\n"
                f"        deadline = time.monotonic() + 60\n"
                f"        while not os.path.exists({str(go)!r}):\n"
                "            if time.monotonic() > deadline:\n"
                "                raise SystemExit('go signal never arrived')\n"
                "            time.sleep(0.01)\n"
                "\n"
                f"s = POMDPSession[t.Biz, t.Prior].open({ss.observation_json!r}, handler=HoldingHandler())\n"
                "s.apply('bump', {'side': 'left'})\n",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert child.stdout is not None
            if child.stdout.readline().strip() != "held":  # 子进程未抵锁内——带 stderr 失败
                _, err = child.communicate(timeout=30)
                pytest.fail(f"child did not reach the lock context: {err}")
            previous = signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(10)  # read() 若加锁即永久阻塞（子进程在等 go）——看门狗兜底
            try:
                try:
                    assert ss.read().biz.v == 0  # 他进程持锁期间照常返回，见完整旧文件（提交尚未发生）
                finally:
                    signal.alarm(0)
            finally:  # 看门狗若在撤防途中触发，处理器仍复原（不外溢到其他用例）
                signal.signal(signal.SIGALRM, previous)
            go.touch()  # 放行子进程：域 set → 释放锁
            with ss.commit_lock():  # 取到锁 = 域 set 已完成
                landed = _reopen(ss).observation
            _, err = child.communicate(timeout=30)
            assert child.returncode == 0, err
            assert (landed.biz.v, landed.validation.steps) == (1, 1)  # 子进程的提交完整落盘
        finally:
            go.touch()  # 任何失败路径都放行子进程，不留持锁孤儿
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)


class TestPayloadGuards:
    """set 载荷守卫：reward 严格数值面（bool/str 不冒充奖励）——与代管键冲突同规，缝位
    守卫拒绝恒免费零日志（#245「stamp 冲突恒免费」先例的同类项；#260 裁定集未单列）。"""

    @pytest.mark.parametrize("bad", [True, "0.5"])
    def test_non_numeric_reward_rejected_free(self, tmp_path, bad):
        """bool/str 不冒充奖励：set 带非数值 reward = fail-loud 且恒免费（域载荷违规
        不是 π 的预算消费）。"""
        h = FakeHandler()
        h.bad_reward = bad
        ss = _start(tmp_path, h)
        with pytest.raises(ValueError, match="reward"):
            ss.apply("bump")
        assert _log_lines(ss) == [] and ss.observation.validation.steps == 0
