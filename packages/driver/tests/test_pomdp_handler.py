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
from collections.abc import Callable, Mapping
from typing import Any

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
    """doubles 假域：四动作词表（noop/bump/tamper 计步、peek 免费）；state() 双缝——
    开局 state(prior) 推导 S₀、observe state(prior, o) 保留版本历史重推导分级面。

    行为开关：``fail_actions``（transition 抛——失败吃步）、``settle_reason``
    （结算拒收——拒收后可续局）、``stamp_collision``（record 携 "r"——框架代
    stamp 单源负例）、``on_transition``（转移内回调——键控合并交错测试）。
    tamper 动作 = 契约负例（转移内改先验——冻结牙触发面）。
    """

    def __init__(self) -> None:
        self.calls: list[tuple] = []  # 调用轨迹（state 双缝入参形态断言面）
        self.fail_actions: set[str] = set()
        self.settle_reason: str | None = None
        self.stamp_collision = False
        self.rollback_tampers = False  # 契约负例：回滚内改先验
        self.on_transition: Callable[[], Any] | None = None
        self.on_settle: Callable[[], Any] | None = None  # settle 内回调（交错测试）
        self.on_state_observe: Callable[[], Any] | None = None  # observe 重推导内回调（交错测试）

    @property
    def actions(self) -> list[Action]:
        return [
            Action(name="noop"),
            Action(name="bump"),
            Action(name="tamper"),
            Action(name="peek", counts_step=False),
        ]

    def state(self, prior: Prior, *args: Any, **kwargs: Any) -> Biz:
        self.calls.append(("state", prior.model_copy(deep=True), args[0] if args else None))
        graded = {k: f"g:{v}" for k, v in prior.severity.items()}
        if args:  # observe 缝：带当前 o——版本历史保留、先验敏感面重推导
            o = args[0]
            assert isinstance(o, Observation)
            if self.on_state_observe is not None:
                self.on_state_observe()
            return Biz(v=o.biz.v, graded=graded)
        return Biz(v=0, graded=graded)  # 开局 S₀

    def transition(
        self, o: Observation[Biz, Prior], action: str, params: Mapping[str, Any] | None, *args: Any, **kwargs: Any
    ) -> StepResult[Biz]:
        if action in self.fail_actions:
            raise RuntimeError(f"动作过激: {action}")
        if self.on_transition is not None:
            self.on_transition()
        if action == "noop":  # 执行必入账：no-op = reward 0 的真实决策记录
            return StepResult[Biz](biz=o.biz.model_copy(), reward=0, record={})
        if action == "peek":  # 免费动作：不吃步、仍入账（r=None）
            return StepResult[Biz](biz=o.biz.model_copy(), reward=None, record={"peek": True})
        if action == "tamper":  # 契约负例：转移内改先验（⑧ 动作面冻结）
            o.prior = Prior(target="rogue")
            return StepResult[Biz](biz=o.biz.model_copy(), reward=0, record={})
        assert action == "bump"
        record: dict = {"r": 9.9} if self.stamp_collision else {"v": o.biz.v + 1}
        return StepResult[Biz](biz=Biz(v=o.biz.v + 1, graded=o.biz.graded), reward=0.5, record=record)

    def rollback(self, o: Observation[Biz, Prior], *args: Any, **kwargs: Any) -> StepResult[Biz]:
        if self.rollback_tampers:  # 契约负例：回滚内改先验（⑧ 动作面冻结）
            o.prior = Prior(target="rogue")
        return StepResult[Biz](biz=Biz(v=0, graded=o.biz.graded), reward=-0.1, record={"to_v": 0})

    def settle(self, o: Observation[Biz, Prior], *args: Any, **kwargs: Any) -> Settlement:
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

    def test_load_or_start_new_requires_prior_and_max_steps(self, tmp_path):
        """Handler 模式新建：prior（state() 唯一 S 产出口必填）+ max_steps（预算门）
        缺一 fail-loud。"""
        with pytest.raises(ValueError, match="prior"):
            POMDPSession[Biz, Prior].load_or_start(root=tmp_path, handler=FakeHandler(), max_steps=3)
        with pytest.raises(ValueError, match="max_steps"):
            POMDPSession[Biz, Prior].load_or_start(root=tmp_path, handler=FakeHandler(), prior=Prior())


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
        assert disk["actions"] == ["noop", "bump", "tamper", "peek"]  # ④ names 投影（不带吃步标记）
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


# ── apply：转移 commit 缝 / 声明查表计步 / 执行必入账 / 失败吃步 / 冻结牙 ────


class TestApplyTransition:
    def _log_lines(self, ss) -> list[dict]:
        return [json.loads(x) for x in (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()]

    def test_transition_commits_with_r_stamped_by_framework(self, tmp_path):
        """commit 缝 = 转移返回 → log.append（r 代 stamp）→ 原子写：biz = StepResult.biz
        （S′ typed）；reward 面同步；record 域体 + 框架 stamp 的 action/r。"""
        ss = _start(tmp_path, prior=Prior(severity={"missing": "high"}))
        o = ss.apply("bump")
        assert isinstance(o.biz, Biz) and o.biz.v == 1 and o.biz.graded == {"missing": "g:high"}
        assert o.validation.steps == 1 and o.validation.reward == 0.5
        assert self._log_lines(ss) == [{"v": 1, "action": "bump", "r": 0.5}]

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
        assert ss.apply("peek").validation.steps == 2  # 免费动作过预算门

    def test_unknown_action_fails_loud_with_candidates(self, tmp_path):
        """词表单源 = Handler.actions：未知动作 fail-loud 带候选清单（顺带收掉
        o.actions 不刷新的不对称——投影与查表同源）。"""
        ss = _start(tmp_path)
        with pytest.raises(ValueError, match=r"候选.*bump.*noop.*peek.*tamper"):
            ss.apply("clean__drop")
        assert ss.observation.actions == ["noop", "bump", "tamper", "peek"]

    def test_execution_always_recorded_noop_is_reward_zero(self, tmp_path):
        """执行必入账（无 veto）：no-op = reward 0 的真实决策记录——状态未变仍
        吃步入账（预算已耗必记账；no-op veto 机制随 #246 data 搬迁退役）。"""
        ss = _start(tmp_path)
        o = ss.apply("noop")
        assert o.biz.v == 0  # 状态未变
        assert o.validation.steps == 1 and o.validation.reward == 0  # 但吃了步、入了账
        assert self._log_lines(ss) == [{"action": "noop", "r": 0}]

    def test_failed_transition_eats_step_and_logs_failure(self, tmp_path):
        """失败吃步（#225 裁定 3）：计数动作转移失败 = steps 提交 + 失败决策条目
        （r=None、错误入 note）后 re-raise；盘上状态不推进（转移半改不落盘）。"""
        h = FakeHandler()
        h.fail_actions = {"bump"}
        ss = _start(tmp_path, h)
        with pytest.raises(RuntimeError, match="动作过激"):
            ss.apply("bump")
        o = POMDPSession[Biz, Prior].open(ss.observation_json, handler=FakeHandler()).observation
        assert o.validation.steps == 1 and o.validation.reward is None and o.biz.v == 0
        rec = self._log_lines(ss)[0]
        assert rec["action"] == "bump" and rec["failed"] is True and rec["r"] is None
        assert rec["steps"] == 1 and "RuntimeError: 动作过激" in rec["note"]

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
        assert self._log_lines(ss) == [{"action": "abandon", "reason": "改协议"}]
        assert ss.observation.validation.steps == 0

    def test_prior_frozen_in_transition_guard_is_free(self, tmp_path):
        """⑧ 动作面先验冻结牙：转移内改 prior（tamper）= 契约违规 fail-loud；守卫
        拒绝恒免费——零日志零计步、盘上先验不变。"""
        ss = _start(tmp_path, prior=Prior(target="y"))
        with pytest.raises(ValueError, match="冻结"):
            ss.apply("tamper")
        assert (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8") == ""
        o = ss.observation
        assert o.prior is not None and o.prior.target == "y" and o.validation.steps == 0

    def test_record_stamp_keys_are_framework_owned(self, tmp_path):
        """r 代 stamp 单源：StepResult.record 携 "action"/"r" 键 = 框架代管键
        冲突 fail-loud（宁拒一次合法输入，绝不静默改写语义）。"""
        h = FakeHandler()
        h.stamp_collision = True
        ss = _start(tmp_path, h)
        with pytest.raises(ValueError, match="框架代 stamp"):
            ss.apply("bump")
        assert (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8") == ""

    def test_interleaved_branch_steps_merge_from_disk(self, tmp_path):
        """键控合并：分支 A 转移内嵌套分支 B 完整提交——A 的 commit 从盘上事实
        （B 的 steps）+ counted 推进，非内存整写覆盖（分支间可交换）。"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a)
        ss_b = POMDPSession[Biz, Prior].open(ss_a.observation_json, handler=FakeHandler())
        h_a.on_transition = lambda: ss_b.apply("bump")
        o = ss_a.apply("bump")
        assert o.validation.steps == 2  # 盘上 1（B 嵌套提交）+ 1（A）
        assert len(self._log_lines(ss_a)) == 2  # 两分支决策日志均在
        assert (
            POMDPSession[Biz, Prior].open(ss_a.observation_json, handler=FakeHandler()).observation.validation.steps
            == 2
        )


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
    def _log_len(self, ss) -> int:
        return len((ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines())

    def test_observe_updates_prior_rederives_biz_projection(self, tmp_path):
        """⑧ observe 缝：state(prior, o) 重推导——先验敏感面（graded）随新 prior
        更新、版本历史（v）保留；写观测派生面（盘上 o 更新）。"""
        h = FakeHandler()
        ss = _start(tmp_path, h, prior=Prior(severity={"missing": "low"}))
        ss.apply("bump")
        o = ss.observe(Prior(target="y", severity={"missing": "high", "outlier": "mid"}))
        assert o.prior is not None and o.prior.severity == {"missing": "high", "outlier": "mid"}
        assert o.biz.v == 1 and o.biz.graded == {"missing": "g:high", "outlier": "g:mid"}  # 历史保留+面重推导
        assert h.calls[1][0] == "state" and h.calls[1][2] is not None  # 双缝入参形态：state(prior, o)——o 入参
        disk = json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8"))
        assert disk["biz"]["graded"] == {"missing": "g:high", "outlier": "g:mid"}  # 派生面写盘

    def test_observe_zero_transfer_boundary(self, tmp_path):
        """③ 零转移边界：observe 决策日志零追加、不吃步（步数恒盘读）。"""
        ss = _start(tmp_path)
        ss.apply("bump")
        o = ss.observe(Prior(severity={"missing": "high"}))
        assert self._log_len(ss) == 1 and o.validation.steps == 1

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

    def test_observe_terminal_flags_and_steps_from_disk(self, tmp_path):
        """③ 终态旗/步数恒盘读：并行提交的终态与步数不被 observe 内存态覆盖。"""
        ss = _start(tmp_path, max_steps=1)
        ss_b = POMDPSession[Biz, Prior].open(ss.observation_json, handler=FakeHandler())
        ss_b.apply("bump")  # 分支 B 完整提交（steps 0→1）
        o = ss.observe(Prior(severity={"missing": "high"}))
        assert o.validation.steps == 1  # 盘读（B 的提交不被覆盖回退）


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
    def _log_len(self, ss) -> int:
        return len((ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines())

    def test_observe_updates_prior_rederives_biz_projection(self, tmp_path):
        """⑧ observe 缝：state(prior, o) 重推导——先验敏感面（graded）随新 prior
        更新、版本历史（v）保留；写观测派生面（盘上 o 更新）。"""
        h = FakeHandler()
        ss = _start(tmp_path, h, prior=Prior(severity={"missing": "low"}))
        ss.apply("bump")
        o = ss.observe(Prior(target="y", severity={"missing": "high", "outlier": "mid"}))
        assert o.prior is not None and o.prior.severity == {"missing": "high", "outlier": "mid"}
        assert o.biz.v == 1 and o.biz.graded == {"missing": "g:high", "outlier": "g:mid"}  # 历史保留+面重推导
        assert h.calls[1][0] == "state" and h.calls[1][2] is not None  # 双缝入参形态：state(prior, o)——o 入参
        disk = json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8"))
        assert disk["biz"]["graded"] == {"missing": "g:high", "outlier": "g:mid"}  # 派生面写盘

    def test_observe_zero_transfer_boundary(self, tmp_path):
        """③ 零转移边界：observe 决策日志零追加、不吃步（步数恒盘读）。"""
        ss = _start(tmp_path)
        ss.apply("bump")
        o = ss.observe(Prior(severity={"missing": "high"}))
        assert self._log_len(ss) == 1 and o.validation.steps == 1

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

    def test_observe_terminal_flags_and_steps_from_disk(self, tmp_path):
        """③ 终态旗/步数恒盘读：并行提交的终态与步数不被 observe 内存态覆盖。"""
        ss = _start(tmp_path, max_steps=1)
        ss_b = POMDPSession[Biz, Prior].open(ss.observation_json, handler=FakeHandler())
        ss_b.apply("bump")  # 分支 B 完整提交（steps 0→1）
        o = ss.observe(Prior(severity={"missing": "high"}))
        assert o.validation.steps == 1  # 盘读（B 的提交不被覆盖回退）


# ── rollback / finish（结算）/ abandon ──────────────────────────────────────


class TestRollbackFinishAbandon:
    def _log_lines(self, ss) -> list[dict]:
        return [json.loads(x) for x in (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()]

    def test_rollback_appends_record_never_truncates(self, tmp_path):
        """回滚 commit：StepResult.biz 指针回拨 + rollback 记录（不删行、不吃步——
        回滚非转移预算面）；r 代 stamp 同 apply。"""
        ss = _start(tmp_path)
        ss.apply("bump")
        o = ss.rollback()
        assert o.biz.v == 0 and o.validation.steps == 1 and o.validation.reward == -0.1
        recs = self._log_lines(ss)
        assert [r["action"] for r in recs] == ["bump", "rollback"]  # 不删行
        assert recs[1] == {"to_v": 0, "action": "rollback", "r": -0.1}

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
        assert [r["action"] for r in self._log_lines(ss)] == ["bump"]  # 零追加

    def test_finish_settles_and_marks_terminal(self, tmp_path):
        """结算：settle 受收 → finish 记录 + 终态投影 + FinishVerdict（decision_log
        壳单源组装——含 finish 条目）；终态后动作面为空。"""
        ss = _start(tmp_path)
        ss.apply("bump")
        v = ss.finish()
        assert v.accepted is True and v.terminal_utility == {"final_v": 1}
        assert v.deliverables == {"plan": "p.yaml"} and v.reason is None
        assert [r["action"] for r in v.decision_log] == ["bump", "finish"]
        assert ss.is_terminal is True
        assert self._log_lines(ss)[-1] == {"action": "finish"}  # 终局非转移——r 面不携带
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
        assert self._log_lines(ss) == []  # 零提交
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
        v2 = POMDPSession[Biz, Prior].open(ss.observation_json, handler=FakeHandler()).finish()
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
        assert ss.abandon(reason="改协议重开") == ack  # 幂等 no-op 回执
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


class TestFailedTransitionReentrantCommit:
    def test_failed_transition_after_reentrant_commit_no_second_entry(self, tmp_path):
        """失败吃步 × 重入 commit：转移内重入完成提交后 raise——该次尝试已入账，
        不追加第二条失败条目（一次尝试一条审计记录）。"""
        h = FakeHandler()
        ss = _start(tmp_path, h)
        ss_b = POMDPSession[Biz, Prior].open(ss.observation_json, handler=FakeHandler())

        def _bump_then_raise() -> None:
            ss_b.apply("bump")
            raise RuntimeError("收尾崩")

        h.on_transition = _bump_then_raise
        with pytest.raises(RuntimeError, match="收尾崩"):
            ss.apply("bump")
        recs = [
            json.loads(x) for x in (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()
        ]
        assert [r["action"] for r in recs] == ["bump"]  # 重入那条即审计面——零失败条目
        o = POMDPSession[Biz, Prior].open(ss.observation_json, handler=FakeHandler()).observation
        assert o.validation.steps == 1  # 重入提交的计步保留（不双计）


class TestInterleavedFinishSingleCommit:
    def test_interleaved_finish_single_commit(self, tmp_path):
        """finish 双 commit 守卫：settle 窗口内并行分支已收局——锁内重读后不
        重复 append finish 条目（键控合并；一次尝试一条记录）。"""
        h_a = FakeHandler()
        ss_a = _start(tmp_path, h_a)
        ss_b = POMDPSession[Biz, Prior].open(ss_a.observation_json, handler=FakeHandler())
        h_a.on_settle = lambda: ss_b.finish()  # settle 窗口内 B 完整收局
        v = ss_a.finish()
        assert v.accepted is True
        recs = [json.loads(x) for x in (ss_a.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()]
        assert [r["action"] for r in recs].count("finish") == 1  # 双 commit 由锁内重读杜绝
        assert POMDPSession[Biz, Prior].open(ss_a.observation_json, handler=FakeHandler()).is_terminal


class TestObserveMergesParallelCommitInsideLock:
    def test_observe_merges_parallel_commit_inside_lock(self, tmp_path):
        """observe 锁纪律：state() 重推导期间的并行提交（锁外慢面）在锁内重读
        合并——步数/终态旗不被投影回退。"""
        h = FakeHandler()
        ss = _start(tmp_path, h, max_steps=3)
        ss_b = POMDPSession[Biz, Prior].open(ss.observation_json, handler=FakeHandler())
        h.on_state_observe = lambda: ss_b.apply("bump")  # 重推导窗口内 B 完整提交（steps 0→1）
        o = ss.observe(Prior(severity={"missing": "high"}))
        assert o.validation.steps == 1  # B 的提交不被覆盖回退
