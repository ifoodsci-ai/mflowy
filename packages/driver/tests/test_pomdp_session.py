"""POMDPSession 会话壳契约测试（#89 + #226 基座重构）：六操作上下文 = 全部业务流程的缝。

独立真源 = #89 设计稿 + #226 裁定集：两文件纪律（observation 整读改写/decision.log
追加即 commit）、终态门/预算门、counts_step 单源记账（②）、o_actions 投影钩子
（④）、observe 计算语义（③——观测派生面写盘、终态旗恒盘读、零转移边界）、盘上
memo（③——会话路径锚定、随磁盘 o 水化）、动作面先验冻结（⑧）、decision log
补 r 机制（⑥）、load_or_start 与 observation_json 绝对路径（②/#242 状态文件本体锚）。假域不打真实节点——壳测试零域依赖。
"""

import json
from pathlib import Path

import pytest
from mflowy.driver.pomdp import TOP_K_DECISIONS, Observation
from mflowy.driver.session import (
    DECISION_LOG_FILE,
    MEMO_FILE,
    OBSERVATION_FILE,
    CorruptSessionStateError,
    POMDPSession,
)


def _start(root, **kw) -> POMDPSession:
    """新开 + 开局 commit 的最小会话（prior 固定，供冻结测试改写对照）。"""
    ss = POMDPSession(root, prefix="t_")
    with ss.start_ctx(max_steps=3, prior=kw.get("prior", {"target": "y"}), biz={"v": 0}):
        (ss.dir / "v0.parquet").write_bytes(b"df")  # 工件先行（域侧物化）
    return ss


def _apply(ss: POMDPSession, action: str = "clean__x", *, reward: float = 0.1, version: int = 1) -> None:
    """最小可复用一步（壳单源计步——域不手动自增，②）：工件 → 置 r → 追加（commit）。"""
    with ss.apply_ctx(action) as (o, log):
        (ss.dir / f"v{version}.parquet").write_bytes(b"out")
        o.validation.reward = reward  # ⑥ 补 r：commit 前置 r，壳 stamp 进记录
        log.append({"step": len(log) + 1, "action": action, "v": version})
        o.biz = {**o.biz, "v": version}


# 另一个进程的等锁者：报「已在等」后开始等会话提交锁，拿到后打印等了多久（秒）。
# 会话锁的可重入是进程级的，同进程的线程再进会被当成重入——互斥与租约的用例必须用真子进程。
# 带 "gated" 实参：import 与 open 做完后先报 "ready"，读到 stdin 放行行才开始等锁——解释器
# 启动与 import 的开销（0.1–0.2s）不占租约（#287：此前全从租约里扣，留给「等到租约到期」
# 的预算只剩零点几毫秒，机器稍慢即偶红）。
_WAIT_COMMIT_LOCK = """\
import sys, time
from mflowy.driver.session import POMDPSession

ss = POMDPSession.open(sys.argv[1])
if "gated" in sys.argv[2:]:
    print("ready", flush=True)
    sys.stdin.readline()
print("waiting", flush=True)
t0 = time.monotonic()
with ss.commit_lock():
    pass
print(f"{time.monotonic() - t0:.3f}")
"""


# ── 生命周期：构造 / open / start / load_or_start ──────────────────────────


class TestLifecycle:
    def test_new_session_mints_dir_files_and_id_prefix(self, tmp_path):
        ss = POMDPSession(tmp_path, prefix="cs_")
        assert ss.id.startswith("cs_") and ss.dir == tmp_path / ss.id and ss.dir.is_dir()
        assert (
            ss.observation_json == str(ss.dir / "observation.json") and Path(ss.observation_json).is_absolute()
        )  # ②/#242 寻址 = 状态文件绝对路径
        assert [p.name for p in ss.dir.iterdir()] == [DECISION_LOG_FILE]  # 盘上两件之一（rules.pkl 退役）
        assert (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8") == ""  # 空日志
        assert not (ss.dir / OBSERVATION_FILE).exists()  # 未开局——start_ctx 才是 commit 点

    def test_open_missing_dir_and_unopened_fail_loud(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="会话不存在"):
            POMDPSession.open(tmp_path / "nope" / OBSERVATION_FILE)
        ss = POMDPSession(tmp_path)
        with pytest.raises(FileNotFoundError, match="未开局"):
            POMDPSession.open(ss.observation_json)

    def test_open_relative_anchor_fails_loud(self, tmp_path):
        """② observation_json 绝对路径：相对路径在 #207 锚定后有歧义——open/load_or_start 双入口 fail-loud。"""
        _start(tmp_path)
        name = next(p.name for p in tmp_path.iterdir() if p.is_dir())
        with pytest.raises(ValueError, match="绝对路径"):
            POMDPSession.open(f"{name}/{OBSERVATION_FILE}")
        with pytest.raises(ValueError, match="绝对路径"):
            POMDPSession.load_or_start(observation_json=f"{name}/{OBSERVATION_FILE}")

    def test_start_ctx_commits_observation_and_artifact_first(self, tmp_path):
        ss = _start(tmp_path)
        obs = Observation.model_validate(json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8")))
        assert obs.prior == {"target": "y"} and obs.biz == {"v": 0}
        assert obs.validation.max_steps == 3 and obs.validation.steps == 0 and obs.validation.reward is None
        assert obs.validation.recent_decisions == []
        assert "session_id" not in obs.model_dump()  # ① session_id 出观测
        assert (ss.dir / "v0.parquet").exists()  # 工件先于观测（body 内物化）

    def test_start_ctx_twice_raises(self, tmp_path):
        ss = _start(tmp_path)
        with pytest.raises(FileExistsError, match="已开局"):
            with ss.start_ctx(max_steps=3):
                pass

    def test_open_roundtrip_and_is_terminal(self, tmp_path):
        ss = _start(tmp_path)
        again = POMDPSession.open(ss.observation_json)
        assert again.id == ss.id and again.is_terminal is False


class TestLoadOrStart:
    """② 生命周期缝（Handle load_or_start 的壳面）：给 observation_json 加载、不给新建。"""

    def test_given_anchor_loads(self, tmp_path):
        ss = _start(tmp_path)
        _apply(ss)
        again = POMDPSession.load_or_start(observation_json=ss.observation_json, counts_step=lambda a: True)
        assert again.dir == ss.dir and again.id == ss.id
        assert again.observation.validation.steps == 1  # 盘上事实（非重开局）

    def test_without_anchor_mints_under_root(self, tmp_path):
        ss = POMDPSession.load_or_start(root=tmp_path, prefix="t_")
        assert ss.dir.parent == tmp_path and ss.id.startswith("t_")  # 不给新建
        assert not (ss.dir / OBSERVATION_FILE).exists()  # 未开局（开局 commit 在 start_ctx）

    def test_missing_anchor_fails_loud(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="会话不存在"):
            POMDPSession.load_or_start(observation_json=str(tmp_path / "nope" / OBSERVATION_FILE))

    def test_neither_anchor_nor_root_fails_loud(self):
        with pytest.raises(ValueError, match="root"):
            POMDPSession.load_or_start()


# ── apply：门 / 单源计步 / commit 写序 / 免费失败 / 投影 / 补 r ────────────


class TestApplyCtx:
    def test_apply_commits_log_then_observation(self, tmp_path):
        ss = _start(tmp_path)
        _apply(ss)
        log_lines = (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()
        assert len(log_lines) == 1 and json.loads(log_lines[0])["action"] == "clean__x"
        o = POMDPSession.open(ss.observation_json)._load_observation()
        assert o.validation.steps == 1 and o.validation.reward == 0.1 and o.biz["v"] == 1
        assert o.validation.recent_decisions == [json.loads(log_lines[0])]  # 投影 = 日志尾

    def test_step_accounting_single_source(self, tmp_path):
        """② 步数记账单源化：壳按 counts_step 谓词在 commit 缝计步——域内手动自增退役。"""
        ss = _start(tmp_path)
        for i in (1, 2, 3):
            _apply(ss, version=i)  # 假域零手动自增——步数全由壳记
        assert POMDPSession.open(ss.observation_json)._load_observation().validation.steps == 3
        with pytest.raises(RuntimeError, match="预算耗尽"):
            with ss.apply_ctx("clean__x"):
                pass

        # counts_step 策略：免费动作不吃步（model 域口径的原型）
        ss3 = POMDPSession(tmp_path / "free", counts_step=lambda a: a.startswith("run_"))
        with ss3.start_ctx(max_steps=3):
            pass
        for i in (1, 2, 3):
            with ss3.apply_ctx("set_hp") as (o, log):
                o.biz = {**o.biz, "hp": i}  # 免费动作仍可变更观测
                log.append({"action": "set_hp"})
        with ss3.apply_ctx("run_hpo") as (o, log):
            log.append({"action": "run_hpo"})
        assert POMDPSession.open(ss3.observation_json)._load_observation().validation.steps == 1

    def test_terminal_gate_blocks_apply_and_rollback(self, tmp_path):
        ss = _start(tmp_path)
        with ss.finish_ctx() as (o, log):
            o.validation.finished = True
            log.append({"action": "finish"})
        with pytest.raises(RuntimeError, match="已终态"):
            with ss.apply_ctx("clean__x"):
                pass
        with pytest.raises(RuntimeError, match="已终态"):
            with ss.rollback_ctx():
                pass

    def test_failed_counting_apply_eats_step_and_logs_failure(self, tmp_path):
        """失败吃步（#225 裁定 3，取代 #234「失败恒免费」）：计数动作失败 = steps
        提交 + 失败决策日志条目（r=None、错误入 note）后 re-raise——max_steps 门
        界住 π 的重试环。孤儿工件无害（重试覆写同号）。"""
        ss = _start(tmp_path)
        with pytest.raises(RuntimeError, match="过激"):
            with ss.apply_ctx("clean__x") as (o, log):
                (ss.dir / "v1.orphan").write_bytes(b"orphan")  # 工件先写
                o.biz = {**o.biz, "v": "half-mutated"}  # body 半改内存态
                raise RuntimeError("动作过激被拒")
        lines = (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()
        rec = json.loads(lines[0])
        assert rec["action"] == "clean__x" and rec["failed"] is True and rec["r"] is None
        assert "RuntimeError: 动作过激被拒" in rec["note"]
        reopened = POMDPSession.open(ss.observation_json)  # 一致性牙齿不撕裂
        o = reopened._load_observation()
        assert o.validation.steps == 1 and o.validation.reward is None
        assert o.biz == {"v": 0}  # 半改内存态丢弃（盘上事实推进）
        assert o.validation.recent_decisions == [rec]
        assert (ss.dir / "v1.orphan").exists()

    def test_failed_free_apply_stays_free(self, tmp_path):
        """免费动作（counts_step=False）失败仍零日志零计步——确定性拒绝无重试环风险。"""
        ss = POMDPSession(tmp_path / "free", counts_step=lambda a: a.startswith("run_"))
        with ss.start_ctx(max_steps=3):
            pass
        with pytest.raises(ValueError, match="超纲"):
            with ss.apply_ctx("set_hp") as (o, log):
                raise ValueError("参数超纲")
        assert (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8") == ""
        assert POMDPSession.open(ss.observation_json)._load_observation().validation.steps == 0

    def test_failure_after_commit_completes_projection_without_second_entry(self, tmp_path):
        """commit 后残余窗口（log.append 之后 body 仍抛）：补齐投影完成该 commit，
        不追加第二条失败条目（一次尝试一条审计记录）。"""
        ss = _start(tmp_path)
        with pytest.raises(RuntimeError, match="收尾崩"):
            with ss.apply_ctx("clean__x") as (o, log):
                o.validation.reward = 0.5
                log.append({"step": len(log) + 1, "action": "clean__x", "v": 1})
                o.biz = {**o.biz, "v": 1}
                raise RuntimeError("收尾崩")
        lines = (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 and "failed" not in json.loads(lines[0])
        o = POMDPSession.open(ss.observation_json)._load_observation()
        assert o.validation.steps == 1 and o.biz["v"] == 1  # commit 完成（含 r=0.5）

    def test_gate_rejections_stay_free(self, tmp_path):
        """门自身拒绝（终态/预算耗尽）在计步前——恒免费零日志。"""
        ss = _start(tmp_path)  # max_steps=3
        for _ in range(3):
            _apply(ss)
        with pytest.raises(RuntimeError, match="预算耗尽"):
            with ss.apply_ctx("clean__x"):
                pass
        assert len((ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()) == 3

    def test_prior_frozen_in_action_plane(self, tmp_path):
        """⑧ 先验生命周期：动作面（apply/rollback）冻结——init/更新只走 load_or_start/observe 缝。"""
        ss = _start(tmp_path, prior={"target": "y", "nested": {"k": [1, 2]}})
        with pytest.raises(ValueError, match="冻结"):
            with ss.apply_ctx("clean__x") as (o, log):
                o.prior = {"target": "y2"}  # 动作面改卡（整体替换）
        with pytest.raises(ValueError, match="冻结"):
            with ss.apply_ctx("clean__x") as (o, log):
                assert o.prior is not None  # mypy/pyright 收窄（嵌套改写负例）
                o.prior["nested"]["k"].append(3)  # 嵌套就地改写（浅拷贝比对漏检面）
        assert POMDPSession.open(ss.observation_json)._load_observation().prior == {
            "target": "y",
            "nested": {"k": [1, 2]},
        }
        with pytest.raises(ValueError, match="冻结"):
            with ss.rollback_ctx() as (o, log):
                o.prior = None

    def test_decision_log_records_carry_r(self, tmp_path):
        """⑥ 补 r 机制：apply/rollback 的 commit 点壳从 o.validation.reward stamp 进记录
        （(s,a,r,s′) 叙事——累计连事后可重建）；域先置 r 再 append。"""
        ss = _start(tmp_path)
        _apply(ss, reward=0.25)
        lines = (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()
        assert json.loads(lines[0])["r"] == 0.25
        with ss.rollback_ctx() as (o, log):
            o.validation.reward = -0.1
            log.append({"action": "rollback", "to_v": 0})
        lines = (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()
        assert json.loads(lines[1])["r"] == -0.1

    def test_recent_decisions_bounded_to_top_k(self, tmp_path):
        ss = POMDPSession(tmp_path, prefix="t_")
        with ss.start_ctx(max_steps=10):
            pass
        for i in range(1, 8):
            _apply(ss, version=i)
        o = POMDPSession.open(ss.observation_json)._load_observation()
        assert len(o.validation.recent_decisions) == TOP_K_DECISIONS
        assert o.validation.recent_decisions[-1]["v"] == 7 and o.validation.recent_decisions[0]["v"] == 3  # 尾 5 条


# ── 提交锁与键控合并（#225 裁定 3 并行分支，#218 落地） ─────────────────────


class TestCommitLock:
    def test_lock_is_reentrant_in_process(self, tmp_path):
        """进程内可重入：域 board 写与壳投影写同锁嵌套（同目录注册表去重）。"""
        ss = _start(tmp_path)
        with ss.commit_lock():
            with ss.commit_lock():
                pass
            assert (ss.dir / ".commit.lock").exists()

    def test_cross_process_lock_mutual_exclusion(self, tmp_path):
        """跨进程 flock 互斥：他进程持锁期间本进程 commit_lock 阻塞。"""
        import subprocess
        import sys
        import time

        ss = _start(tmp_path)
        holder = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import fcntl, sys, time\n"
                    f"fh = open({str(ss.dir / '.commit.lock')!r}, 'a')\n"
                    "fcntl.flock(fh, fcntl.LOCK_EX)\n"
                    "print('held', flush=True)\n"
                    "time.sleep(1.5)\n"
                ),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        t0 = time.monotonic()
        with ss.commit_lock():
            pass
        waited = time.monotonic() - t0
        holder.wait()
        assert waited >= 1.0  # 阻塞至他进程释放（留 0.5s 容差）

    def test_apply_steps_merge_from_disk_under_interleaving(self, tmp_path):
        """键控合并：分支 A 计步后、commit 前有分支 B 完整提交——A 的 exit 从盘上
        事实（B 的 steps）+1 推进，不覆盖回退 B 的步数。"""
        ss = _start(tmp_path)
        ss_a = POMDPSession.open(ss.observation_json)
        ss_b = POMDPSession.open(ss.observation_json)
        with ss_a.apply_ctx("run_a") as (o_a, log_a):
            _apply(ss_b, version=1)  # B 在 A 的 body 内完整提交（steps 0→1）
            o_a.validation.reward = 0.2
            log_a.append({"step": len(log_a) + 1, "action": "run_a", "v": 2})
        o = POMDPSession.open(ss.observation_json)._load_observation()
        assert o.validation.steps == 2  # 盘上 1（B）+ 1（A）——非内存整写覆盖
        assert len(o.validation.recent_decisions) == 2  # 两分支决策日志均在投影尾

    def test_failed_apply_steps_merge_from_disk_under_interleaving(self, tmp_path):
        """失败吃步 × 键控合并：失败路径同样从盘上事实 +1（B 先提交不回退）。"""
        ss = _start(tmp_path)
        ss_a = POMDPSession.open(ss.observation_json)
        ss_b = POMDPSession.open(ss.observation_json)
        with pytest.raises(RuntimeError, match="过激"):
            with ss_a.apply_ctx("run_a") as (o, log):
                _apply(ss_b, version=1)  # B 完整提交（steps 0→1）
                raise RuntimeError("动作过激被拒")
        o = POMDPSession.open(ss.observation_json)._load_observation()
        assert o.validation.steps == 2
        recs = [json.loads(x) for x in (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()]
        assert [r.get("failed") for r in recs] == [None, True]  # B 成功（无旗）+ A 失败条目

    def test_missing_session_dir_fails_loud_instead_of_being_recreated(self, tmp_path):
        """会话目录已不在：报错，而不是被拿锁这一步顺手建回来（建回来等于复活一个残缺的会话）。"""
        import shutil

        ss = _start(tmp_path)
        shutil.rmtree(ss.dir)
        with pytest.raises(FileNotFoundError, match="会话目录不存在"):
            with ss.commit_lock():
                pass
        assert not ss.dir.exists()

    def test_commit_lock_yields_a_renewal_handle(self, tmp_path):
        """commit_lock() yield 续期回柄；嵌套进入拿到的是同一个——看门狗只挂在最外层那次持有上（#268）。"""
        ss = _start(tmp_path)
        with ss.commit_lock() as outer:
            assert callable(outer)
            with ss.commit_lock() as inner:
                assert inner is outer

    def test_lease_expiry_lets_another_process_take_over_and_fails_the_holder(self, tmp_path, monkeypatch):
        """持有分支超过租约没续期（卡死）：看门狗替它放锁，别的进程接管；持有分支退出时报 LockLeaseExpired。

        时序（#287）：等锁的子进程**先起**，import 与 open 做完后在 stdin 闸口待命；持有分支
        拿到锁之后才放行它去等锁——子进程的等待时长 ≈ 租约减去管道与调度的毫秒级延迟，
        解释器启动与 import 的开销不再从租约里扣。"""
        import subprocess
        import sys
        import threading

        import mflowy.driver.session as session_mod
        from mflowy.utils.file import LockLeaseExpired

        monkeypatch.setattr(session_mod, "_COMMIT_LOCK_LEASE_SECONDS", 0.3)
        ss = _start(tmp_path)
        waiter = subprocess.Popen(  # 先起等锁者：启动开销付清后它停在闸口，不占租约
            [sys.executable, "-c", _WAIT_COMMIT_LOCK, ss.observation_json, "gated"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert waiter.stdout is not None and waiter.stdin is not None
            assert waiter.stdout.readline().strip() == "ready"  # 子进程已就位（import / open 已完成）
            acquired, proceed = threading.Event(), threading.Event()
            outcome = {}

            def stuck_branch():
                try:
                    with ss.commit_lock():
                        acquired.set()
                        proceed.wait(10)  # 不续期——一直卡到测试放行
                    outcome["exit"] = "normal"
                except BaseException as exc:  # 把线程内的结果带回主线程断言
                    outcome["exit"] = exc

            thread = threading.Thread(target=stuck_branch)
            thread.start()
            try:
                assert acquired.wait(5)
                waiter.stdin.write("\n")  # 放行：从这一刻起子进程才开始等锁（锁已被持有、租约已在走）
                waiter.stdin.flush()
                assert waiter.stdout.readline().strip() == "waiting"
                out, _ = waiter.communicate(timeout=15)
                assert waiter.returncode == 0, out
                # 持有分支在放行之前不会退出：别的进程能拿到锁，只能是因为租约到期
                assert float(out) >= 0.2, f"别的进程没等到租约到期就拿到了锁（{out.strip()}s）"
            finally:
                proceed.set()
                thread.join(5)
        finally:
            if waiter.poll() is None:
                waiter.kill()
                waiter.wait(5)
        assert isinstance(outcome["exit"], LockLeaseExpired)

    def test_renewal_keeps_a_branch_locked_past_the_original_lease(self, tmp_path, monkeypatch):
        """持有分支持续续期：别的进程等了 1.0s（远超 0.4s 的租约）也拿不到锁；持有分支正常退出。"""
        import subprocess
        import sys
        import threading
        import time

        import mflowy.driver.session as session_mod

        monkeypatch.setattr(session_mod, "_COMMIT_LOCK_LEASE_SECONDS", 0.4)
        ss = _start(tmp_path)
        acquired, stop = threading.Event(), threading.Event()
        outcome = {}

        def renewing_branch():
            try:
                with ss.commit_lock() as renewal:
                    acquired.set()
                    while not stop.wait(0.1):  # 每 0.1s 把 0.4s 的租约续一次
                        renewal(0.4)
                outcome["exit"] = "normal"
            except BaseException as exc:  # 把线程内的结果带回主线程断言
                outcome["exit"] = exc

        thread = threading.Thread(target=renewing_branch)
        thread.start()
        try:
            assert acquired.wait(5)
            waiter = subprocess.Popen(
                [sys.executable, "-c", _WAIT_COMMIT_LOCK, ss.observation_json], stdout=subprocess.PIPE, text=True
            )
            assert waiter.stdout is not None and waiter.stdout.readline().strip() == "waiting"
            time.sleep(1.0)  # 期间持有分支一直在续期
            stop.set()
            out, _ = waiter.communicate(timeout=15)
            assert waiter.returncode == 0, out
        finally:
            stop.set()
            thread.join(5)
        assert float(out) >= 0.8, f"续了期的持有分支在租约到期后仍丢了锁（{out.strip()}s）"
        assert outcome["exit"] == "normal", f"续了期的持有分支不该失败，实际：{outcome['exit']!r}"

    def test_body_exception_is_not_masked_by_lease_expiry(self, tmp_path, monkeypatch):
        """临界区抛了异常、期间租约又过了期：穿出的是原异常，不被 LockLeaseExpired 盖掉；锁照常释放。"""
        import time

        import mflowy.driver.session as session_mod

        monkeypatch.setattr(session_mod, "_COMMIT_LOCK_LEASE_SECONDS", 0.15)
        ss = _start(tmp_path)
        with pytest.raises(ValueError, match="动作失败"):
            with ss.commit_lock():
                time.sleep(0.4)
                raise ValueError("动作失败")
        with ss.commit_lock():
            pass


# ── o_actions 投影钩子（④）与盘上 memo（③） ────────────────────────────────


class TestActionsProjection:
    def test_projector_refreshes_word_list_at_write(self, tmp_path):
        """④ o_actions 词表投影钩子（与 counts_step 谓词同构居所）：纯词清单、写点刷新、
        不带吃步标记（防 π 策略性作弊）；无钩子 = 恒空（两域今日 net-new）。"""
        ss = POMDPSession(tmp_path, prefix="t_", actions_projector=lambda: ["a", "b"])
        with ss.start_ctx(max_steps=3):
            pass
        assert POMDPSession.open(ss.observation_json)._load_observation().actions == ["a", "b"]
        ss2 = POMDPSession.open(ss.observation_json, actions_projector=lambda: ["a", "b", "c"])
        with ss2.apply_ctx("a") as (o, log):
            log.append({"action": "a"})
        assert ss2._load_observation().actions == ["a", "b", "c"]  # 写点刷新

    def test_no_projector_keeps_actions_empty(self, tmp_path):
        ss = _start(tmp_path)
        _apply(ss)
        assert POMDPSession.open(ss.observation_json)._load_observation().actions == []


class TestSessionMemo:
    def test_memo_persists_and_rehydrates(self, tmp_path):
        """③ 盘上 memo：会话路径锚定（会话目录内）、open 随磁盘 o 水化、写穿原子。"""
        ss = _start(tmp_path)
        ss.memo["report"] = {"fp": "abc", "n": 3}
        assert (ss.dir / MEMO_FILE).exists()
        again = POMDPSession.open(ss.observation_json)
        assert dict(again.memo) == {"report": {"fp": "abc", "n": 3}}  # 水化
        again.memo["profile"] = {"x": 1}
        del again.memo["report"]
        fresh = POMDPSession.open(ss.observation_json)
        assert dict(fresh.memo) == {"profile": {"x": 1}}  # 写穿（含删除）

    @pytest.mark.parametrize("payload", ["{not json", "[1, 2]", '"text"'])
    def test_corrupt_memo_fails_loud_with_path(self, tmp_path, payload):
        """memo.json 在盘但不可用（坏 JSON / 顶层非对象）：``CorruptSessionStateError`` 带路径与指引——
        不再是裸 JSONDecodeError，或顶层是列表时后续 ``self._data[key]`` 的 TypeError（#278）。"""
        ss = _start(tmp_path)
        (ss.dir / MEMO_FILE).write_text(payload, encoding="utf-8")
        with pytest.raises(CorruptSessionStateError) as ei:
            POMDPSession.open(ss.observation_json)
        assert str(ss.dir / MEMO_FILE) in str(ei.value) and "删除" in str(ei.value)

    def test_non_utf8_memo_fails_loud(self, tmp_path):
        """非 UTF-8 的 memo.json 同判不可用——UnicodeDecodeError 由读侧门收编，不裸穿（CR #294）。"""
        ss = _start(tmp_path)
        (ss.dir / MEMO_FILE).write_bytes(b"\xff\xfe\x00garbage")
        with pytest.raises(CorruptSessionStateError, match=r"memo\.json"):
            POMDPSession.open(ss.observation_json)


# ── rollback / finish / abandon ────────────────────────────────────────────


class TestRollbackFinishAbandon:
    def test_rollback_appends_record_never_truncates(self, tmp_path):
        ss = _start(tmp_path)
        _apply(ss, version=1)
        _apply(ss, version=2)
        with ss.rollback_ctx() as (o, log):
            target = log[0]
            o.biz = {**o.biz, "v": target["v"]}  # 指针回拨
            log.append({"action": "rollback", "to_v": target["v"]})
        lines = (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3  # 2 apply + 1 rollback——不删行
        assert json.loads(lines[-1])["action"] == "rollback"

    def test_finish_first_pass_marks_terminal(self, tmp_path):
        ss = _start(tmp_path)
        (ss.dir / "plan_v1.yaml").write_text("flow")  # 交付物工件先行（不受门管）
        with ss.finish_ctx() as (o, log):
            o.validation.finished = True
            log.append({"action": "finish"})
        assert POMDPSession.open(ss.observation_json).is_terminal is True

    def test_finish_reentry_readonly_no_double_commit(self, tmp_path):
        ss = _start(tmp_path)
        with ss.finish_ctx() as (o, log):
            o.validation.finished = True
            log.append({"action": "finish"})
        before = (ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8")
        with POMDPSession.open(ss.observation_json).finish_ctx() as (o, log):
            with pytest.raises(RuntimeError, match="只读重入"):
                log.append({"action": "finish"})
            o.validation.reward = 9.9  # 幂等重导出可读——exit 不落盘
        assert (ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8") == before

    def test_finish_on_abandoned_raises(self, tmp_path):
        ss = _start(tmp_path)
        ss.abandon(reason="改卡")
        with pytest.raises(RuntimeError, match="弃局"):
            with ss.finish_ctx():
                pass

    def test_abandon_idempotent_and_terminal_mutual_exclusion(self, tmp_path):
        ss = _start(tmp_path)
        ack = ss.abandon(reason="改卡重开")
        assert ack == {"observation_json": ss.observation_json, "abandoned": True, "reason": "改卡重开", "steps": 0}
        assert ss.abandon(reason="改卡重开") == ack  # 幂等：重复弃 = 同回执 no-op
        assert json.loads((ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8"))["action"] == "abandon"
        assert POMDPSession.open(ss.observation_json).is_terminal is True

        ss2 = _start(tmp_path / "f")
        with ss2.finish_ctx() as (o, log):
            o.validation.finished = True
            log.append({"action": "finish"})
        with pytest.raises(RuntimeError, match="不可弃"):
            ss2.abandon()


# ── observe（③ 计算语义）：更新磁盘 o、零转移边界、终态旗恒盘读 ─────────────


class TestObserveCtx:
    def test_observe_updates_disk_o_zero_transfer(self, tmp_path):
        """③ observe = 对观测业务目标计算内存 o 并更新磁盘 o——「只读」指对真态只读
        （写的是观测派生面：biz 投影/先验更新）；零转移 = 决策日志零追加 + 真态工件不动。"""
        ss = _start(tmp_path)
        _apply(ss)
        with POMDPSession.open(ss.observation_json).observe_ctx() as o:
            o.biz = {**o.biz, "read_time": "投影"}
            o.prior = {"target": "y", "extra": 1}  # ⑧ observe 更新先验 = 观测派生面写盘
        disk = POMDPSession.open(ss.observation_json)._load_observation()
        assert disk.biz["read_time"] == "投影" and disk.prior is not None and disk.prior["extra"] == 1  # 磁盘 o 已更新
        assert (ss.dir / "v0.parquet").read_bytes() == b"df"  # 盘上真态工件逐字节不动
        assert len((ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()) == 1  # 零转移
        assert disk.validation.steps == 1  # 不吃步

    def test_observe_terminal_flags_from_disk(self, tmp_path):
        """③ 终态旗恒盘读：body 内清旗不复活终局（重算不复活终局）；步数同理恒盘读
        （不吃步——只随 apply commit 缝变化）。"""
        ss = _start(tmp_path)
        with ss.finish_ctx() as (o, log):
            o.validation.finished = True
            log.append({"action": "finish"})
        with POMDPSession.open(ss.observation_json).observe_ctx() as o:
            o.validation.finished = False  # 误写/恶意清旗
            o.validation.steps = 99  # 误写步数
        disk = POMDPSession.open(ss.observation_json)._load_observation()
        assert disk.validation.finished is True and disk.validation.steps == 0

    @pytest.mark.parametrize("terminal", ["finish", "abandon"])
    def test_observe_works_on_terminal_sessions(self, tmp_path, terminal):
        """终态会话照常可观测（re-orientation 锚点——观测不是动作，不受终态门管）。"""
        ss = _start(tmp_path)
        if terminal == "finish":
            with ss.finish_ctx() as (o, log):
                o.validation.finished = True
                log.append({"action": "finish"})
        else:
            ss.abandon(reason="改卡")
        with POMDPSession.open(ss.observation_json).observe_ctx() as o:
            assert o.validation.finished or o.validation.abandoned


# ── open 一致性牙齿：撕裂写检测 ────────────────────────────────────────────


class TestRecentDecisionsAssembly:
    """#234 CR 修订收编（#245）：recent_decisions 不落盘、load 时自决策日志尾组装
    ——盘上形态 ≠ 内存形态；原 open 一致性牙齿（投影尾 ≡ 日志尾比对）随组装语义
    消失（比对即组装恒真式）。"""

    def test_disk_excludes_recent_decisions_memory_assembles_log_tail(self, tmp_path):
        ss = _start(tmp_path)
        _apply(ss, version=1)
        _apply(ss, version=2)
        disk = json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8"))
        assert "recent_decisions" not in disk["validation"]  # 写缝排除契约（盘上无此键）
        o = POMDPSession.open(ss.observation_json)._load_observation()
        lines = (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()
        assert o.validation.recent_decisions == [json.loads(x) for x in lines]  # 内存 = 日志尾组装
        assert o.model_dump()["validation"]["recent_decisions"] == o.validation.recent_decisions  # API 面保留

    def test_legacy_disk_residue_tolerated_on_load(self, tmp_path):
        """存量盘上残留 recent_decisions 键（#245 之前写序）：load 宽容丢弃、组装
        日志尾（GC 自然回收，不迁不读语义）。"""
        ss = _start(tmp_path)
        _apply(ss)
        disk = json.loads((ss.dir / OBSERVATION_FILE).read_text(encoding="utf-8"))
        disk["validation"]["recent_decisions"] = [{"stale": True}]
        (ss.dir / OBSERVATION_FILE).write_text(json.dumps(disk, ensure_ascii=False), encoding="utf-8")
        o = POMDPSession.open(ss.observation_json)._load_observation()
        assert {"stale": True} not in o.validation.recent_decisions
        assert o.validation.recent_decisions == [
            json.loads(x) for x in (ss.dir / DECISION_LOG_FILE).read_text(encoding="utf-8").splitlines()
        ]

    def test_log_ahead_of_projection_no_longer_fails_open(self, tmp_path):
        """撕裂窗口（commit 后、投影前崩 = 日志领先）随牙齿消失不再拦截——open
        可用，recent_decisions 自日志尾组装（含多出的记录；steps 以盘上投影为准）。"""
        ss = _start(tmp_path)
        _apply(ss)
        extra = json.dumps({"step": 2, "action": "clean__x", "r": 0.2, "v": 2})
        with open(ss.dir / DECISION_LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(extra + "\n")
        o = POMDPSession.open(ss.observation_json)._load_observation()
        assert len(o.validation.recent_decisions) == 2 and o.validation.recent_decisions[-1] == json.loads(extra)
        assert o.validation.steps == 1  # 盘上投影事实（非日志长度）
