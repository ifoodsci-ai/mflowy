"""lock_file 契约：跨进程文件锁（锁文件 = <目标>.lock，同目录）。

行为只经 ``lock_file`` 这一个公开面断言；互斥用真线程和真子进程验证，时间靠
缩短 ``lease`` / ``wait`` 控制，不 mock 时间。租约语义：拿到锁后 ``lease`` 秒内
没续期，看门狗替持有方解锁，等待方即可接管（#268）。
"""

import subprocess
import sys
import threading
import time

import pytest
from mflowy.utils.file import lock_file


def _wait_for(predicate, timeout=5.0) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    return predicate()


def test_wait_times_out_and_names_the_lock_file(tmp_path):
    """别的持有者不放锁时，等满 wait 抛 TimeoutError，文案带锁文件路径。"""
    target = tmp_path / "settings.json"
    held, release = threading.Event(), threading.Event()

    def holder():
        with lock_file(target):
            held.set()
            release.wait(5)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert held.wait(5)
        with pytest.raises(TimeoutError, match=r"settings\.json\.lock"):
            with lock_file(target, wait=0.2):
                pass
    finally:
        release.set()
        thread.join(5)


def test_lock_file_sits_next_to_its_target_and_stays(tmp_path):
    """锁文件是 <目标>.lock，与目标同目录；父目录按需创建；退出后常驻且内容为空。"""
    target = tmp_path / "new" / "settings.json"
    with lock_file(target):
        assert (tmp_path / "new" / "settings.json.lock").is_file()
    lock = tmp_path / "new" / "settings.json.lock"
    assert lock.is_file()  # 常驻不删
    assert lock.read_bytes() == b""
    if sys.platform != "win32":  # Windows 没有 POSIX 权限位
        assert lock.stat().st_mode & 0o077 == 0, "锁文件只给属主读写（0600），不给 group / other"


def test_mutual_exclusion_across_processes(tmp_path):
    """另一个进程持锁时本进程拿不到；它释放后立刻拿到（真子进程）。"""
    target = tmp_path / "settings.json"
    held_marker = tmp_path / "held"
    script = (
        "import time\n"
        "from mflowy.utils.file import lock_file\n"
        f"with lock_file({str(target)!r}):\n"
        f"    open({str(held_marker)!r}, 'w').close()\n"
        "    time.sleep(0.8)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", script])
    try:
        assert _wait_for(held_marker.exists)
        with pytest.raises(TimeoutError):  # 子进程持锁中
            with lock_file(target, wait=0.15):
                pass
        with lock_file(target, wait=5):  # 子进程释放后拿到
            pass
    finally:
        proc.wait(10)


def test_body_exception_releases_the_lock(tmp_path):
    """临界区抛异常时锁照样释放，下一个等锁者立即拿到。"""
    target = tmp_path / "settings.json"
    with pytest.raises(ValueError, match="boom"):
        with lock_file(target):
            raise ValueError("boom")
    with lock_file(target, wait=0.1):  # 立即可得，不必等满 wait
        pass


def test_wait_none_blocks_until_released(tmp_path):
    """wait=None：一直等到持有方释放，不超时。"""
    target = tmp_path / "settings.json"
    held, release = threading.Event(), threading.Event()

    def holder():
        with lock_file(target):
            held.set()
            release.wait(5)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert held.wait(5)
        waiter_done = threading.Event()

        def waiter():
            with lock_file(target, wait=None):
                waiter_done.set()

        waiter_thread = threading.Thread(target=waiter)
        waiter_thread.start()
        assert not waiter_done.wait(0.3)  # 持有方不放锁：等待方一直等
        release.set()
        assert waiter_done.wait(5)
        waiter_thread.join(5)
    finally:
        release.set()
        thread.join(5)


def test_lease_expiry_lets_a_waiter_take_over_and_fails_the_holder(tmp_path):
    """持有方超过 lease 没续期：看门狗替它放锁，等待方接管；持有方退出临界区时抛 LockLeaseExpired。"""
    from mflowy.utils.file import LockLeaseExpired

    target = tmp_path / "settings.json"
    acquired, proceed = threading.Event(), threading.Event()
    outcome = {}

    def stuck_holder():
        try:
            with lock_file(target, lease=0.3):
                acquired.set()
                proceed.wait(5)  # 不续期——一直卡到测试放行
            outcome["exit"] = "normal"
        except BaseException as exc:  # 把线程内的结果带回主线程断言
            outcome["exit"] = exc

    thread = threading.Thread(target=stuck_holder)
    thread.start()
    waited = -1.0
    try:
        assert acquired.wait(5)
        started = time.monotonic()
        with lock_file(target, wait=5):  # 只有租约到期才可能拿到：持有方在放行之前不会退出
            waited = time.monotonic() - started
    finally:
        proceed.set()
        thread.join(5)
    assert waited >= 0.2, f"等待方没等到租约到期就拿到了锁（{waited:.2f}s）"
    assert isinstance(outcome["exit"], LockLeaseExpired)


def test_leaves_no_watchdog_thread_behind(tmp_path):
    """退出临界区后看门狗线程被取消——否则 CLI 单发进程会被它拖住到租约到期。"""
    target = tmp_path / "settings.json"
    before = threading.active_count()
    with lock_file(target, lease=30):
        pass
    assert _wait_for(lambda: threading.active_count() == before)


def test_renewal_keeps_the_lock_past_the_original_lease(tmp_path):
    """持有方持续续期：等待方等了 0.8s（远超 0.5s 的租约）也拿不到，持有方正常退出。"""
    target = tmp_path / "settings.json"
    acquired, proceed = threading.Event(), threading.Event()
    outcome = {}

    def renewing_holder():
        try:
            with lock_file(target, lease=0.5) as renewal:
                acquired.set()
                while not proceed.wait(0.1):  # 每 0.1s 把 0.5s 的租约续一次
                    renewal(0.5)
            outcome["exit"] = "normal"
        except BaseException as exc:  # 把线程内的结果带回主线程断言
            outcome["exit"] = exc

    thread = threading.Thread(target=renewing_holder)
    thread.start()
    try:
        assert acquired.wait(5)
        with pytest.raises(TimeoutError):  # 持有方在续期：等满 wait 也拿不到
            with lock_file(target, wait=0.8):
                pass
    finally:
        proceed.set()
        thread.join(5)
    assert outcome["exit"] == "normal", f"续了期的持有方不该失败，实际：{outcome['exit']!r}"


def test_renewal_after_expiry_fails_loud_instead_of_blocking(tmp_path):
    """租约已过期后续期不阻塞重取，续期调用本身直接抛 LockLeaseExpired——锁丢过只能从头重做。"""
    from mflowy.utils.file import LockLeaseExpired

    target = tmp_path / "settings.json"
    with pytest.raises(LockLeaseExpired):  # 退出临界区：租约已过期，同样报错
        with lock_file(target, lease=0.15) as renewal:
            time.sleep(0.4)
            with pytest.raises(LockLeaseExpired, match="无法续期"):  # 续期调用抛错，而不是阻塞等锁
                renewal(1.0)


def test_renewal_resets_the_lease_to_the_given_value(tmp_path):
    """续期把租约重设为「从现在起 lease 秒」：传入值比剩余时间短，租约就缩短。

    持有方以 5s 租约拿锁、随即续成 0.2s：等待方（wait=3s）必须拿得到——租约没被缩短的
    话它要等到 5s 之后，等满 3s 就超时。3s 对 0.2s 的余量很大，不依赖精确计时。"""
    from mflowy.utils.file import LockLeaseExpired

    target = tmp_path / "settings.json"
    acquired, proceed = threading.Event(), threading.Event()
    outcome = {}

    def shortened_holder():
        try:
            with lock_file(target, lease=5.0) as renewal:
                acquired.set()
                renewal(0.2)
                proceed.wait(5)  # 不再续期：等看门狗到期放锁
            outcome["exit"] = "normal"
        except BaseException as exc:  # 把线程内的结果带回主线程断言
            outcome["exit"] = exc

    thread = threading.Thread(target=shortened_holder)
    thread.start()
    try:
        assert acquired.wait(5)
        with lock_file(target, wait=3.0):
            pass
    finally:
        proceed.set()
        thread.join(5)
    assert isinstance(outcome["exit"], LockLeaseExpired), f"租约缩短后到期的持有方应失败，实际：{outcome['exit']!r}"


def test_lease_expiry_under_an_inflight_exception_leaves_a_note(tmp_path):
    """临界区抛了异常、租约又中途过期：原异常照常穿出（不被 LockLeaseExpired 盖掉），
    但在它身上留一条 note——否则持有方不知道自己的写入可能已与接管者交错（红线 1）。"""
    target = tmp_path / "settings.json"
    with pytest.raises(ValueError, match="boom") as excinfo:
        with lock_file(target, lease=0.15):
            time.sleep(0.4)  # 不续期：租约在临界区内到期
            raise ValueError("boom")
    assert any("租约" in note for note in getattr(excinfo.value, "__notes__", [])), "租约过期没有在原异常上留痕"

    with pytest.raises(ValueError, match="boom") as excinfo:  # 对照：租约没过期就不留痕
        with lock_file(target):
            raise ValueError("boom")
    assert not getattr(excinfo.value, "__notes__", None)


def test_lock_is_released_when_the_watchdog_cannot_start(tmp_path, monkeypatch):
    """看门狗起不来（线程耗尽）：报错之余也要放锁、关 fd——否则锁被持有到进程退出，别的进程全部超时。"""
    import mflowy.utils.file as file_mod

    target = tmp_path / "settings.json"

    def cannot_start(self):
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as scoped:
        scoped.setattr(file_mod.LockLease, "arm", cannot_start)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            with lock_file(target):
                pass
    with lock_file(target, wait=0.5):  # 锁没有泄漏：换回真看门狗后立刻拿得到
        pass


def test_lock_path_takes_the_lock_file_explicitly(tmp_path):
    """lock_path 直接给定锁文件路径：锁文件名另有约定的场景用它——会话提交锁的 ``.commit.lock``
    是盘上约定（新旧版本并行操作同一会话靠它互斥），不是任何目标的 ``<目标>.lock``。"""
    from mflowy.utils.file import lock_path

    custom = tmp_path / "session" / ".commit.lock"
    with lock_path(custom, wait=0.2) as renewal:
        assert custom.is_file()
        assert list(custom.parent.iterdir()) == [custom]  # 不会冒出 .commit.lock.lock
        assert callable(renewal)


def test_permanent_lock_error_is_not_mistaken_for_contention(tmp_path, monkeypatch):
    """获取锁时遇到非竞争性的 OS 错误（如文件系统不支持锁）立即抛出。

    把它当成「被占用」而空转的话，wait=None 的会话提交锁会永远卡在这里。"""
    import errno

    import mflowy.utils.file as file_mod

    def unsupported(fd):
        raise OSError(errno.ENOLCK, "锁不被支持")

    monkeypatch.setattr(file_mod, "_lock_acquire", unsupported)
    with pytest.raises(OSError, match="锁不被支持"):
        with lock_file(tmp_path / "settings.json", wait=0.3):
            pass
