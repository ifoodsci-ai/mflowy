"""mflowy.utils.wraps：synchronized / synchronized_once / filesynchronized 装饰器契约。"""

import threading
import time
from pathlib import Path

import pytest
from mflowy.utils.file import lock_file
from mflowy.utils.wraps import filesynchronized, synchronized, synchronized_once


def test_synchronized_mutual_exclusion():
    """并发调用下函数体不交错（互斥串行）。"""
    active = 0
    peak = 0
    lock = threading.Lock()

    @synchronized(lock)
    def worker():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        time.sleep(0.02)
        active -= 1

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 1, f"同一时刻 {peak} 个线程在函数体内，应互斥"


def test_synchronized_returns_result_and_reuses_lock():
    """锁由调用方注入（同一把锁可跨函数共享）；返回值正常透传。"""
    lock = threading.Lock()

    @synchronized(lock)
    def add(a, b):
        return a + b

    assert add(1, 2) == 3
    assert add(10, 20) == 30


def test_synchronized_once_runs_exactly_once_and_caches_result():
    """进程生命周期内只执行一次；后续调用直接返回首次结果（快速路径）。"""
    calls = []

    @synchronized_once()
    def once(x):
        calls.append(x)
        return x * 10

    assert once(1) == 10
    assert once(2) == 10  # 不重新执行，返回缓存结果
    assert once(999) == 10
    assert calls == [1]


def test_synchronized_once_concurrent_single_execution():
    """并发首调只执行一次（双重检查锁）。"""
    calls = []

    @synchronized_once()
    def once():
        calls.append(threading.get_ident())
        time.sleep(0.05)
        return "v"

    results: list = []
    threads = [threading.Thread(target=lambda: results.append(once())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(calls) == 1, f"执行了 {len(calls)} 次，应恰好 1 次"
    assert results == ["v"] * 8


# ── filesynchronized：synchronized 的文件锁变体（#268）─────────────────────


def test_filesynchronized_mutual_exclusion(tmp_path):
    """并发调用下函数体不交错——互斥靠目标旁边的锁文件，不是线程锁。"""
    active, peak = 0, 0

    @filesynchronized(file=lambda: tmp_path / "counter.json")
    def worker():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        time.sleep(0.02)
        active -= 1

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 1, f"同一时刻 {peak} 个线程在函数体内，应互斥"


def test_filesynchronized_resolves_the_target_on_every_call(tmp_path):
    """file 是无参可调用，每次调用现求值——换目标后锁跟着换到新目标旁边。"""
    target: Path = tmp_path / "a.json"  # 标注类型：闭包变量之后被重新赋值时，pyright 的推断会成环

    @filesynchronized(file=lambda: target)
    def touch():
        return "ok"

    assert touch() == "ok"
    target = tmp_path / "b" / "b.json"
    assert touch() == "ok"
    assert (tmp_path / "a.json.lock").is_file()
    assert (tmp_path / "b" / "b.json.lock").is_file()


def test_filesynchronized_rejects_a_plain_path():
    """传 Path 会在装饰那一刻定死路径，测试经替换路径函数隔离就盖不住锁——直接 TypeError。"""
    with pytest.raises(TypeError, match="可调用"):

        @filesynchronized(file=Path("/x/settings.json"))  # type: ignore[reportArgumentType]  # 故意传错类型：钉住"装饰期即 TypeError"
        def guarded():
            pass


def test_filesynchronized_forwards_wait(tmp_path):
    """wait 透传给 lock_file：别的持有者不放锁时，被装饰的调用等满 wait 后抛 TimeoutError。"""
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

        @filesynchronized(file=lambda: target, wait=0.2)
        def guarded():
            pass

        with pytest.raises(TimeoutError):
            guarded()
    finally:
        release.set()
        thread.join(5)
