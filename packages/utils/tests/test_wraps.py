"""src/utils/wraps.py：synchronized / synchronized_once 装饰器契约（silence 已随 #257 删除）。"""

import threading
import time

from mflowy.utils.wraps import synchronized, synchronized_once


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
