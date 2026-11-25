from __future__ import annotations

import threading
from collections.abc import Callable
from functools import wraps
from pathlib import Path

from mflowy.utils.file import DEFAULT_LEASE_SECONDS, DEFAULT_WAIT_SECONDS, lock_file


def synchronized(lock=None):
    """使用指定锁保护函数，确保同一时刻只有一个线程执行。

    注意：必须带括号调用（``@synchronized()`` / ``@synchronized(lock)``）——
    它是装饰器工厂，裸 ``@synchronized`` 会把函数当 lock 传入，装饰静默失效。
    """
    lock = lock or threading.Lock()

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with lock:
                return func(*args, **kwargs)

        return wrapper

    return decorator


def synchronized_once(lock=None):
    """使用指定锁保护函数，确保同一装饰器实例内只执行一次（双重检查锁）。

    注意：必须带括号调用（``@synchronized_once()``），理由同 ``synchronized``。
    """
    lock = lock or threading.Lock()
    done = False
    result = None

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            nonlocal done, result
            # 快速路径：已执行过，直接返回结果（避免锁竞争）
            if not done:
                with lock:
                    # 双重检查，防止多个线程同时进入锁
                    if not done:
                        result = func(*args, **kwargs)
                        done = True
            return result

        return wrapper

    return decorator


def filesynchronized[**P, R](
    file: Callable[[], str | Path], *, lease: float = DEFAULT_LEASE_SECONDS, wait: float | None = DEFAULT_WAIT_SECONDS
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """``synchronized`` 的文件锁变体：临界区以 ``<file()>.lock`` 跨进程互斥，并带租约。

    CLI 是唯一入口（#243），每次调用一个进程——线程锁防不住同机两个进程的
    「读、改、写」交错。``file`` 是无参可调用、每次调用现求值：传 Path 会在装饰
    那一刻定死路径，测试经替换路径函数隔离就盖不住锁。``lease`` / ``wait`` 语义同
    ``lock_file``：持有超过 ``lease`` 没续期则调用返回之际抛 ``LockLeaseExpired``
    （被装饰的函数自己抛了异常则原异常穿出、带一条 note）；等锁超过 ``wait`` 抛 ``TimeoutError``。
    """
    if not callable(file):
        raise TypeError("filesynchronized 的 file 须为无参可调用（每次调用现求值路径），收到不可调用对象")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with lock_file(file(), lease=lease, wait=wait):
                return func(*args, **kwargs)

        return wrapper

    return decorator
