from __future__ import annotations

import threading
from functools import wraps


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
