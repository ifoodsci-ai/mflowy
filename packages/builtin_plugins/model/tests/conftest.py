"""#92 model 域测试内存纪律：用例间把堆还给 OS。

重栈会话用例（xgboost/sklearn/shap/matplotlib/mlflow 全家）单用例瞬时分配大，
glibc 高水位保留 → 进程 RSS 用例间零回落、线性爬升（取证见 #92：make test
单进程 ~19.8GB）。teardown 顺序：先 gc 断循环引用，再 malloc_trim 归还空闲页
（非 glibc 平台优雅降级——纪律不阻塞）。
"""

import ctypes
import gc

import pytest

try:
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:  # musl 等非 glibc：malloc_trim 不存在
    _LIBC = None


@pytest.fixture(autouse=True)
def _return_heap_to_os():
    yield
    gc.collect()
    if _LIBC is not None:
        _LIBC.malloc_trim(0)


# XGB/LGBM/CAT 三族的可卸载重栈（瘦装缺的就是它们）
_TREE_LIBS = frozenset({"xgboost", "lightgbm", "catboost"})


@pytest.fixture
def thin_local(monkeypatch):
    """瘦装 + local 执行模式模拟（#271，不卸库）：执行模式经 env 钉住 local（解析序
    最高位，不受 settings.json 影响）+ provider 单例归还；三族重栈对 ``find_spec`` 探测
    视为缺装（可用性回调只查可发现性、不加载库——其余模块的探测原样放行）。"""
    import importlib.util

    import mflowy.model.job_provider as jp

    real_find_spec = importlib.util.find_spec
    monkeypatch.setenv("MFLOWY_JOB_PROVIDER", "local")
    jp.set_job_provider(None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name in _TREE_LIBS else real_find_spec(name))
    yield
    jp.set_job_provider(None)
