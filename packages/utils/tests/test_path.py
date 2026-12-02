"""task_dir 并发隔离测试 — 入口（CLI runner / 直接 import 宿主）并发分发场景下互不污染。"""

import asyncio
from pathlib import Path

import pytest
from mflowy.utils.path import set_task_dir, task_dir


def test_task_dir_concurrent_isolation():
    """两个并发 async 任务交错 set/read，各读各的（模块级全局会交叉污染）。"""

    async def worker(dataset: Path) -> Path:
        set_task_dir(dataset / "f.csv")
        await asyncio.sleep(0.01)  # 让出事件循环，制造交错窗口
        return task_dir()

    async def scenario() -> list[Path]:
        return list(await asyncio.gather(worker(Path("/d/a")), worker(Path("/d/b"))))

    assert sorted(asyncio.run(scenario())) == [Path("/d/a"), Path("/d/b")]


def test_task_dir_to_thread_propagation():
    """asyncio.to_thread 传播 context 副本 — 工具层 _run 线程内 set 全链路可读。"""
    from mflowy.utils.path import _TaskDir

    _TaskDir.set(None)  # 隔离同进程其他测试在主 context 的残留

    def _thread_read() -> Path:
        set_task_dir("/d/x/f.csv")  # 模拟 _run：线程内锚定
        return task_dir()

    assert asyncio.run(asyncio.to_thread(_thread_read)) == Path("/d/x")
    with pytest.raises(ValueError):
        task_dir()  # 线程 context 副本随线程结束丢弃，不泄漏到调用方


def test_mflowy_home_is_dot_mflowy_under_home(tmp_path, monkeypatch):
    """mflowy_home() = HOME 下的 .mflowy（凭据、settings.json、api.key 的落点根）。"""
    from mflowy.utils.path import mflowy_home

    monkeypatch.setenv("HOME", str(tmp_path))
    assert mflowy_home() == tmp_path / ".mflowy"


def test_mflowy_home_fails_loud_on_empty_home(monkeypatch):
    """HOME 设成空串时 fail-loud：此时 Path.home() 不报错而返回 /（CPython 3.12 实测），
    状态会静默落到根目录。"""
    from mflowy.utils.path import mflowy_home

    monkeypatch.setenv("HOME", "")
    with pytest.raises(RuntimeError, match="HOME"):
        mflowy_home()


def test_mflowy_workspace_is_the_working_directory(tmp_path, monkeypatch):
    """mflowy_workspace() = 当前工作目录（CLI 的执行路径）——task_dir 推不出时的兜底。"""
    from mflowy.utils.path import mflowy_workspace

    monkeypatch.chdir(tmp_path)
    assert mflowy_workspace() == tmp_path.resolve()


def test_task_anchor_unbound_falls_back_to_workspace(tmp_path, monkeypatch):
    """未绑定 task_dir（直接 import 且没走路由）时会话锚落到工作目录，不再是 ~/.mflowy。

    显式置空 ContextVar 模拟未绑定——套件内其他用例可能遗留绑定，真实未设态不可依赖。"""
    from mflowy.utils.path import _TaskDir, task_anchor

    token = _TaskDir.set(None)
    try:
        monkeypatch.chdir(tmp_path)
        assert task_anchor() == tmp_path.resolve()
    finally:
        _TaskDir.reset(token)


def test_task_artifact_dir_joins_anchor_with_name(tmp_path, monkeypatch):
    """任务工件目录单源（#294 全局收敛）：``<任务锚>/<name>``——未绑定落工作目录，绑定后跟 task_dir。

    锚下的一切工件目录（会话根 / 默认追踪库 / 实验工件根 / CatBoost、lightning 日志）只经此派生。"""
    from mflowy.utils.path import _TaskDir, reset_task_dir, task_artifact_dir

    token = _TaskDir.set(None)
    try:
        monkeypatch.chdir(tmp_path)
        assert task_artifact_dir("mlflow.db") == tmp_path.resolve() / "mlflow.db"
    finally:
        _TaskDir.reset(token)
    token = set_task_dir(tmp_path / "data" / "anchor.csv")
    try:
        assert task_artifact_dir("catboost_info") == (tmp_path / "data").resolve() / "catboost_info"
    finally:
        reset_task_dir(token)


def test_missing_under_task_dir_message_has_no_echo_prefix(tmp_path):
    """#288：异常文案只描述事实——``Error:`` 前缀归 runner 回显单源（文案自带前缀 = CLI 双前缀）。"""
    from mflowy.utils.path import ensure_relative_path_under_task_dir, reset_task_dir

    token = set_task_dir(tmp_path / "anchor.csv")
    try:
        with pytest.raises(FileNotFoundError) as ei:
            ensure_relative_path_under_task_dir("nope.parquet")
    finally:
        reset_task_dir(token)
    assert str(ei.value) == f"FileNotExisted: {tmp_path / 'nope.parquet'}"
