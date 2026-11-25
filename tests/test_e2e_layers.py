"""系统 e2e 设计（#232）测试公共件的契约钉。

公共件住根 ``conftest.py``（四包共用单源）。这些是测试基础设施自己的行为——错了会让
门禁静默失真（平台绑定用例被悄悄跳过却显示全绿、真跑用例写进机器级状态），所以钉住。
marker 语义单源住 ``pyproject [tool.pytest.ini_options]``；分层与落位约定见 AGENTS.md
质量红线 7。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from _load_root_conftest import root_conftest


def _item(nodeid: str, *, platform_bound: bool = False, marker: str | None = None) -> SimpleNamespace:
    """伪收集项：钩子只读三个面——nodeid、所属模块的平台绑定旗标、pytest marker。"""
    module = SimpleNamespace()
    if platform_bound:
        module.E2E_REQUIRES_PLATFORM = True
    return SimpleNamespace(
        nodeid=nodeid,
        module=module,
        get_closest_marker=lambda name: object() if marker == name else None,
    )


def _config() -> SimpleNamespace:
    """伪 pytest config：记录 ``pytest_deselected`` 收到的项（报告面 deselected 计数的来源）。"""
    seen: list[list] = []
    hook = SimpleNamespace(pytest_deselected=lambda items: seen.append(list(items)))
    return SimpleNamespace(hook=hook, seen=seen)


class TestPlatformBoundDeselection:
    """平台绑定命令的 ``e2e`` 真跑缺省 deselect（不是 skipped）；``MFLOWY_E2E_REMOTE=1`` 才选入。"""

    def test_platform_bound_items_deselected_by_default(self, monkeypatch):
        monkeypatch.delenv("MFLOWY_E2E_REMOTE", raising=False)
        local = _item("pkg/tests/test_local.py::t_local")
        bound = _item("pkg/tests/test_remote.py::t_bound", platform_bound=True, marker="e2e")
        config = _config()
        items = [local, bound]

        deselected = root_conftest().deselect_platform_bound(config, items)

        assert items == [local]
        assert deselected == [bound]
        assert config.seen == [[bound]]  # 经 pytest 的 deselect 报告面——显示 deselected，不是 skipped

    def test_remote_flag_selects_platform_bound_items(self, monkeypatch):
        monkeypatch.setenv("MFLOWY_E2E_REMOTE", "1")
        bound = _item("pkg/tests/test_remote.py::t_bound", platform_bound=True, marker="e2e")
        config = _config()
        items = [bound]

        assert root_conftest().deselect_platform_bound(config, items) == []

        assert items == [bound]
        assert config.seen == []  # 选入后不假报 deselect

    @pytest.mark.parametrize("value", ["0", "true", "yes"])
    def test_only_exact_flag_selects(self, monkeypatch, value):
        monkeypatch.setenv("MFLOWY_E2E_REMOTE", value)
        bound = _item("pkg/tests/test_remote.py::t_bound", platform_bound=True, marker="e2e")
        items = [bound]

        assert root_conftest().deselect_platform_bound(_config(), items) == [bound]

        assert items == []

    def test_only_real_run_items_deselected_in_bound_module(self, monkeypatch):
        """平台绑定模块里的 ``e2e_mock`` 用例不波及——只有带 ``e2e`` 标记的真跑用例缺省 deselect。"""
        monkeypatch.delenv("MFLOWY_E2E_REMOTE", raising=False)
        real_run = _item("pkg/tests/test_remote.py::test_login_real", platform_bound=True, marker="e2e")
        mocked = _item("pkg/tests/test_remote.py::test_login_mock", platform_bound=True, marker="e2e_mock")
        items = [real_run, mocked]

        assert root_conftest().deselect_platform_bound(_config(), items) == [real_run]

        assert items == [mocked]

    def test_pytest_hook_is_wired_to_deselect(self, monkeypatch):
        """接线钉：pytest 认的钩子名是 ``pytest_collection_modifyitems``——删掉它的委托，
        上面的纯函数钉照样绿，只有这里会红。"""
        monkeypatch.delenv("MFLOWY_E2E_REMOTE", raising=False)
        bound = _item("pkg/tests/test_remote.py::t_bound", platform_bound=True, marker="e2e")
        config = _config()
        items = [bound]

        root_conftest().pytest_collection_modifyitems(config, items)

        assert items == []
        assert config.seen == [[bound]]
