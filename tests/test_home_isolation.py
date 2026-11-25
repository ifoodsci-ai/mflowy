"""测试会话的 HOME 隔离契约（#268）。

真实 ``~/.mflowy`` 下有凭据、settings.json、api.key。用例一旦触达它，结果就依赖
开发机上当时的内容，还会改动它。根 conftest 在任何用例与夹具运行之前把 HOME 指到
一个临时目录，这里钉住这件事。
"""

import os


def test_session_home_is_not_the_developers_home(real_home):
    """会话期的 HOME 不是启动 pytest 时那个真实的 HOME。"""
    assert real_home is not None
    assert os.environ["HOME"] != real_home


def test_unisolated_caller_resolves_under_the_session_home(session_home):
    """没做隔离的用例，用户态路径落在会话 HOME 下，而不是启动 pytest 时那个真实 HOME。"""
    from mflowy.utils import settings

    assert settings.settings_path() == session_home / ".mflowy" / "settings.json"
