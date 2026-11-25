"""全局配置根 settings.json 契约：键值读写单源（跨进程文件锁、原子落盘、保留无关键）。

缝位：``settings.settings_path()``——替换它即可把目标文件和锁文件一起隔离（锁目标
每次调用现求值，#268），与 ``test_auth.py`` 的 ``credentials_path`` 缝同款；真子
进程的用例经 HOME 隔离。
"""

import json
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from mflowy.utils import settings


@pytest.fixture
def settings_file(tmp_path, monkeypatch) -> Path:
    """settings_path 缝：读写与锁文件都落到 tmp。"""
    path = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "settings_path", lambda: path)
    return path


def test_settings_path_fails_loud_on_empty_home(monkeypatch):
    """HOME 被设成空串时 raise——否则 Path.home() 返回 /，配置根静默落到 /.mflowy（#268）。"""
    monkeypatch.setenv("HOME", "")
    with pytest.raises(RuntimeError, match="HOME"):
        settings.settings_path()


def test_read_missing_file_returns_empty(settings_file):
    assert settings.read_settings() == {}
    assert settings.read_key("telemetry") is None


def test_corrupt_file_fails_loud_with_its_path(settings_file):
    """文件在盘但解析不了 → CorruptSettingsError，文案带路径。

    静默当作未配置的失败方向不好：遥测同意会回到默认开启，执行模式会悄悄落回
    local（#268）。"""
    for broken in ("{not json", '["a list"]', "42", "null", ""):
        settings_file.write_text(broken, encoding="utf-8")
        with pytest.raises(settings.CorruptSettingsError) as excinfo:
            settings.read_settings()
        assert str(settings_file) in str(excinfo.value)  # 文案开头的 settings.json 只是文件名——带路径才算


def test_non_object_error_quotes_only_the_head_of_the_file(settings_file):
    """顶层写成了一个大数组：报错只摘开头，不把整个文件内容嵌进文案。"""
    settings_file.write_text(json.dumps(list(range(100_000))), encoding="utf-8")
    with pytest.raises(settings.CorruptSettingsError) as excinfo:
        settings.read_settings()
    assert len(str(excinfo.value)) < 500
    assert "…" in str(excinfo.value)


def test_non_utf8_file_fails_loud(settings_file):
    """非 UTF-8 字节原先漏出裸 UnicodeDecodeError，同样归入损坏。"""
    settings_file.write_bytes(b"\xff\xfe{}")
    with pytest.raises(settings.CorruptSettingsError):
        settings.read_settings()


def test_unreadable_file_fails_loud(tmp_path, monkeypatch):
    """读不了（此处用一个目录占位模拟）同样归入损坏。"""
    placeholder = tmp_path / "settings.json"
    placeholder.mkdir()
    monkeypatch.setattr(settings, "settings_path", lambda: placeholder)
    with pytest.raises(settings.CorruptSettingsError):
        settings.read_settings()


def test_write_key_refuses_to_overwrite_a_corrupt_file(settings_file):
    """在坏文件上写入会把原内容清空——改为拒绝写入，文件分毫未动。"""
    settings_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(settings.CorruptSettingsError):
        settings.write_key("job_provider", "remote")
    assert settings_file.read_text(encoding="utf-8") == "{not json"


def test_reads_are_hot(settings_file):
    """外部改了文件，下一次读即见新值——读操作零缓存（#268）。"""
    assert settings.read_key("telemetry") is None
    settings_file.write_text('{"telemetry": false}', encoding="utf-8")
    assert settings.read_key("telemetry") is False
    settings_file.write_text('{"telemetry": true, "job_provider": "remote"}', encoding="utf-8")
    assert settings.read_key("job_provider") == "remote"


def test_write_key_roundtrip_and_directory_autocreate(tmp_path, monkeypatch):
    path = tmp_path / "new" / "settings.json"  # 目录尚不存在
    monkeypatch.setattr(settings, "settings_path", lambda: path)
    settings.write_key("job_provider", "remote")
    assert json.loads(path.read_text(encoding="utf-8")) == {"job_provider": "remote"}
    assert settings.read_key("job_provider") == "remote"


def test_write_key_preserves_unrelated_keys(settings_file):
    """写单键不丢无关配置键（telemetry 与 job_provider 共居一文件——#243 两消费方）。"""
    settings.write_key("telemetry", True)
    settings.write_key("job_provider", "local")
    assert json.loads(settings_file.read_text(encoding="utf-8")) == {"telemetry": True, "job_provider": "local"}


def test_write_key_leaves_no_temp_residue(settings_file):
    """tmp+rename 原子落盘：成功路径不留 .settings.* 残片。"""
    settings.write_key("k", 1)
    assert list(settings_file.parent.glob(".settings.*")) == []


def test_write_key_keeps_file_owner_only(settings_file):
    """settings.json 权限 0600：里面有遥测同意与执行模式，属用户私有状态（#268）。"""
    settings.write_key("telemetry", False)
    assert stat.S_IMODE(settings_file.stat().st_mode) == 0o600


def test_lock_follows_the_settings_path_seam(tmp_path, monkeypatch):
    """锁目标每次调用经 settings_path() 现求值：换了缝位，锁跟着换到新目标旁边。"""
    for name in ("first", "second"):
        target = tmp_path / name / "settings.json"
        monkeypatch.setattr(settings, "settings_path", lambda target=target: target)
        settings.write_key("k", 1)
        assert target.with_name("settings.json.lock").is_file()
        assert json.loads(target.read_text(encoding="utf-8")) == {"k": 1}


def test_concurrent_processes_do_not_lose_writes(tmp_path):
    """两个真子进程各自把自己的键自增 150 次：终值都是 150。

    CLI 是唯一入口，每次调用一个进程；write_key 是「读整文件 → 改一键 → 整体替换」，
    只有线程锁时两个进程交错会把对方刚写的键悄悄抹掉（#268）。"""
    bump = textwrap.dedent(
        f"""
        import os
        os.environ["HOME"] = {str(tmp_path)!r}
        from mflowy.utils import settings
        key = os.environ["BUMP_KEY"]
        for _ in range(150):
            settings.write_key(key, (settings.read_key(key) or 0) + 1)
        """
    )
    procs = [subprocess.Popen([sys.executable, "-c", bump], env={**os.environ, "BUMP_KEY": key}) for key in ("a", "b")]
    for proc in procs:
        assert proc.wait(120) == 0
    data = json.loads((tmp_path / ".mflowy" / "settings.json").read_text(encoding="utf-8"))
    assert data == {"a": 150, "b": 150}
