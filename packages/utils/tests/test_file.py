"""write_bytes_atomic / write_text_atomic / write_atomic 契约：tmp+rename 原子写的机器证明。

不变式：成功=新内容且无垃圾残留；写 tmp 或换位失败=目标分毫未动且不留残片；
并发写者互不截断；编码失败=零文件效果（先编码后落盘）。
"""

import os

import pytest
from mflowy.utils.file import write_bytes_atomic, write_text_atomic


def test_success_writes_content_and_leaves_no_garbage(tmp_path):
    p = tmp_path / "m.json"
    write_bytes_atomic(p, b"v1")
    assert p.read_bytes() == b"v1"
    assert list(tmp_path.iterdir()) == [p]  # tmp 被 rename 吃掉


def test_overwrite_yields_new_whole_version(tmp_path):
    p = tmp_path / "m.json"
    write_bytes_atomic(p, b"v1")
    write_bytes_atomic(p, b"v2-longer")
    assert p.read_bytes() == b"v2-longer"  # 整体替换，无残留拼接


def test_failed_swap_leaves_original_intact_and_no_residue(tmp_path, monkeypatch):
    """换位失败（模拟 rename 报错）：目标分毫未动，且不留 tmp 残片（#268）。"""
    p = tmp_path / "m.bin"
    write_bytes_atomic(p, b"old")

    def refuse(*_):
        raise OSError("EIO")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError):
        write_bytes_atomic(p, b"newdata")
    assert p.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [p]


def test_creates_parent_dirs(tmp_path):
    p = tmp_path / "a" / "b" / "m.json"
    write_text_atomic(p, "x")
    assert p.read_text() == "x"


def test_text_roundtrip_unicode(tmp_path):
    p = tmp_path / "m.yaml"
    write_text_atomic(p, "阈值: ≥0.5")
    assert p.read_text(encoding="utf-8") == "阈值: ≥0.5"


def test_encode_failure_has_zero_file_effect(tmp_path):
    p = tmp_path / "m.json"
    with pytest.raises(UnicodeEncodeError):
        write_text_atomic(p, "\ud800")  # lone surrogate 无法 utf-8 编码
    assert list(tmp_path.iterdir()) == []  # 先编码后落盘：连 tmp 都没出生


def test_concurrent_writers_do_not_truncate_each_other(tmp_path):
    """两个写者同时写同一目标：各写各的 tmp，先到者写到一半时后到者换位，先到者完成后
    落盘的是它的完整内容——不会被共用同一个 tmp 截断（#268）。"""
    import threading

    from mflowy.utils.file import write_atomic

    p = tmp_path / "m.bin"
    half_written, swapped = threading.Event(), threading.Event()

    def slow_writer(tmp):  # 写一半 → 等后到者完成换位 → 追加后半
        tmp.write_bytes(b"AAAA")
        half_written.set()
        assert swapped.wait(5)
        with open(tmp, "ab") as fh:
            fh.write(b"BBBB")

    def fast_writer(tmp):
        tmp.write_bytes(b"CCCCDDDD")

    slow = threading.Thread(target=write_atomic, args=(p, slow_writer))
    slow.start()
    try:
        assert half_written.wait(5)
        write_atomic(p, fast_writer)
    finally:
        swapped.set()
        slow.join(5)
    assert p.read_bytes() == b"AAAABBBB"
    assert list(tmp_path.iterdir()) == [p]


def test_torn_writer_leaves_no_residue(tmp_path):
    """writer 写到一半抛错：目标分毫未动，tmp 残片被清理。"""
    from mflowy.utils.file import write_atomic

    p = tmp_path / "m.bin"
    write_bytes_atomic(p, b"old")

    def torn(tmp):  # 模拟写一半 ENOSPC
        tmp.write_bytes(b"ne")
        raise OSError("ENOSPC")

    with pytest.raises(OSError):
        write_atomic(p, torn)
    assert p.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [p]


def _mode(p):
    import stat

    return stat.S_IMODE(p.stat().st_mode)


def test_mode_sets_permissions_from_birth(tmp_path, monkeypatch):
    """mode=0o600：tmp 文件自诞生就是 0600——writer 落盘时已是目标权限，没有 0644 窗口（#268）。"""
    from mflowy.utils.file import write_atomic

    seen = []

    def writer(tmp):
        seen.append(_mode(tmp))
        tmp.write_text("secret")

    old = os.umask(0o022)
    try:
        write_atomic(tmp_path / "secret", writer, mode=0o600)
    finally:
        os.umask(old)
    assert seen == [0o600]
    assert _mode(tmp_path / "secret") == 0o600


def test_default_permissions_follow_umask(tmp_path, monkeypatch):
    """不传 mode：权限跟随 umask——会话工件等既有调用点的权限不变。"""
    old = os.umask(0o027)
    try:
        write_text_atomic(tmp_path / "artifact.json", "x")
        write_text_atomic(tmp_path / "secret.json", "x", mode=0o600)
    finally:
        os.umask(old)
    assert _mode(tmp_path / "artifact.json") == 0o640
    assert _mode(tmp_path / "secret.json") == 0o600
