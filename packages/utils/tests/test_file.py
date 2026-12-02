"""write_bytes_atomic / write_text_atomic / write_atomic / replace_directory 契约：
tmp+rename 原子写（单文件）与目录换位（整树）的机器证明。

不变式：成功=新内容且无垃圾残留；写 tmp 或换位失败=目标分毫未动且不留残片；
并发写者互不截断；编码失败=零文件效果（先编码后落盘）。
"""

import os

import pytest
from mflowy.utils.file import replace_directory, write_bytes_atomic, write_text_atomic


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


# ── replace_directory：目录换位（红线 3 例外清单之一——目录树不走 write_atomic，#280）──
# 不变式：暂存建在目标旁（同盘——rename 不跨 EXDEV）；成功 = 整树替换且无残片；body 失败 = 目标
# 分毫未动、暂存根一并清理；上轮残留的 .replacing / .retired 进入时即清（重试自愈）。


def _fill(d, files: dict[str, bytes]) -> None:
    d.mkdir(parents=True)
    for name, content in files.items():
        p = d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)


def test_replace_directory_first_landing(tmp_path):
    """首次落位：body 建出的暂存目录整体换到目标位，暂存根随退出清理。"""
    dest = tmp_path / "jobs" / "job-1"
    with replace_directory(dest) as (scratch, staged):
        assert scratch.parent == dest.parent  # 暂存建在目标旁（同盘——rename 不跨 EXDEV）
        _fill(staged, {"mlflow.db": b"db", ".mlruns/a.parquet": b"x"})
    assert (dest / "mlflow.db").read_bytes() == b"db" and (dest / ".mlruns/a.parquet").exists()
    assert [p.name for p in dest.parent.iterdir()] == ["job-1"]  # 无暂存根残留


def test_replace_directory_swaps_whole_tree_not_merge(tmp_path):
    """目标已存在：整体替换（旧树不残留），旧目录经 .retired 让位后删除。"""
    dest = tmp_path / "job-1"
    _fill(dest, {"v.txt": b"old", "only-old.txt": b"o"})
    with replace_directory(dest) as (scratch, staged):
        _fill(staged, {"v.txt": b"new"})
    assert sorted(p.name for p in dest.iterdir()) == ["v.txt"] and (dest / "v.txt").read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["job-1"]  # .replacing / .retired 均已清


def test_replace_directory_body_failure_leaves_target_untouched(tmp_path):
    dest = tmp_path / "job-1"
    _fill(dest, {"v.txt": b"old"})
    with pytest.raises(RuntimeError, match="下载失败"):
        with replace_directory(dest) as (scratch, staged):
            (scratch / "job-1.zip").write_bytes(b"partial")  # zip 本体落暂存根（不落目标目录）
            _fill(staged, {"v.txt": b"half"})
            raise RuntimeError("下载失败")
    assert (dest / "v.txt").read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["job-1"]  # 暂存根（含 zip 与半成品）一并清理


def test_replace_directory_requires_staged_built(tmp_path):
    """body 没建出暂存目录即退出：fail-loud，目标分毫未动（空换位 = 把目标删了放个空位）。"""
    dest = tmp_path / "job-1"
    _fill(dest, {"v.txt": b"old"})
    with pytest.raises(FileNotFoundError, match="暂存目录"):
        with replace_directory(dest):
            pass
    assert (dest / "v.txt").read_bytes() == b"old" and [p.name for p in tmp_path.iterdir()] == ["job-1"]


def test_replace_directory_cleans_stale_swap_files(tmp_path):
    """上轮换位中途失败留下的 .replacing / .retired：进入时即清，重试自愈（不撞 ENOTEMPTY）。"""
    dest = tmp_path / "job-1"
    _fill(tmp_path / ".job-1.replacing", {"stale": b"1"})
    _fill(tmp_path / ".job-1.retired", {"stale": b"2"})
    with replace_directory(dest) as (scratch, staged):
        _fill(staged, {"v.txt": b"new"})
    assert (dest / "v.txt").read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["job-1"]


def test_replace_directory_creates_missing_parent(tmp_path):
    with replace_directory(tmp_path / "a" / "b" / "job-1") as (scratch, staged):
        _fill(staged, {"x": b"1"})
    assert (tmp_path / "a" / "b" / "job-1" / "x").read_bytes() == b"1"


def test_replace_directory_recovers_after_interrupted_swap(tmp_path):
    """上轮在「让位」之后中断（旧树停在 .retired、目标位空缺，.replacing 是半成品）：本次先把旧树
    放回原位再走正常替换——旧数据不丢，最终落的是新树、无残留。"""
    dest = tmp_path / "job-1"
    _fill(tmp_path / ".job-1.retired", {"v.txt": b"old"})
    _fill(tmp_path / ".job-1.replacing", {"half": b"1"})
    assert not dest.exists()
    with replace_directory(dest) as (scratch, staged):
        _fill(staged, {"v.txt": b"new"})
    assert (dest / "v.txt").read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["job-1"]


def test_replace_directory_cleans_retired_left_after_completed_swap(tmp_path):
    """上轮换位已完成但让位件没来得及删（目标位是新树、.retired 仍在）：本次照常替换，不撞 ENOTEMPTY。"""
    dest = tmp_path / "job-1"
    _fill(dest, {"v.txt": b"prev"})
    _fill(tmp_path / ".job-1.retired", {"v.txt": b"older"})
    with replace_directory(dest) as (scratch, staged):
        _fill(staged, {"v.txt": b"new"})
    assert (dest / "v.txt").read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["job-1"]


def test_sha256_bytes_matches_sha256_of(tmp_path):
    """内存字节的指纹与落盘后 stream 口径一致（版本工件「落盘前即知内容地址」的地基）。"""
    from mflowy.utils.file import sha256_bytes, sha256_of

    payload = b"x" * 10_000_000  # 跨 8MiB 分块边界
    p = tmp_path / "blob.bin"
    p.write_bytes(payload)
    assert sha256_bytes(payload) == sha256_of(p)
