"""本地文件读写抽象。"""

import hashlib
import os
import secrets
from collections.abc import Callable
from pathlib import Path


def read_bytes(path: str | Path) -> bytes:
    """读取文件全部内容为 bytes。"""
    return Path(path).read_bytes()


def read_text(path: str | Path, encoding: str = "utf-8") -> str:
    """读取文件全部内容为文本。"""
    return Path(path).read_text(encoding=encoding)


def exists(path: str | Path) -> bool:
    """检查文件是否存在。"""
    return Path(path).exists()


def write_bytes_atomic(path: str | Path, data: bytes, *, mode: int | None = None) -> None:
    """tmp+rename 原子写：读侧要么旧版要么新版，永无半份。

    tmp 是目标同目录的兄弟文件（同文件系统 rename 才原子），名字唯一——并发
    写者各写各的 tmp，互不截断；写 tmp 或换位失败时目标分毫未动，残片被清理。
    """
    write_atomic(path, lambda tmp: tmp.write_bytes(data), mode=mode)


def write_atomic(path: str | Path, write: Callable[[Path], None], *, mode: int | None = None) -> None:
    """tmp+rename 原子写引擎：``write`` 收 tmp 路径自行落盘，写完整体换位到目标。

    tmp+rename 只有这一个实现——要原子地整体替换一个文件就用它（字节、文本、pandas /
    shutil 这类收路径的 writer 都走它），不手写。分段落盘不走它：追加写（决策日志）、
    mlflow 工件树直写、流式下载、zip 打包、sqlite 重建、目录换位。
    ``mode`` 缺省跟随 umask（会话工件等调用点的权限不变）；传 ``0o600`` 给秘密文件——tmp
    自诞生即目标权限，没有 0644 窗口，也不必动进程级的 ``os.umask``。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{secrets.token_hex(4)}.tmp")  # 唯一名：并发写者互不截断
    while tmp.exists():  # 随机名撞车（概率 2^-32）——重抽
        tmp = p.with_name(f".{p.name}.{secrets.token_hex(4)}.tmp")
    try:
        if mode is not None:
            os.close(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode))  # writer 打开既存文件不改权限
        write(tmp)
        os.replace(tmp, p)
    except BaseException:
        _unlink_quietly(tmp)
        raise


def _unlink_quietly(path: Path) -> None:
    """清理 tmp 残片：本就不存在不算错（失败发生在 tmp 出生之前）。"""
    try:
        path.unlink()
    except OSError:
        pass


def write_text_atomic(path: str | Path, text: str, encoding: str = "utf-8", *, mode: int | None = None) -> None:
    """文本门面：先编码后落盘——编码失败发生在任何文件效果之前（不留空 tmp 垃圾）。"""
    write_bytes_atomic(path, text.encode(encoding), mode=mode)


def sha256_of(path: str | Path, chunk: int = 8 * 1024 * 1024) -> str:
    """分块流式 sha256（file_hash 工具与指纹 tags 共用）。"""
    hasher = hashlib.sha256()
    with open(Path(path), "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            hasher.update(block)
    return hasher.hexdigest()


def sha256_text(text: str) -> str:
    """文本内容 sha256（yaml 明文输入的指纹面——无文件路径可哈希时的血缘真源）。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint_tags(kind: str, ref: str) -> dict[str, str]:
    """文件指纹 tags：``kind`` = data / modeling_yaml（工具入参边界到达的两种文件）。

    - ``py:target`` 引用哈希 ``:`` 前的文件（代码版本即数据版本）
    - 本地文件不存在（http 等远程引用）静默跳过——指纹只对可核验的本地工件负责
    """
    path = Path(ref.split(":", 1)[0])
    if not path.is_file():
        return {}
    return {f"mflowy.{kind}_sha256": sha256_of(path), f"mflowy.{kind}_file": ref}
