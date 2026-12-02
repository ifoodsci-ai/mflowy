"""本地文件读写抽象与跨进程文件锁。"""

import errno
import hashlib
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

if sys.platform == "win32":
    import msvcrt

    # msvcrt 争锁报这两种错误码（不是 BlockingIOError）；其余错误码都是永久性的
    _CONTENTION_ERRNOS = frozenset({errno.EACCES, errno.EDEADLOCK})

    def _lock_acquire(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _lock_release(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    # POSIX 争锁只抛 BlockingIOError（EAGAIN / EWOULDBLOCK）；EACCES 之类在 POSIX 上是永久性错误，
    # 当成竞争重试会让 wait=None 的调用方永远空转
    _CONTENTION_ERRNOS: frozenset[int] = frozenset()

    def _lock_acquire(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _lock_release(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


_LOCK_POLL_SECONDS = 0.05  # 等锁轮询间隔：Windows 的 msvcrt 没有无限阻塞的锁，统一走轮询
# 锁层三处签名（lock_path / lock_file / filesynchronized）共用的缺省时长——各写各的字面量，改一处漏两处
DEFAULT_LEASE_SECONDS = 5.0
DEFAULT_WAIT_SECONDS = 5.0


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


def write_atomic(path: str | Path, write: Callable[[Path], object], *, mode: int | None = None) -> None:
    """tmp+rename 原子写引擎：``write`` 收 tmp 路径自行落盘（返回值忽略），写完整体换位到目标。

    tmp+rename 只有这一个实现——要原子地整体替换一个文件就用它（字节、文本、pandas /
    shutil 这类收路径的 writer 都走它），不手写。

    **不走它的落盘形态 = 例外清单（单源在此；AGENTS.md 红线 3 只链接不复述）**——每条都是
    「整体替换一个文件」这个语义不成立的形态；新增直写点须能归进某一条，归不进就是缺陷：

    - 追加写（决策日志）：append-only 事实流，没有「整文件换版」
    - mlflow 工件树直写（含 pickle / 图表）：工件树由 mlflow 自管，run 窗口内一次写定
    - 流式下载、zip 打包、sqlite 重建：分段产出，中途没有可读的「旧版」
    - 目录换位（整树）：走 ``replace_directory``（目标旁暂存 + 三步换位）
    - 定名覆盖的图（``save_figure``）：重绘即覆盖的展示件，不是版本工件
    - 临时目录与 bench 预热数据：用毕即弃，无读者依赖原子性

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


def _remove_tree(path: Path) -> None:
    """删目录或删文件（换位让位件两种形态都可能是）：本就不存在不算错。"""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        _unlink_quietly(path)


@contextmanager
def replace_directory(dest: str | Path, *, prefix: str = ".mflowy_swap_") -> Iterator[tuple[Path, Path]]:
    """目录换位（目录树不走 ``write_atomic``）：在目标旁建暂存根交给调用方，退出时把 body 建出的
    ``staged`` 整树换位到 ``dest``——读侧要么看到旧树、要么看到新树，永无半棵树（两步 rename 之间
    有极短窗口目标位空缺：旧树已让位、新树未就位）。

    yield ``(scratch, staged)``：``staged`` = 将成为 ``dest`` 的目录，body 须建出并填满它；``scratch``
    = 暂存根（``staged`` 的父），zip 本体等中间件落这里，随换位一并清理、不落目标目录。

    - **暂存建在目标旁**（``dest`` 父目录内的临时目录——同文件系统）：系统 tmp 与目标不同盘的
      机器上 rename 抛 EXDEV（跨盘必败，#280），故暂存位置由本函数定，调用方不自带
    - body 抛异常：暂存根连同内容一并清理，``dest`` 分毫未动
    - body 没建出 ``staged``：fail-loud（空换位 = 把目标删了放个空位）
    - ``dest`` 已存在：先挪到 ``.<name>.retired`` 让位，换位完成后删除。上轮中途失败留下的痕迹进入
      换位前即清、重试自愈：目标位空缺而 ``.retired`` 在（让位之后中断）→ 先把旧树放回原位再走
      正常替换，不删旧数据；``.replacing`` 残留 → 清；目标位已有完整树而 ``.retired`` 仍在
      （换位完成后没来得及删）→ 清
    - 目标父目录不存在即建（调用方对「目标根必须已存在」另有契约的，先行校验）
    """
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=prefix, dir=target.parent) as scratch_name:
        scratch, staged = Path(scratch_name), Path(scratch_name) / "staged"
        yield scratch, staged
        if not staged.is_dir():
            raise FileNotFoundError(
                f"换位取消：暂存目录未被建出（{staged}）——body 须建出并填满它；目标分毫未动（{target}）"
            )
        replacing = target.with_name(f".{target.name}.replacing")
        retired = target.with_name(f".{target.name}.retired")
        if target.exists() or target.is_symlink():
            _remove_tree(retired)  # 目标位已有完整树：遗留的让位件可删
        elif retired.exists():
            retired.rename(target)  # 上轮让位之后中断（目标位空缺）：先把旧树放回原位，再走正常替换
        _remove_tree(replacing)
        staged.rename(replacing)  # 同盘 rename（暂存建在目标旁）
        if target.exists() or target.is_symlink():
            target.rename(retired)
        replacing.rename(target)
        _remove_tree(retired)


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


def sha256_bytes(data: bytes) -> str:
    """内存字节的 sha256——与 ``sha256_of`` 同一口径：工件落盘前即知内容地址，整帧序列化与指纹
    这类慢面得以留在提交锁外（锁内只写字节）。"""
    return hashlib.sha256(data).hexdigest()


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


# ── 跨进程文件锁 ────────────────────────────────────────────────────────────


def open_lock(path: str | Path) -> int:
    """打开（必要时创建）锁文件并返回 fd：锁文件 0600、常驻、内容为空，只作 OS 锁的目标。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return os.open(p, os.O_RDWR | os.O_CREAT, 0o600)


def lock_acquire(fd: int, wait: float | None, *, what: str) -> None:
    """轮询获取：最多等 ``wait`` 秒（None = 一直等），超时抛 ``TimeoutError``，文案带 ``what``。

    只有「锁被别人占着」才重试；其它 OS 错误原样抛出——当成竞争空转的话，
    ``wait=None`` 的调用方会永远卡在这里。
    """
    deadline = None if wait is None else time.monotonic() + wait
    while True:
        try:
            _lock_acquire(fd)
            return
        except OSError as exc:
            if not (isinstance(exc, BlockingIOError) or exc.errno in _CONTENTION_ERRNOS):
                raise
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"文件锁等待超时（>{wait:g}s）：{what} 被另一进程持有") from None
            time.sleep(_LOCK_POLL_SECONDS)


def lock_release(fd: int) -> None:
    """释放；本就不持有不算错（租约到期的持有方退出时，锁已被看门狗解开）。"""
    try:
        _lock_release(fd)
    except OSError:
        pass


class RenewalFileLocker(Protocol):
    """``lock_file`` 的续期回柄：把租约重设为从现在起 ``lease`` 秒。

    只重设计时、不重取锁——租约已过期时调用即抛 ``LockLeaseExpired``，不阻塞等锁。
    """

    def __call__(self, lease: float) -> None: ...  # pragma: no cover - 协议面


class LockLeaseExpired(RuntimeError):
    """租约已过期：看门狗已替持有方释放锁，本次临界区的写入可能已与接管者交错。"""


class LockLease:
    """持锁方的租约看门狗：``lease`` 秒内没续期就替持有方解锁。

    整个进程被冻结（SIGSTOP、cgroup freezer）时看门狗也停，那种情况只能靠等待方
    自己的 ``wait`` 超时。看门狗是 daemon 线程、解除时取消——否则 CLI 单发进程会
    被它拖住到租约到期。续期与到期回调共用一把线程锁：到期回调拿到锁后发现代次
    已变（续期过或已解除）就直接返回。``lock_file`` 与会话提交锁共用本类。
    """

    def __init__(self, fd: int, lease: float) -> None:
        self._fd = fd
        self._lease = lease
        self._guard = threading.Lock()
        self._timer: threading.Timer | None = None
        self._generation = 0
        self._armed = False
        self._expired = False

    def arm(self) -> None:
        """开始计时（每次重新 arm 都是一次全新的持有）。"""
        with self._guard:
            self._armed, self._expired = True, False
            self._generation += 1
            self._timer = self._start(self._generation, self._lease)

    def renew(self, lease: float) -> None:
        """续期：租约仍有效就把截止时间重设为从现在起 ``lease`` 秒；已过期或已解除则抛 ``LockLeaseExpired``。

        不阻塞重取——临界区都是「读、改、写」，锁丢过之后只有从头重做才安全。传入值比
        剩余时间短就会缩短租约：需要更短的失效时间（心跳式续期）时才这么做。
        """
        with self._guard:
            if not self._armed or self._expired:
                raise LockLeaseExpired("租约已过期，无法续期——锁可能已被别的进程接管，请从头重做这段临界区")
            if self._timer is not None:
                self._timer.cancel()
            self._generation += 1
            self._timer = self._start(self._generation, lease)

    def disarm(self) -> bool:
        """解除看门狗；返回租约在这次持有期间是否始终有效（False = 中途过期）。"""
        with self._guard:
            self._armed = False
            self._generation += 1
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            return not self._expired

    def _start(self, generation: int, lease: float) -> threading.Timer:
        timer = threading.Timer(lease, self._expire, args=(generation,))
        timer.daemon = True
        timer.start()
        return timer

    def _expire(self, generation: int) -> None:
        with self._guard:
            if not self._armed or generation != self._generation:
                return  # 已续期或已解除
            self._expired = True
            lock_release(self._fd)


@contextmanager
def lock_path(
    path: str | Path, *, lease: float = DEFAULT_LEASE_SECONDS, wait: float | None = DEFAULT_WAIT_SECONDS
) -> Iterator[RenewalFileLocker]:
    """跨进程文件锁，锁文件路径显式给定（锁文件名另有约定的场景用它，如会话提交锁）。

    锁文件是空文件、0600、常驻，只作 OS 锁的目标。

    - ``wait``：等获取的上限（缺省 ``DEFAULT_WAIT_SECONDS`` 秒），超时抛 ``TimeoutError``；None 表示一直等。
    - ``lease``：持有时长上限（缺省 ``DEFAULT_LEASE_SECONDS`` 秒）。``lease`` 秒内没经续期回柄续期，
      看门狗就替持有方放锁，等待方随即可以接管；持有方退出时抛 ``LockLeaseExpired``（临界区
      自己抛了异常则原异常穿出、不被盖掉，只在它身上留一条 note）。
    - 同进程的两个线程各开一个 fd，同样互斥。yield 的是续期回柄。
    """
    lock_file_path = Path(path)
    fd = open_lock(lock_file_path)
    try:
        lock_acquire(fd, wait, what=str(lock_file_path))
    except BaseException:
        os.close(fd)
        raise
    held = LockLease(fd, lease)
    try:
        held.arm()  # 看门狗起不来（线程耗尽）也要放锁、关 fd——否则锁被持有到进程退出
        yield held.renew
    except BaseException as exc:
        intact = held.disarm()
        if not intact and not isinstance(exc, LockLeaseExpired):
            # 原异常照常穿出（不被「租约过期」盖掉），但在它身上留痕——否则持有方
            # 不知道自己的写入可能已与接管者交错
            exc.add_note(f"文件锁 {lock_file_path} 的租约（{lease:g}s）在临界区内已过期：本次写入可能已与接管者交错")
        raise
    else:
        intact = held.disarm()
    finally:
        lock_release(fd)
        os.close(fd)
    if not intact:
        raise LockLeaseExpired(
            f"文件锁 {lock_file_path} 的租约（{lease:g}s）已过期：本次临界区的写入可能已与接管者交错"
        )


@contextmanager
def lock_file(
    file: str | Path, *, lease: float = DEFAULT_LEASE_SECONDS, wait: float | None = DEFAULT_WAIT_SECONDS
) -> Iterator[RenewalFileLocker]:
    """跨进程文件锁：给 ``file`` 加锁，锁文件是它旁边的 ``<file>.lock``。语义见 ``lock_path``。"""
    with lock_path(Path(file).with_name(Path(file).name + ".lock"), lease=lease, wait=wait) as renewal:
        yield renewal
