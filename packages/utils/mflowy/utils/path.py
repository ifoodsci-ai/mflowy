"""任务目录锚定 — contextvars 每调用隔离。

入口（CLI / mflowy-job / 直接 import 宿主）并发分发工具调用时模块级全局会被
交错 set 覆盖；ContextVar 随 asyncio task / 线程隔离（asyncio.to_thread 传播
context 副本）。不变式：driver 目前单线程执行 workflow；未来引入线程池需显式
ctx.run 传递 context。

路由锚定（#95 裁定 B，#243 CLI 单路由）：env 钉住 → 空时按工具声明锚参数
（``@anchor_task_dir`` 元数据）推锚 → 推不出缺省 cwd（runner 布线）。
装饰器只写元数据不包函数——签名/schema 零影响。

锚下工件目录（#294 单源）：会话根、默认追踪库、实验工件根、CatBoost / lightning 日志一律经
``task_artifact_dir(name)`` 派生——缺省落 cwd 的第三方产物也收编到任务锚，不在各处各拼一遍。
"""

import inspect
import os
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

_TaskDir: ContextVar[Path | None] = ContextVar("task_dir", default=None)
_TaskDirPinned: ContextVar[bool] = ContextVar("task_dir_pinned", default=False)


def file_uri_to_local_path(uri: str) -> str:
    """file:// URI 转本地绝对路径，远端 store 保持完整 URI（mlflow 查询工具共用约定）。"""
    from urllib.parse import unquote, urlparse

    parsed = urlparse(uri)
    return str(Path(unquote(parsed.path))) if parsed.scheme == "file" else uri


def rewrite_remote_artifact(value: str, local_root: Path | None) -> str:
    """远程工件路径改写（观察面单参推导 #160 终稿 + 会话 remote 解包 #218 共用）。

    命中 ``REMOTE_TASK_DIR`` 前缀（file:// URI 或裸路径、精确或子路径）→ 替换为
    ``local_root``（zip 契约：mlflow.db 与 ``.mlruns/`` 同根，db 目录即工件根，
    #155）；不匹配或 ``local_root`` 缺席原样透传。"""
    from mflowy.utils.constants import REMOTE_TASK_DIR

    if local_root is None:
        return value
    stripped = file_uri_to_local_path(value)
    if stripped == REMOTE_TASK_DIR:
        return str(local_root)
    if stripped.startswith(REMOTE_TASK_DIR + "/"):
        return str(local_root) + stripped[len(REMOTE_TASK_DIR) :]
    return value


def set_task_dir(task_file: str | Path):
    """设置任务目录；返回 ContextVar token 供调用方恢复（全局态用毕即还）。"""
    return _TaskDir.set(Path(task_file).parent.absolute())


def reset_task_dir(token) -> None:
    """按 token 恢复任务目录绑定（token 由 set_task_dir/pin_task_dir 返回），并无条件
    解除钉住标记——语义是「回到未钉住态」而非逐层还原：pin 之后再 set/reset 会清钉
    （现无此调用序；路由中间件走裸 ``_TaskDir.reset`` 不经此面）。"""
    _TaskDir.reset(token)
    _TaskDirPinned.set(False)


def task_dir() -> Path:
    d = _TaskDir.get()
    if d is None:
        raise ValueError("请使用绝对路径")
    return d


def task_dir_or_none() -> Path | None:
    """未绑定返回 None（入口路由的探测面——task_dir() 的非抛变体）。"""
    return _TaskDir.get()


def mflowy_home() -> Path:
    """mflowy 自己的空间 ``~/.mflowy``（凭据、settings.json、api.key……平台状态跟人走）。

    全仓 ``Path.home() / ".mflowy"`` 的单源；每调用现读（HOME 隔离的测试靠这一点）。
    HOME 设成空串时 fail-loud：此时 ``Path.home()`` 不报错而返回 ``/``（CPython 3.12
    实测），状态会静默落到根目录。
    """
    if os.environ.get("HOME") == "":
        raise RuntimeError("HOME 被设成空串——无法定位 ~/.mflowy；请设置 HOME 或取消该变量")
    return Path.home() / ".mflowy"


def mflowy_workspace() -> Path:
    """当前工作目录（CLI 的执行路径）——全仓 ``Path.cwd()`` 的单源。

    业务工作空间 = 任务目录（task_dir），未绑定时就是这里：它是 ``task_anchor()`` 的
    兜底，业务输出路径（会话、默认追踪库、lightning 日志）未绑定时一律落它，不落
    ``mflowy_home()``。
    """
    return Path.cwd()


def task_anchor() -> Path:
    """当前任务锚（#207 单源链）：task_dir 绑定（宿主入口恒有——钉住/锚参数推导/
    路由缺省）> 工作目录 ``mflowy_workspace()``（直接 import 无绑定时）。取锚本身
    （sessions_gc 缺省扫描面）；锚下的工件目录一律经 ``task_artifact_dir`` 派生。每调用
    现读零缓存（线程级无状态不变量）。会话是业务工件，兜底跟工作目录走，不落
    ``~/.mflowy``（#268）。"""
    return task_dir_or_none() or mflowy_workspace()


def task_artifact_dir(name: str) -> Path:
    """任务工件目录（单源，#294）：``<任务锚>/<name>``。

    锚下的工件目录一律经此派生，不在各处各拼一遍 ``task_anchor() / …``——缺省落 cwd 的
    第三方产物也收编到这里（漏收敛 = 仓库根 / 工作目录污染的成因）：

    - 会话根 ``clean_sessions`` / ``modeling_sessions``、默认追踪库 ``mlflow.db``、实验工件根
      ``.mlruns``（含 mlflow 默认实验——store 构造期的缺省根，否则落 cwd 的 ``./mlruns``）
    - CatBoost ``catboost_info``（否则落 cwd）、Lightning ``lightning_logs``

    未绑定任务目录时锚 = 工作目录（``task_anchor()`` 兜底）；每调用现读零缓存。静态门：
    tests/test_task_artifact_single_source.py。
    """
    return task_anchor() / name


def task_dir_pinned() -> bool:
    """env 钉住态（CLI 显式指定 MFLOWY_TASK_DIR 时 True——推导不可覆盖）。"""
    return _TaskDirPinned.get()


def pin_task_dir(path: str | Path):
    """钉住锚（路由显式指定，如 CLI 的 MFLOWY_TASK_DIR env）：绑定 + 标记不可
    覆盖；返回 token 供恢复。"""
    _TaskDirPinned.set(True)
    return _TaskDir.set(Path(path).absolute())


def _split_py_ref(source: str) -> tuple[str, str | None]:
    """``path:func`` 引用拆分（单源）：尾部为合法 Python 标识符才视为函数名——
    无冒号 / Windows 盘符 / 路径本身含冒号时整串视为路径。"""
    path, sep, target = source.rpartition(":")
    if sep and target.isidentifier():
        return path, target
    return source, None


def anchor_of_source(fp: str) -> str | None:
    """数据引用 → 锚定用本地路径：``path:func`` 剥 func 锚脚本目录；URL 不锚
    （单源——load source 扫描与工具锚参数推导共用）。"""
    if fp.startswith(("http://", "https://")):
        return None  # 无本地目录语义（load__http）
    path, _ = _split_py_ref(fp)
    return path


def anchor_task_dir(arg_name: str):
    """工具锚声明（装饰器，#95 裁定 B）：只写元数据不包函数（签名/schema 零影响），
    入口路由中间件 ``route_task_dir`` 读取并从业务参数推锚。"""

    def deco(fn):
        fn.__task_dir_anchor__ = arg_name
        return fn

    return deco


def _anchor_dir(value) -> Path | None:
    """锚参数值 → 任务目录（父目录）；推不出（缺参/相对路径/URL）返回 None。"""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        return None
    src = anchor_of_source(str(value))
    if src is None:
        return None
    p = Path(src)
    return p.parent.absolute() if p.is_absolute() else None


@contextmanager
def _call_scoped(anchor: str | None, kwargs: dict, default: str | Path):
    """单次调用的 task_dir 绑定：钉住不动；锚推导 > 路由缺省；用毕还原。"""
    if _TaskDirPinned.get():
        yield
        return
    value = _anchor_dir(kwargs.get(anchor)) if anchor else None
    token = _TaskDir.set(value if value is not None else Path(default).absolute())
    try:
        yield
    finally:
        _TaskDir.reset(token)


def route_task_dir(default: str | Path):
    """入口路由中间件（CLI runner 布线，#95 裁定 B）。

    优先级：env 钉住（pin_task_dir）> 工具声明锚参数推导 > 路由缺省
    （CLI=cwd）；绑定作用域限本次调用（token 用毕即还）。
    """

    def deco(fn):
        anchor = getattr(fn, "__task_dir_anchor__", None)
        if inspect.iscoroutinefunction(fn):

            @wraps(fn)
            async def async_wrapper(*args, **kwargs):
                with _call_scoped(anchor, kwargs, default):
                    return await fn(*args, **kwargs)

            return async_wrapper

        @wraps(fn)
        def wrapper(*args, **kwargs):
            with _call_scoped(anchor, kwargs, default):
                return fn(*args, **kwargs)

        return wrapper

    return deco


def resolve_input_path(value: str | Path) -> Path:
    """工具入参路径解析（共享助手）：绝对路径原样；相对路径按 cwd 寻址
    （CLI cwd = 终端执行路径，含容器内 wrapper 调用；#159 §6 通道纪律随
    #243 MCP 通道退役收敛为单语义）。"""
    p = Path(value)
    if p.is_absolute():
        return p
    return mflowy_workspace() / p


def ensure_relative_path_under_task_dir(path: str | Path) -> Path:
    if isinstance(path, str):
        path = Path(path)
    if not path.is_absolute():
        path = task_dir() / path
    if not path.exists():
        # 文案只描述事实：``Error:`` 前缀归 runner 回显单源（文案自带即 CLI 双前缀，#288）
        raise FileNotFoundError(f"FileNotExisted: {path}")
    return path


def ensure_absolute_path[**P](func: Callable[P, tuple[Path, str | None]]) -> Callable[P, tuple[Path, str | None]]:
    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> tuple[Path, str | None]:
        path, target = func(*args, **kwargs)
        path = ensure_relative_path_under_task_dir(path)
        return path, target

    return wrapper


@ensure_absolute_path
def split_path_to_py_with_target(source: str | Path) -> tuple[Path, str | None]:
    """拆分 "path/to/file.py:target" 形式的脚本引用，返回 (路径, 函数名 | None)。

    尾部不是合法 Python 标识符时（无冒号、Windows 盘符、路径本身含冒号）整串视为路径。
    """
    path, target = _split_py_ref(str(source))
    return Path(path), target


def resolve_data_ref(data: str) -> tuple[Path, str]:
    """``path:func`` 引用 → (路径, 绝对引用串)；相对路径经 task_dir 解析。
    只读——锚定副作用退役（#95 裁定 B）：锚由入口路由/工具装饰器决定。"""
    path, func = split_path_to_py_with_target(data)
    ref = path.absolute().as_posix()
    if func:
        ref = f"{ref}:{func}"
    return path, ref
