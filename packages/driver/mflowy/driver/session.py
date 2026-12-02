"""会话基座机制：POMDPSession（会话壳，#89 + #226 基座重构 + #245 倒置泛型）+ SessionStore（存量会话 GC 面）。

driver=机制、域=策略——两种操作面共用一套盘上机制与守卫：

- **Handler 模式（#226 2026-11-19 倒置裁定集，#245）**：``POMDPSession[S, P]``
  参数化构造注入 ``Handler[S, P]``，壳结构性地中介每一次转移——服务面 = 壳
  （``load_or_start``/``observe``/``apply``/``rollback``/``finish``/``abandon``），
  域只填转移/奖励/回滚/结算语义；计步 = ``Handler.actions`` 声明查表
  （counts_step 谓词与 actions_projector 两裸 callable 在此模式退役）；commit 缝 =
  转移返回 → ``log.append``（r 代 stamp——域「先置 reward 再 append」纪律消失）
  → 原子写。
- **legacy ctx 面（过渡保留）**：六个操作上下文（``start_ctx`` 等）由域实体
  （``pomdp.POMDPSessionHandle`` 实现）内部驱动，随 #246/#247 两域搬迁退役。

盘上三件（rules.pkl 随规则引擎退役——#120；存量会话的遗留文件不读不迁，GC
自然回收）：

- ``observation.json``：观测投影（四件，pydantic 封闭模型；Handler 模式 = 域模型
  schema typed 装载），整读改写、原子落盘——最后写；``recent_decisions`` 不落盘
  （load 时自决策日志尾组装——#234 CR 修订收编，#245）
- ``decision.log``：决策日志（JSONL append-only，一行一条 (s,a,r,s′)——⑥ 补 r
  由壳在 commit 点 stamp）——追加即 commit 点；``ra`` 接口无删除面
- ``memo.json``：盘上 memo（③）——会话路径锚定的观测派生缓存，open 随磁盘 o
  一起水化、写穿原子（模块级内存 dict 的无 gc/同进程跨会话共享两缺陷由此解；
  随 #246 data 搬迁内化域侧、壳删 memo 面）

统一写序（构造保证）：工件先行（域、未 commit、孤儿无害）→ 日志追加（commit）→
观测投影最后落盘。失败吃步（#225 裁定 3）：计数动作尝试失败 = 壳提交 steps +
失败决策日志条目后 re-raise（取代 #234「失败恒免费」）；硬崩（非异常）的撕裂
窗口随 ``recent_decisions`` 组装语义失去 open 牙齿（原「投影尾 ≡ 日志尾」比对
即组装恒真式，#234 CR 修订）。
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar

from mflowy.utils.file import RenewalFileLocker, lock_path, write_text_atomic
from pydantic import BaseModel

from .pomdp import (
    TOP_K_DECISIONS,
    Action,
    FinishVerdict,
    Handler,
    Observation,
    ObservationValidation,
    StepResult,
)

OBSERVATION_FILE = "observation.json"
DECISION_LOG_FILE = "decision.log"
MEMO_FILE = "memo.json"
COMMIT_LOCK_FILE = ".commit.lock"
# 会话提交锁的租约。临界区全是本地 I/O（读盘、合并、写盘、追加日志——慢面在锁外），
# 毫秒到秒级；60s 留出两个数量级的余量，只有持有进程真卡死时才会到期，而那正是
# 要让别的分支接管的时候（#268）
_COMMIT_LOCK_LEASE_SECONDS = 60.0


class _SessionLock:
    """会话目录提交锁（#225 裁定 3 并行分支，#218 落地）：跨进程文件锁、进程内可重入
    （域 board 写与壳投影写同锁嵌套——注册表按目录去重）。

    本类只管进程内的策略：注册表与深度计数。拿锁、放锁、租约看门狗全部委派
    ``mflowy.utils.file.lock_path``——锁文件名 ``.commit.lock`` 是盘上约定（新旧版本
    并行操作同一会话靠它互斥），不走 ``<目标>.lock``。本类自身就是上下文管理器：最外层
    ``with`` 进入它的上下文，之后各层共用同一次持有（续期回柄是同一个对象），最外层
    退出时才真正放锁。等待无限（提交不该因为排队而失败），租约时长见
    ``_COMMIT_LOCK_LEASE_SECONDS``。

    提交 + 长等待不持锁（并行度保持），收尾 commit 进锁做键控合并（steps /
    决策日志追加天然可交换）。CLI 单进程单会话为主，注册表访问不加线程锁
    （dict 读写 GIL 下原子；同进程多线程同会话非支持形态）。
    """

    _registry: ClassVar[dict[Path, _SessionLock]] = {}

    def __init__(self, dir_: Path) -> None:
        self._dir = dir_
        self._depth = 0
        self._held: AbstractContextManager[RenewalFileLocker] | None = None
        self._renewal: RenewalFileLocker | None = None

    @classmethod
    def for_dir(cls, dir_: Path) -> _SessionLock:
        key = dir_.resolve()  # 非 absolute：symlink 两拼写不裂成两锁（同进程双 fd 自锁死）
        lock = cls._registry.get(key)
        if lock is None:
            lock = cls(key)
            cls._registry[key] = lock
        return lock

    def __enter__(self) -> RenewalFileLocker:
        """进入一层；最外层进入时拿锁并起看门狗。返回续期回柄（各层拿到的是同一个对象）。"""
        if self._depth == 0:  # 先拿锁后计数：拿锁失败不残留 depth（残留即互斥面静默失效）
            if not self._dir.is_dir():  # 锁层会顺手建父目录——不能把已删除的会话目录建回来
                raise FileNotFoundError(f"会话目录不存在：{self._dir}")
            self._held = lock_path(self._dir / COMMIT_LOCK_FILE, lease=_COMMIT_LOCK_LEASE_SECONDS, wait=None)
            try:
                self._renewal = self._held.__enter__()
            except BaseException:
                self._held = None
                raise
        self._depth += 1
        assert self._renewal is not None  # depth>0 ⇒ 回柄在手（with 语句保证 enter/exit 配对）
        return self._renewal

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """退出一层；最外层退出时放锁。

        在途异常原样交给上下文管理器：原异常照常穿出，不被「租约过期」盖掉。没有异常
        在途而租约中途过期，``lock_path`` 在这里抛 ``LockLeaseExpired``。
        """
        self._depth -= 1
        assert self._depth >= 0  # with 语句保证 exit 与 enter 配对
        if self._depth > 0:
            return
        assert self._held is not None  # depth 归零前必然经历过最外层进入（with 语句保证）
        held, self._held, self._renewal = self._held, None, None
        held.__exit__(exc_type, exc, tb)


def _canonical(prior: Mapping[str, Any] | BaseModel | None) -> str | None:
    """先验快照 canonical 形态：嵌套结构内容比对（顺序无关）——typed P（#245）
    走 model_dump_json，legacy Mapping 走 sort_keys 序列化。"""
    if prior is None:
        return None
    if isinstance(prior, BaseModel):
        return prior.model_dump_json()
    return json.dumps(prior, sort_keys=True, ensure_ascii=False, default=str)


def _action_vocab(handler: Handler[Any, Any]) -> dict[str, Action]:
    """③ 词表去重缝（#226 ③ 单源 + 红线 1）：``Handler.actions`` 声明 → 查表
    字典；撞名 fail-loud 带撞名清单（静默后者覆盖前者 = 缺陷）——apply 查表与
    o.actions 投影（load 组装/写点刷新）共用此缝。"""
    vocab: dict[str, Action] = {}
    dupes: set[str] = set()
    for a in handler.actions:
        if a.name in vocab:
            dupes.add(a.name)
        vocab[a.name] = a
    if dupes:
        raise ValueError(f"Handler.actions 声明撞名（查表歧义）: {sorted(dupes)}")
    return vocab


def gc_report_key(dry_run: bool) -> str:
    """gc 报告键随 dry_run 切换：would_delete（只列）/ deleted（已删）——键名单一来源。"""
    return "would_delete" if dry_run else "deleted"


class SessionStore:
    """会话 GC 面（存量兼容）：manifest.json 随 #89 溶解后仅回收语义仍有消费方
    （CLI `sessions_gc` 工具）——生命周期（终态/弃局/IO）已全部住 POMDPSession。

    不读会话内容——损坏/不可读会话照样入删单；mtime 锚 observation.json
    （#89 新格式），回退 manifest.json（存量）、再回退目录自身 mtime。
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def gc(self, ttl_days: int = 30, dry_run: bool = True) -> dict[str, list]:
        """状态无关回收：按龄清理会话目录（dry_run 只列不删——键随 dry_run 切换）；
        root 内非目录条目不动作（``ignored``）；root 不存在 = 空报告。"""
        entries: list[dict[str, Any]] = []
        ignored: list[str] = []
        if not self.root.is_dir():
            return {gc_report_key(dry_run): entries, "ignored": ignored}
        now = time.time()
        for child in sorted(self.root.iterdir()):
            if not child.is_dir():
                ignored.append(str(child))
                continue
            anchor = next((child / n for n in (OBSERVATION_FILE, "manifest.json") if (child / n).exists()), None)
            mtime = anchor.stat().st_mtime if anchor else child.stat().st_mtime
            age_days = (now - mtime) / 86400
            if age_days < ttl_days:  # TTL 边界：恰满 ttl_days 即过期
                continue
            entries.append(
                {
                    "root": str(self.root),
                    "session_id": child.name,
                    "last_modified": datetime.fromtimestamp(mtime).isoformat(timespec="seconds"),
                    "age_days": round(age_days, 2),
                }
            )
            if not dry_run:
                shutil.rmtree(child)
        return {gc_report_key(dry_run): entries, "ignored": ignored}


class _DecisionLog:
    """决策日志门面：append 写穿（= commit 点）+ 只读历史（无删除面）。

    只读重入态（finish 幂等重入）下 append 即 raise——双 commit 由构造杜绝。
    """

    def __init__(self, path: Path, *, readonly: bool = False):
        self._path = path
        self._readonly = readonly
        self._records: list[dict] = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]

    def append(self, record: Mapping[str, Any]) -> None:
        """写穿：整行单次 write 追加（commit）——异常上下文中已追加的记录保留，
        由 open 一致性牙齿兜底（日志领先投影即 fail-loud）。
        """
        if self._readonly:
            raise RuntimeError("会话已收局：只读重入（幂等重导出），决策日志不可追加")
        line = json.dumps(record, ensure_ascii=False, default=str)
        with open(self._path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        self._records.append(dict(record))

    def tail(self, n: int) -> list[Mapping[str, Any]]:
        return list(self._records[-n:])

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[dict]:
        return iter(self._records)

    def __getitem__(self, i: int) -> dict:
        return self._records[i]


class _RewardStampLog:
    """补 r 门面（#226 ⑥）：commit 点把回合奖励 stamp 进记录（键缺省时）——
    (s,a,r,s′) 叙事在日志层可重建（累计连事后重建自此可能）。

    域须先置 ``o.validation.reward`` 再 append（#234 形状适配已改两域调用序）；
    只读面透传内层（审计读与迭代不受包装影响）。
    """

    def __init__(self, inner: _DecisionLog, o: Observation) -> None:
        self._inner = inner
        self._o = o

    def append(self, record: Mapping[str, Any]) -> None:
        if "r" not in record:
            record = {**record, "r": self._o.validation.reward}
        self._inner.append(record)

    def tail(self, n: int) -> list[Mapping[str, Any]]:
        return self._inner.tail(n)

    def __len__(self) -> int:
        return len(self._inner)

    def __iter__(self) -> Iterator[dict]:
        return iter(self._inner)

    def __getitem__(self, i: int) -> dict:
        return self._inner[i]


class CorruptSessionStateError(RuntimeError):
    """会话状态文件在盘但不可用（坏 JSON / 顶层非对象 / 缺键 / 键形状不对 / 非 UTF-8 / 无权限读，
    或已开局会话的状态文件不在盘上）。

    与「文件缺失 = 空」分开（memo 缺失即空缓存）：不可用说明包升级后形状漂移或被手改过——报错带
    路径与恢复指引（形态参照 ``CorruptSettingsError``），不让续局撞裸 KeyError / JSONDecodeError。
    """


def read_state_object(
    path: Path,
    *,
    what: str,
    hint: str,
    shape: Mapping[str, type] | None = None,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """会话状态文件的读侧门（#278）：JSON 对象 + 顶层键形状；不可用即 ``CorruptSessionStateError``。

    ``shape`` = 必需键 → 期望类型（顶层一跳；嵌套形状归域——board 并入 o.biz 后由 typed 模型
    整体接管）。``allow_missing``：文件不在盘上时回空对象（memo 这类缓存）；否则「不在盘上」同判
    不可用（已开局会话的状态文件丢了，续局无从谈起）。
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if allow_missing:
            return {}
        raise CorruptSessionStateError(f"{what}不在盘上：{path}——{hint}") from None
    except (OSError, ValueError) as exc:  # ValueError 含 UnicodeDecodeError（非 UTF-8）
        raise CorruptSessionStateError(f"{what}在盘但读不了（{exc}）：{path}——{hint}") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:  # 含 JSONDecodeError
        raise CorruptSessionStateError(f"{what}在盘但读不了（{exc}）：{path}——{hint}") from exc
    if not isinstance(data, dict):
        # 只摘开头：顶层写错时可能是整份数组/长串，整个嵌进报错会把 stderr 淹掉（同 read_settings）
        dumped = json.dumps(data, ensure_ascii=False)
        shown = dumped if len(dumped) <= 120 else dumped[:120] + "…"
        raise CorruptSessionStateError(f"{what}顶层不是对象（实际是 {shown}）：{path}——{hint}")
    for key, expected in (shape or {}).items():
        if key not in data:
            raise CorruptSessionStateError(f"{what}缺键 {key!r}：{path}——{hint}")
        if not isinstance(data[key], expected):
            raise CorruptSessionStateError(
                f"{what}的键 {key!r} 形状不对（应为 {expected.__name__}，实际 {type(data[key]).__name__}）：{path}——{hint}"
            )
    return data


class SessionMemo(MutableMapping[str, Any]):
    """盘上 memo（#226 ③）：会话路径锚定的观测派生缓存。

    模块级内存 dict（无 gc、同进程跨会话共享——清洗域 _REPORT_MEMO/_PROFILE_MEMO
    旧形态）由此退役的机制载体：open/load_or_start 随磁盘 o 一起水化、写穿原子
    （tmp+rename，红线 3）；observe 以会话路径寻址即读即得。值域 JSON
    （default=str 宽容序列化——与 decision.log 同尺）。读侧门：在盘但不可用
    ``CorruptSessionStateError`` 带路径（缺文件 = 空缓存，按需重算）。
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._data: dict[str, Any] = read_state_object(
            path, what="会话 memo.json", allow_missing=True, hint="删除该文件即可（memo 是观测派生缓存，删了按需重算）"
        )

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value
        self._flush()

    def __delitem__(self, key: str) -> None:
        del self._data[key]
        self._flush()

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def _flush(self) -> None:
        write_text_atomic(str(self._path), json.dumps(self._data, ensure_ascii=False, indent=1, default=str))


class POMDPSession[S: BaseModel, P: BaseModel]:
    """POMDPSession 会话壳（#89 统一机制 + #226 基座重构 + #245 倒置泛型）：
    所有业务共用，域只填转移语义。

    **Handler 模式（#245，doubles 活参考 = ``tests/test_pomdp_handler.py``）**：
    ``POMDPSession[S, P](root, handler=...)`` 参数化构造（别名携带 typed 观测
    模型——盘上 schema = 域模型 schema）；服务面 = 壳六操作；计步/词表 =
    ``Handler.actions`` 声明查表。**legacy ctx 面（过渡保留）**：裸
    ``POMDPSession(root, ...)`` + ``counts_step``/``actions_projector`` 两裸
    callable（随 #246/#247 两域搬迁退役）；两模互斥 fail-loud。

    新开 = mint id + 建目录 + 空决策日志；开局观测由 ``start_ctx``（legacy）或
    ``load_or_start(prior=..., max_steps=...)``（Handler 模式，``state(prior)``
    推导 S₀）提交。重水化 = ``open(observation_json)``：memo 水化（③）。
    生命周期缝 = ``load_or_start``（#226 ②/#242——给 observation_json 加载、
    不给新建）。

    步数口径（#226 ② 单源）：壳在 apply 的 commit 缝计步——Handler 模式按
    ``Action.counts_step`` 声明查表、legacy 按 ``counts_step(action)`` 谓词；
    预算门 = 计步动作 ∧ steps ≥ max_steps。o_actions 投影（#226 ④）：写点刷新
    纯词清单（不带吃步标记——防 π 策略性作弊）。
    """

    _observation_model: ClassVar[type[Observation[Any, Any]] | None] = None
    """Handler 模式的 typed 装载模型（别名子类在位；裸类 = None → legacy 装 Observation）。"""
    _alias_cache: ClassVar[dict[tuple[type[BaseModel], type[BaseModel]], type[POMDPSession[Any, Any]]]] = {}

    def __class_getitem__(cls, item: Any) -> Any:
        """参数化别名（Handler 模式构造面）：返回携带 typed 观测模型的缓存子类——
        构造/open/load_or_start 三入口共用（S/P 类运行期在位 = 盘上 typed 装载前提）。"""
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError(f"POMDPSession[S, P] 须双类型参数（biz 状态 S + 先验 P）: {item!r}")
        s_type, p_type = item
        for t in (s_type, p_type):
            if not (isinstance(t, type) and issubclass(t, BaseModel)):
                raise TypeError(f"S/P 须为 pydantic BaseModel 子类（盘上 typed 装载）: {t!r}")
        key = (s_type, p_type)
        sub = cls._alias_cache.get(key)
        if sub is None:
            sub = type(f"POMDPSession_{s_type.__name__}_{p_type.__name__}", (cls,), {})
            sub._observation_model = Observation[s_type, p_type]
            cls._alias_cache[key] = sub
        return sub

    @classmethod
    def _validate_mode(
        cls,
        handler: Handler[S, P] | None,
        counts_step: Callable[[str], bool] | None,
        actions_projector: Callable[[], list[str]] | None,
    ) -> None:
        """双模互斥/成对校验（构造/open/load_or_start 三入口一致 fail-loud）。"""
        if handler is not None and (counts_step is not None or actions_projector is not None):
            raise ValueError(
                "handler 与 counts_step/actions_projector 互斥（#245 倒置基座：声明查表计步经 "
                "Handler.actions——两裸 callable 随 #246/#247 两域搬迁退役）"
            )
        typed = cls._observation_model is not None
        if handler is not None and not typed:
            raise ValueError(
                "Handler 模式须经 POMDPSession[S, P] 参数化构造（typed prior/biz 盘上装载）"
                "——裸 POMDPSession(...) 为 legacy ctx 面"
            )
        if handler is None and typed:
            raise ValueError("POMDPSession[S, P] 参数化构造须给 handler（legacy ctx 面走裸 POMDPSession）")

    def __init__(
        self,
        root: Path | str,
        *,
        prefix: str = "",
        counts_step: Callable[[str], bool] | None = None,
        actions_projector: Callable[[], list[str]] | None = None,
        handler: Handler[S, P] | None = None,
    ) -> None:
        self._validate_mode(handler, counts_step, actions_projector)
        self._root = Path(root).absolute()  # 会话目录绝对路径先归一（②）
        self._counts_step = counts_step
        self._actions_projector = actions_projector
        self._handler = handler
        minted = f"{prefix}{uuid.uuid4().hex[:12]}"
        self._root.mkdir(parents=True, exist_ok=True)
        self._dir = self._root / minted
        self._dir.mkdir(exist_ok=False)  # mint 冲突 fail-loud
        self._id = minted
        (self._dir / DECISION_LOG_FILE).write_text("", encoding="utf-8")
        self._memo = SessionMemo(self._dir / MEMO_FILE)

    @classmethod
    def open(
        cls,
        observation_json: Path | str,
        *,
        counts_step: Callable[[str], bool] | None = None,
        actions_projector: Callable[[], list[str]] | None = None,
        handler: Handler[S, P] | None = None,
    ) -> POMDPSession[S, P]:
        """重水化既有会话：锚 = 状态文件本体 observation.json 绝对路径（#242——
        bo study_db 同构；目录锚定已退役）；相对路径/名不符/目录/开局观测缺失
        fail-loud；memo 随磁盘 o 一起水化（③）。Handler 模式 = typed 装载
        （盘上 prior/biz 按域模型校验）。"""
        cls._validate_mode(handler, counts_step, actions_projector)
        p = Path(observation_json)
        if not p.is_absolute():
            raise ValueError(
                f"observation_json 须为状态文件绝对路径（相对路径在 task_dir 锚定后有歧义）: {observation_json}"
            )
        if p.name != OBSERVATION_FILE or p.is_dir():
            hint = (
                f"（旧目录锚请改传 {observation_json}/{OBSERVATION_FILE}）"
                if p.is_dir()
                else "（会话目录 = 其父目录；目录锚定已退役）"
            )
            raise ValueError(
                f"observation_json 须为 {OBSERVATION_FILE} 文件绝对路径（#242 状态文件本体锚定，"
                f"bo study_db 同构）{hint}: {observation_json}"
            )
        ss = cls.__new__(cls)
        ss._dir = p.parent
        ss._root = ss._dir.parent
        if not ss._dir.is_dir():
            raise FileNotFoundError(f"会话不存在: {ss._dir}")
        if not p.exists():
            raise FileNotFoundError(f"会话未开局（缺 observation.json）: {observation_json}")
        ss._counts_step = counts_step
        ss._actions_projector = actions_projector
        ss._handler = handler
        ss._id = ss._dir.name
        ss._memo = SessionMemo(ss._dir / MEMO_FILE)  # 随磁盘 o 一起水化
        ss._load_observation()  # typed 装载校验 + recent_decisions 组装
        return ss

    @classmethod
    def load_or_start(
        cls,
        *,
        observation_json: Path | str | None = None,
        root: Path | str | None = None,
        prefix: str = "",
        counts_step: Callable[[str], bool] | None = None,
        actions_projector: Callable[[], list[str]] | None = None,
        handler: Handler[S, P] | None = None,
        prior: P | None = None,
        max_steps: int | None = None,
    ) -> POMDPSession[S, P]:
        """生命周期缝（#226 ②，服务面 = 壳；#242 正名）：observation_json 给定 =
        加载（状态文件绝对路径、缺失 fail-loud）；缺省 = root+prefix 新建。

        Handler 模式（#245）：新建须给 ``prior + max_steps``（``state(prior)``
        推导 S₀——先验初始化唯一缝）；加载与开局入参同传 = 参数来源冲突
        fail-loud——续局带新认知 = 以旧会话产物 data 路径 + 新 prior 开新局
        （集链语义），不开旧局换卡。

        legacy 模式：加载不吃开局入参——「observation_json + 域尾巴开局入参同传」
        在域缝 fail-loud（具名先验参数只有域知道）。
        """
        if handler is not None:
            cls._validate_mode(handler, counts_step, actions_projector)
            if observation_json is not None:
                if prior is not None or max_steps is not None or root is not None or prefix:
                    raise ValueError(
                        "observation_json + 开局入参（prior/max_steps/root/prefix）同传 = 参数来源冲突"
                        "——续局带新认知 = 旧会话产物 data 路径 + 新 prior 开新局（集链语义）"
                    )
                return cls.open(observation_json, handler=handler)
            if root is None:
                raise ValueError("observation_json 缺省 = 新建会话——须给 root（mint 目录的父）")
            if prior is None or max_steps is None:
                raise ValueError("Handler 模式新建须给 prior + max_steps（state(prior) 推导 S₀、预算门）")
            ss = cls(root, prefix=prefix, handler=handler)
            ss._start(prior, max_steps=max_steps)
            return ss
        if prior is not None or max_steps is not None:
            raise ValueError(
                "prior/max_steps 为 Handler 模式开局入参（state(prior) 推导 S₀）——legacy 面不吃开局入参（域缝自管）"
            )
        if observation_json is not None:
            return cls.open(observation_json, counts_step=counts_step, actions_projector=actions_projector)
        if root is None:
            raise ValueError("observation_json 缺省 = 新建会话——须给 root（mint 目录的父）")
        return cls(root, prefix=prefix, counts_step=counts_step, actions_projector=actions_projector)

    @property
    def id(self) -> str:
        """会话目录名（内部寻址/标签/实验名面）。"""
        return self._id

    @property
    def observation_json(self) -> str:
        """Handle 寻址面（#226 ②/#242 正名）：状态文件绝对路径（会话目录/observation.json
        ——bo study_db 同构的状态文件本体锚）。"""
        return str(self._dir / OBSERVATION_FILE)

    @property
    def dir(self) -> Path:
        return self._dir

    @property
    def memo(self) -> SessionMemo:
        """盘上 memo（③）：观测派生缓存，写穿原子。"""
        return self._memo

    @property
    def is_terminal(self) -> bool:
        o = self._load_observation()
        return o.validation.finished or o.validation.abandoned

    @property
    def observation(self) -> Observation:
        """只读观测视图（preview/终局计算等零副作用读；可变面走操作上下文）。"""
        return self._load_observation()

    @property
    def decision_log(self) -> _DecisionLog:
        """只读决策日志（append 即 raise——读历史用）。"""
        return _DecisionLog(self._dir / DECISION_LOG_FILE, readonly=True)

    # ── Handler 模式六操作（服务面 = 壳，#226 2026-11-19 倒置裁定集）──────────

    def _require_handler(self, op: str) -> Handler[S, P]:
        """Handler 模式操作面守卫：legacy 实例误用 fail-loud 带去处。"""
        if self._handler is None:
            raise RuntimeError(
                f"{op} 为 Handler 模式操作面（#245 倒置基座）——legacy 会话走 ctx 上下文面"
                "（start_ctx/observe_ctx/apply_ctx/rollback_ctx/finish_ctx，随 #246/#247 两域搬迁退役）"
            )
        return self._handler

    def _start(self, prior: P, *, max_steps: int) -> Observation[S, P]:
        """开局 commit（Handler 模式）：``state(prior)`` 推导 S₀（唯一 S 产出口、
        先验初始化唯一缝——无 o 入参，区别于 observe 更新缝）→ 原子写（工件
        先行 = 域侧纪律，state 内物化）。"""
        handler = self._require_handler("load_or_start")
        if (self._dir / OBSERVATION_FILE).exists():
            raise FileExistsError(f"会话已开局: {self._id}")
        biz = handler.state(prior)
        o = self._obs_cls()(prior=prior, biz=biz, validation=ObservationValidation(max_steps=max_steps))
        self._write_observation(o)
        return o

    def _action_spec(self, handler: Handler[S, P], action: str) -> Action:
        """③ 声明查表：未知动作 fail-loud 带候选清单（词表单源 = ``Handler.actions``，
        o.actions 投影同源——均经 ``_action_vocab`` 去重缝）。"""
        declared = _action_vocab(handler)
        spec = declared.get(action)
        if spec is None:
            raise ValueError(f"未知动作 {action!r}——候选: {sorted(declared)}（声明查表，#226 ③）")
        return spec

    def apply(
        self, action: str, params: Mapping[str, Any] | None = None, *args: Any, **kwargs: Any
    ) -> Observation[S, P]:
        """执行动作（服务面 = 壳）：声明查表 → 终态门/预算门 → ``transition`` →
        commit 缝（转移返回 → ``log.append``（r 代 stamp）→ 原子写）。

        失败吃步（#225 裁定 3）：计步动作转移失败 = steps 提交 + 失败决策条目
        （r=None、错误入 note）后 re-raise；免费动作失败与门拒绝（终态/预算/
        冻结牙/stamp 冲突）恒免费零日志。
        """
        handler = self._require_handler("apply")
        spec = self._action_spec(handler, action)
        o = self._gate_mutable()
        if spec.counts_step and o.validation.steps >= o.validation.max_steps:
            raise RuntimeError(f"预算耗尽（max_steps={o.validation.max_steps}）：请 rollback 或 finish")
        prior_before = _canonical(o.prior)
        committed = len(_DecisionLog(self._dir / DECISION_LOG_FILE))
        try:
            result = handler.transition(o, action, params, *args, **kwargs)
        except Exception as exc:
            if spec.counts_step:
                with self.commit_lock():
                    log = _DecisionLog(self._dir / DECISION_LOG_FILE)
                    if len(log) == committed:  # 转移未 commit：失败条目即该尝试的审计面（吃步）
                        disk = self._load_observation()  # 盘上事实推进（转移半改内存态不落盘）
                        disk.validation.steps += 1
                        disk.validation.reward = None
                        log.append(
                            {
                                "action": action,
                                "failed": True,
                                "r": None,
                                "steps": disk.validation.steps,
                                "budget_left": disk.validation.max_steps - disk.validation.steps,
                                "note": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        self._write_observation(disk)
                    # else: 转移内已重入 commit（该次尝试已入账）——不追加第二条失败条目
            raise
        with self.commit_lock():
            self._commit_step(o, action, result, prior_before, counted=spec.counts_step)
        return self._load_observation()

    def _commit_step(
        self,
        o: Observation[S, P],
        action: str,
        result: StepResult[S],
        prior_before: str | None,
        *,
        counted: bool,
    ) -> None:
        """转移 commit 缝（#226 2026-11-19 补充铁律）：转移返回 → ``log.append``
        （r 代 stamp——框架单源，域「先置 reward 再 append」纪律消失）→ 原子写；
        steps 键控合并（盘上事实 + counted——并行分支可交换）。锁内调用。"""
        record = dict(result.record)
        for key, value in (("action", action), ("r", result.reward)):
            if key in record:
                raise ValueError(f"决策日志键 {key!r} 框架代 stamp（#245 r 代 stamp 单源）——StepResult.record 不得携带")
            record[key] = value
        disk_steps = self._load_observation().validation.steps
        self._assert_prior_frozen(o, prior_before)  # 守卫拒绝在 append 前——恒免费零半提交
        o.biz = result.biz
        o.validation.reward = result.reward
        o.validation.steps = disk_steps + (1 if counted else 0)
        _DecisionLog(self._dir / DECISION_LOG_FILE).append(record)
        self._write_observation(o)

    def observe(self, prior: P | None = None, *args: Any, **kwargs: Any) -> Observation[S, P]:
        """观测（服务面 = 壳，⑧ 双缝之二）：``prior`` 给定 = 先验更新缝——
        ``state(prior, o)`` 重推导写观测派生面（③ 零转移边界不破：决策日志零
        追加、不吃步、终态旗/步数恒盘读）；缺省 = 纯读（零写零重推导）——终态
        会话照常可观测（re-orientation 锚点，观测不是动作）。"""
        handler = self._require_handler("observe")
        if prior is None:
            if args or kwargs:
                raise ValueError(
                    "observe 纯读（prior 缺省）不吃域尾巴——args/kwargs 只随先验更新缝走 "
                    "state(prior, o)（参数来源冲突，红线 1：不静默丢弃）"
                )
            return self._load_observation()
        o = self._load_observation()
        o.prior = prior
        o.biz = handler.state(o.prior, o, *args, **kwargs)  # 慢面在锁外（并行度保持）
        with self.commit_lock():
            disk = self._load_observation()  # 锁内重读盘上事实再合并——终态旗/步数不被并行提交覆盖回退
            o.validation.finished = disk.validation.finished
            o.validation.abandoned = disk.validation.abandoned
            o.validation.steps = disk.validation.steps
            self._write_observation(o)
        return self._load_observation()

    def rollback(self, *args: Any, **kwargs: Any) -> Observation[S, P]:
        """回滚（服务面 = 壳）：``Handler.rollback`` 定位/恢复 + rollback 记录
        （不删行；不吃步——回滚非转移预算面）；commit 缝同 apply（r 代 stamp）。"""
        handler = self._require_handler("rollback")
        o = self._gate_mutable()
        prior_before = _canonical(o.prior)
        result = handler.rollback(o, *args, **kwargs)
        with self.commit_lock():
            self._commit_step(o, "rollback", result, prior_before, counted=False)
        return self._load_observation()

    def finish(self, *args: Any, **kwargs: Any) -> FinishVerdict:
        """收局（服务面 = 壳）：``Handler.settle`` 裁事实——拒收（accepted=False
        必附 reason）= verdict 透传、会话保留可续局（零提交）；受收 = finish 记录
        + 终态投影；已收局重入 = settle 结算查询面（只读，零写零追加——幂等重
        导出）；已弃局 raise（改协议重开走新会话）。"""
        handler = self._require_handler("finish")
        o = self._load_observation()
        if o.validation.abandoned:
            raise RuntimeError(f"会话已弃局：改协议重开走新会话（{self._id}）")
        s = handler.settle(o, *args, **kwargs)  # 慢面在锁外（并行度保持）
        if s.accepted and not o.validation.finished:
            with self.commit_lock():
                disk = self._load_observation()  # 锁内重读：并行分支已终态则不重复 commit（键控合并）
                if disk.validation.abandoned:
                    raise RuntimeError(f"会话已弃局：改协议重开走新会话（{self._id}）")
                if not disk.validation.finished:
                    o.validation.finished = True
                    o.validation.steps = disk.validation.steps  # 步数盘读合并（settle 期间的并行提交不回退）
                    _DecisionLog(self._dir / DECISION_LOG_FILE).append({"action": "finish"})
                    self._write_observation(o)
        return FinishVerdict(
            accepted=s.accepted,
            terminal_utility=s.terminal_utility,
            deliverables=s.deliverables,
            decision_log=list(_DecisionLog(self._dir / DECISION_LOG_FILE)),  # 盘上现读（并行分支条目不漏）
            reason=s.reason,
        )

    # ── 六操作上下文（公共 interface）───────────────────────────────────────

    @contextmanager
    def start_ctx(
        self, max_steps: int, *, prior: Mapping[str, Any] | None = None, biz: Mapping[str, Any] | None = None
    ) -> Iterator[Observation]:
        """开局：body 内物化工件（工件先行），exit 提交观测（开局 commit 点）——
        prior/biz 形状域定（typed Prior 随 #235/#236 实体化）。"""
        if (self._dir / OBSERVATION_FILE).exists():
            raise FileExistsError(f"会话已开局: {self._id}")
        o = Observation(prior=prior, biz=biz or {}, validation=ObservationValidation(max_steps=max_steps))
        yield o
        self._write_observation(o)

    @contextmanager
    def observe_ctx(self) -> Iterator[Observation]:
        """观测（#226 ③ 计算语义）：对观测业务目标计算内存 o 并**更新磁盘 o**。

        「只读」指对真态只读（写的是观测派生面：biz 投影/prior 更新⑧/memo）；
        零转移边界维持——决策日志零追加、不吃步、盘上真态工件不动。终态旗恒
        盘读（body 内清旗不复活终局）；不设终态门——终态会话照常可观测
        （续局/re-orientation 锚点，观测不是动作）。
        """
        o = self._load_observation()
        yield o
        disk = self._load_observation()
        o.validation.finished = disk.validation.finished
        o.validation.abandoned = disk.validation.abandoned
        o.validation.steps = disk.validation.steps  # 不吃步：步数恒盘读（只随 apply commit 缝变化）
        self._write_observation(o)

    @contextmanager
    def apply_ctx(self, action: str) -> Iterator[tuple[Observation, _RewardStampLog]]:
        """执行动作：终态门 + 预算门 + 壳单源计步（②——counts_step 谓词，域内手动
        自增退役）；``l.append`` 写穿即 commit（⑥ 补 r：壳从 o.validation.reward
        stamp 进记录）；exit 投影最后。

        失败吃步（#225 裁定 3，取代 #234「失败恒免费」）：计数动作的尝试无论
        成败占一步预算——body 失败时提交 steps + 失败决策日志条目（r=None、错误
        入 note）后 re-raise（否则 max_steps 门界不住 π 的重试环）；免费动作失败
        仍零日志零落盘（确定性拒绝，无重试环风险）。门自身拒绝（终态/预算耗尽）
        发生在计步前——恒免费。失败路径从盘上事实重读推进（body 半改的内存态
        丢弃，先验冻结面不可经失败写盘破例）；body 已 commit（日志已增长）后的
        失败不追加第二条——补齐投影写盘完成该 commit。
        """
        o = self._gate_mutable()
        counted = self._action_counts(action)
        if counted:
            if o.validation.steps >= o.validation.max_steps:
                raise RuntimeError(f"预算耗尽（max_steps={o.validation.max_steps}）：请 rollback 或 finish")
            o.validation.steps += 1  # 单源记账：commit 缝计步（失败同样吃步，#225）
        prior_before = _canonical(o.prior)
        log = _RewardStampLog(_DecisionLog(self._dir / DECISION_LOG_FILE), o)
        committed = len(log)
        try:
            yield o, log
        except Exception as exc:
            if counted:
                with self.commit_lock():
                    if len(log) == committed:  # body 未 commit：失败条目即该尝试的审计面
                        disk = self._load_observation()  # 盘上事实推进（body 半改内存态不落盘）
                        disk.validation.steps += 1
                        disk.validation.reward = None
                        o.validation.reward = None  # 补 r 面同置 None（log 从 o stamp——见 _RewardStampLog）
                        log.append(
                            {
                                "action": action,
                                "failed": True,
                                "steps": disk.validation.steps,
                                "budget_left": disk.validation.max_steps - disk.validation.steps,
                                "note": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        self._write_observation(disk)
                    else:  # commit 后残余窗口：补齐投影完成该 commit（不追加第二条）
                        disk = self._load_observation()
                        o.validation.steps = disk.validation.steps + 1  # 键控合并同则（不覆盖并行分支）
                        self._assert_prior_frozen(o, prior_before)
                        self._write_observation(o)
            raise
        with self.commit_lock():
            # 键控合并（#225 裁定 3）：steps 从盘上事实推进——并行分支间可交换
            # （各 +1），内存计步值只对本尝试负责；biz 持域侧投影（域 board 锁内
            # 重读合并在同锁先行）
            disk_steps = self._load_observation().validation.steps
            o.validation.steps = disk_steps + (1 if counted else 0)
            self._assert_prior_frozen(o, prior_before)
            self._write_observation(o)

    @contextmanager
    def rollback_ctx(self) -> Iterator[tuple[Observation, _RewardStampLog]]:
        """回滚：域在 body 定位目标记录、恢复指针状态、追加 rollback 记录（不删行；
        补 r 同 apply——恢复 ΔΦ 先置再 append）。"""
        o = self._gate_mutable()
        prior_before = _canonical(o.prior)
        yield o, _RewardStampLog(_DecisionLog(self._dir / DECISION_LOG_FILE), o)
        with self.commit_lock():
            self._assert_prior_frozen(o, prior_before)
            self._write_observation(o)

    @contextmanager
    def finish_ctx(self) -> Iterator[tuple[Observation, _DecisionLog]]:
        """收局：abandoned → raise（改协议重开走新会话）；finished → 只读重入
        （``l.append`` 即 raise、exit 不落盘——幂等重导出由构造保证，交付物
        工件写不受门管）；活会话 → body 置 ``o.validation.finished=True``、追加
        finish 记录，exit 投影（拒收路不置 finished，会话保留可续局）。
        """
        o = self._load_observation()
        if o.validation.abandoned:
            raise RuntimeError(f"会话已弃局：改协议重开走新会话（{self._id}）")
        if o.validation.finished:
            yield o, _DecisionLog(self._dir / DECISION_LOG_FILE, readonly=True)
            return  # 幂等重入：零落盘
        log = _DecisionLog(self._dir / DECISION_LOG_FILE)
        yield o, log
        with self.commit_lock():
            self._write_observation(o)

    def abandon(self, reason: str | None = None) -> dict[str, Any]:
        """弃局：日志记录 + 观测置 abandoned。幂等（已弃局重复弃 = no-op 回执）；
        已收局不可弃（二终态互斥）。ack 的 observation_json = 状态文件绝对路径
        （Handle 寻址面，#242）。"""
        o = self._load_observation()
        if o.validation.finished:
            raise RuntimeError(f"会话已终态（收局）：不可弃局（{self._id}）")
        if o.validation.abandoned:
            return {
                "observation_json": self.observation_json,
                "abandoned": True,
                "reason": reason,
                "steps": o.validation.steps,
            }
        with self.commit_lock():
            o.validation.abandoned = True
            _DecisionLog(self._dir / DECISION_LOG_FILE).append({"action": "abandon", "reason": reason})
            self._write_observation(o)
        return {
            "observation_json": self.observation_json,
            "abandoned": True,
            "reason": reason,
            "steps": o.validation.steps,
        }

    # ── 内部件（三个 RWA 原语与门）─────────────────────────────────────────

    @contextmanager
    def commit_lock(self) -> Iterator[RenewalFileLocker]:
        """收尾提交锁（#225 裁定 3，#218 落地）：会话目录 ``.commit.lock`` 文件锁
        ——跨进程互斥、进程内可重入（域 board 重读合并与壳投影写同锁嵌套）。

        yield 续期回柄：持有超过 ``_COMMIT_LOCK_LEASE_SECONDS`` 没续期，看门狗替本
        进程放锁（别的分支随即接管），**最外层**退出之际抛 ``LockLeaseExpired``——
        嵌套层自己退出时只减深度，租约过期之后才进入的嵌套层是无锁执行的，错误留到
        最外层退出才报（嵌套层自己调续期回柄的除外，那会当场抛）；临界区自己抛了
        异常则原异常穿出，不被它盖掉（但带一条 note，CLI 错误输出随 ``Error:`` 回显）。
        提交 + 长等待不持锁（并行分支度保持）；锁内各 commit 面**重读盘上事实再合并**
        （steps / board 条目 / 决策日志追加——分支间可交换）。"""
        lock = _SessionLock.for_dir(self._dir)
        with lock as renewal:  # 原异常穿出 / 无异常时租约过期的 LockLeaseExpired，都在 __exit__ 里交代
            yield renewal

    def _gate_mutable(self) -> Observation:
        """可变打开的终态门：已终态会话动作面为空（apply/rollback 共用）。"""
        o = self._load_observation()
        if o.validation.finished or o.validation.abandoned:
            raise RuntimeError(f"会话已终态（收局/弃局）：动作面为空（{self._id}）")
        return o

    def _action_counts(self, action: str) -> bool:
        return self._counts_step is None or bool(self._counts_step(action))

    def _assert_prior_frozen(self, o: Observation[Any, Any], prior_before: str | None) -> None:
        """⑧ 动作面先验冻结牙齿（原观测写缝冻结随 observe 更新缝合法化退役）：
        apply/rollback 路径改 prior = 生命周期违规 fail-loud。快照 = canonical
        序列化（嵌套就地改写也可检——浅拷贝比对两侧重叠失效）。"""
        if prior_before != _canonical(o.prior):
            raise ValueError(
                f"prior 在动作面冻结（init/更新走 load_or_start/observe 缝，改卡重开走新会话）：{self._id}"
            )

    def _obs_cls(self) -> type[Observation[Any, Any]]:
        """typed 装载模型：Handler 模式 = ``Observation[S, P]`` 参数化（盘上
        schema = 域模型 schema）；legacy = 裸 ``Observation``（Mapping 形）。"""
        cls = type(self)._observation_model
        return cls if cls is not None else Observation

    def _load_observation(self) -> Observation[S, P]:
        """盘上装载 + 投影组装（#234 CR 修订收编，#245）：``recent_decisions``
        自决策日志尾组装、``actions`` 自当前 ``Handler.actions`` 声明组装（Handler
        模式——会话长寿 × 域代码演化，词表恒新不陈旧；legacy 的 actions 维持
        盘上持久面，projector 在 open 缺省时无源可组）——两投影不落盘（盘上
        形态 ≠ 内存形态）；存量盘上残留键宽容丢弃（GC 自然回收）。"""
        p = self._dir / OBSERVATION_FILE
        if not p.exists():
            raise FileNotFoundError(f"会话未开局（缺 observation.json）: {self._id}")
        payload = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(payload.get("validation"), dict):
            payload["validation"].pop("recent_decisions", None)
        if self._handler is not None:
            payload.pop("actions", None)  # 存量残留宽容（Handler 模式已不落盘）
        o = self._obs_cls().model_validate(payload)
        if self._handler is not None:
            o.actions = list(_action_vocab(self._handler))
        o.validation.recent_decisions = list(_DecisionLog(self._dir / DECISION_LOG_FILE).tail(TOP_K_DECISIONS))
        return o

    def _write_observation(self, o: Observation[Any, Any]) -> None:
        """观测投影落盘（最后写）：``recent_decisions`` 不落盘（load 时组装——
        写缝排除契约），但写点同步内存面（= 日志尾）——写后内存 o ≡ 重水化 o
        （盘上排除 ≠ 内存缺位，域返回值的等值面不破）；``actions`` 在 Handler
        模式同不落盘（load 时自当前声明组装）、legacy 维持盘上面；内存面两模
        均写点刷新——Handler 模式 = ``actions`` 声明 names 投影，legacy =
        ``actions_projector`` 钩子在座则刷新（均纯词清单、不带吃步标记）。"""
        exclude: dict[str, Any] = {"validation": {"recent_decisions"}}
        if self._handler is not None:
            o.actions = list(_action_vocab(self._handler))
            exclude["actions"] = True
        elif self._actions_projector is not None:
            o.actions = [str(a) for a in self._actions_projector()]
        o.validation.recent_decisions = list(_DecisionLog(self._dir / DECISION_LOG_FILE).tail(TOP_K_DECISIONS))
        write_text_atomic(str(self._dir / OBSERVATION_FILE), o.model_dump_json(indent=1, exclude=exclude))
