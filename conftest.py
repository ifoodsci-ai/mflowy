"""共享 fixtures：测试态的目录与 tracking 替换。

- fake_plugins：函数表伪目录直填（patch discover 唯一 adapter 位 _DEFAULT_CATALOG）
- fake_tracking：FakeTracking 内存 tracking adapter（use_tracking 绑定）——
  run 生命周期与 tag/param 写入经 fake.tag_log / fake.tags 断言，
  内核 tracking 面不再 patch("mlflow.*")——插件侧 artifact 打点（log_table 等）不在 seam 内、照常可 patch
- _reset_mlflow_global_state：mlflow 全局态的用例间隔离（autouse）
- _pin_cwd_artifact_roots：cwd 相对的第三方缺省落点（mlflow 默认实验工件根 / CatBoost train_dir）
  钉到本例 tmp（autouse，#276——不动 cwd；契约钉 tests/test_repo_root_isolation.py）
- _reset_logging_setup_state：logging setup() 残留的用例间隔离（autouse）
- 会话级 HOME 隔离：pytest_configure 把 HOME 指到临时目录，早于所有用例与夹具
- second_filesystem_dir：与系统临时目录不同盘的可写目录（跨盘 rename 用例的靶子，#280）
- CLI 工具测试公共件（系统 e2e 设计 #232，四包共用单源）：cli_main / mflowy_cli 调用骨架、
  真跑台工厂、单源件读取件。两套调用骨架都把开发机 shell 的 MFLOWY_* / MLFLOW_* 环境挡在外
  （测试与生产隔离：平台地址、执行模式、插件注入不进被测入口；遥测恒 off）；真跑台并把
  执行模式钉在 local——compute 真跑恒本地，盘上 settings.json 翻不动
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, NamedTuple

import pytest
from mflowy.driver.discover import CatalogMiss

_REAL_HOME: pytest.StashKey[str | None] = pytest.StashKey()
_SESSION_HOME: pytest.StashKey[str] = pytest.StashKey()


def pytest_configure(config):
    """会话级 HOME 隔离：把 HOME 指到一个临时目录，早于任何用例与夹具。

    真实 ~/.mflowy 下有凭据、settings.json、api.key——用例触达它，结果就依赖开发机
    当时的内容，还会改动它。pytest 在收集阶段就导入测试模块（其中有 mflowy 的模块），
    单个用例或 fixture 里再换 HOME 已经来不及，只有 configure 这一步早于它们。早于
    configure 的导入（本文件顶部的 mflowy.driver.discover）不受影响：HOME 都是调用时
    才读，没有导入期缓存。
    """
    config.stash[_REAL_HOME] = os.environ.get("HOME")
    session_home = tempfile.mkdtemp(prefix="mflowy-pytest-home-")
    config.stash[_SESSION_HOME] = session_home
    os.environ["HOME"] = session_home


def pytest_unconfigure(config):
    real = config.stash.get(_REAL_HOME, None)
    if real is None:
        os.environ.pop("HOME", None)
    else:
        os.environ["HOME"] = real
    session_home = config.stash.get(_SESSION_HOME, None)  # configure 中途失败时可能没建出来
    if session_home is not None:
        shutil.rmtree(session_home, ignore_errors=True)


@pytest.fixture
def real_home(pytestconfig):
    """启动 pytest 时真实的 HOME（原本就未设则为 None）——HOME 隔离契约的对照面。"""
    return pytestconfig.stash.get(_REAL_HOME, None)


@pytest.fixture
def session_home(pytestconfig) -> Path:
    """本测试会话的临时 HOME：没做隔离的用例，用户态路径全部落在它下面。"""
    return Path(pytestconfig.stash[_SESSION_HOME])


@pytest.fixture
def second_filesystem_dir() -> Iterator[Path]:
    """与系统临时目录（``tempfile.gettempdir()``）**不同盘**的可写目录——跨盘 rename 用例的靶子。

    #280：下载工具的暂存曾建在系统 tmp，``/tmp`` 与目标不同盘的机器上 rename 抛 EXDEV、每次必败；
    pytest 的 tmp_path 与系统 tmp 同在 ``/tmp``，普通用例测不出。按 ``st_dev`` 逐个探候选
    （``/dev/shm``、HOME——须可写），一块都找不到即 skip（单文件系统的机器上该用例无靶子，不空转通过）。"""
    import tempfile

    system_tmp_dev = Path(tempfile.gettempdir()).stat().st_dev
    candidates = [c for c in (Path("/dev/shm"), Path.home()) if c.is_dir() and os.access(c, os.W_OK)]
    other = next((c for c in candidates if c.stat().st_dev != system_tmp_dev), None)
    if other is None:
        pytest.skip("本机只有一块文件系统——跨盘 rename 用例无靶子")
    made = Path(tempfile.mkdtemp(prefix="mflowy-other-fs-", dir=other))
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


class _FnCatalog:
    """测试伪目录：唯一 adapter 的最小替身（{namespace: {node: fn}} 直填）。

    表值 = 原函数——已装饰者经**注册表身份扫描**（``.fn is fn``——#140 身份桥
    退役后的替身缝）取本尊 Node/Edge；裸桩回退透传最小条目 ``run=fn``（测试替身
    不必装饰；冻结核面 upstreams_schema/return_hint 经 reflect 同一派生器现算，#138；
    原函数消费方走 ``entry.fn``）；词表 miss 抛 CatalogMiss（对齐生产语义）；entry
    恒 None（无 entry point 元数据）。

    注册表按名键全局唯一、后装饰覆盖先装饰——**装饰桩的键跨模块唯一**是替身缝
    的顺序不变式（同键他装饰插入在本桩装饰与查表之间会让扫描 miss 而降级裸桩）；
    查表紧随本桩装饰的局部署名（Builder 用例形态）天然满足。
    """

    def __init__(self, table: dict[str, dict[str, object]]):
        self.table = table

    @staticmethod
    def _entry_of(fn, registry):
        for entry in registry.values():  # 身份扫描：装饰键与伪表键可错位（测试桩自由度）
            if entry.fn is fn:
                return entry
        from types import MappingProxyType, SimpleNamespace

        # 裸桩透传（未装饰替身）：契约面复用装饰期同一派生器（reflect 单源——schema/fields/
        # 反射核与装饰条目同形，#138），ns 视为非归组；validate_params 无操作——编译期
        # 校验面只对装饰节点生效（生产不变式）
        from typing import cast

        from mflowy.driver.node import Node
        from mflowy.driver.reflect import params_contract, return_hint, upstream_params

        _, schema, fields = params_contract(fn)
        stub = SimpleNamespace(
            fn=fn,
            run=fn,
            middlewares=[],
            param_schema=schema,
            param_fields=MappingProxyType(fields),
            ns=None,
            validate_params=lambda *_: None,
            upstreams_schema=upstream_params(fn),
            return_hint=return_hint(fn),
            available=lambda: None,  # 裸桩恒可用（#261 契约面：Node.available 恒为可调用）
            extra=MappingProxyType({}),  # 裸桩无附带说明（#272 契约面：Node.extra 只读映射）
        )
        return cast("Node", stub)  # 裸桩结构上不满足 Node 协议——cast 标明替身身份

    def node(self, key: str):
        from mflowy.driver.config import split_node_key
        from mflowy.driver.discover import Resolved
        from mflowy.driver.node import NODE_REGISTRY

        ns, node_name = split_node_key(key)
        fn = self.table.get(ns, {}).get(node_name)
        if fn is None:
            raise CatalogMiss(ns, node_name, self.table.get(ns, {}))
        entry = self._entry_of(fn, NODE_REGISTRY)
        return Resolved(entry, entry.available())  # 与真 adapter 同契约：(node, 可用性原因)

    def edge(self, edge_name: str):
        from mflowy.driver.edge import EDGE_REGISTRY

        fn = self.table.get("edges", {}).get(edge_name)
        if fn is None:
            raise CatalogMiss("edges", edge_name, self.table.get("edges", {}))
        return self._entry_of(fn, EDGE_REGISTRY)

    def find_edge(self, edge_name: str):
        try:
            return self.edge(edge_name)
        except CatalogMiss:
            return None

    def list_all(self) -> dict[str, list[str]]:
        return {ns: sorted(nodes) for ns, nodes in self.table.items()}

    def entry(self, key: str):
        return None


@pytest.fixture
def fake_plugins(monkeypatch):
    """伪插件目录：{namespace: {node: fn}} 直填，patch discover 唯一 adapter 位。

    表值 = @node/@edge 装饰后的函数（与真目录同构——装饰者经注册表身份扫描取
    本尊；裸桩透传最小条目，测试替身不必装饰）。用法：

        table.setdefault("load", {})["csv"] = my_fn
    """
    from mflowy.driver import discover as d

    table: dict[str, dict[str, object]] = {}
    monkeypatch.setattr(d, "_DEFAULT_CATALOG", _FnCatalog(table))
    return table


@pytest.fixture(autouse=True)
def _reset_mlflow_global_state(tmp_path, monkeypatch):
    """mlflow 全局态的用例间隔离（prior learning: mlflow-set-experiment-env-leak
    顺序依赖失败）。三件事：
    - tracking uri 兜底到 tmp sqlite：setup() 无 env 时用默认库（任务目录下的
      mlflow.db，未绑定时落工作目录，#268）——未绑定 task_dir 的用例会把它写进
      仓库根；显式隔离的用例后设 env 覆盖，默认库行为单测只测 default_tracking_uri() 纯函数
    - 清 env 的 experiment 残留（set_experiment 会写 MLFLOW_EXPERIMENT_ID 等）
    - 清 fluent 全局与 run 栈（mock start_run 的用例会残留空 ActiveRun）
    """
    import mlflow.tracking.fluent as fluent
    from mflowy.utils import mlflow as mlflow_util

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    for key in ("MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_RUN_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(fluent, "_active_experiment_id", None)
    # ThreadLocalVariable 无 token reset API，用前后双 set 清空代替
    fluent._active_run_stack.set([])
    token = mlflow_util._experiment_id_var.set(None)
    yield
    fluent._active_run_stack.set([])
    mlflow_util._experiment_id_var.reset(token)


@pytest.fixture(autouse=True)
def _pin_cwd_artifact_roots(tmp_path, monkeypatch):
    """cwd 相对的第三方缺省落点钉到本例 tmp（#276）——不动 cwd（有用例依赖 cwd = 仓库根）。两处：

    - mlflow **默认实验**的工件根：裸 fluent（``mlflow.start_run`` 不经 ensure_experiment）落 cwd
      相对的 ``./mlruns``——从仓库根跑 pytest 即写进仓库根。经 store 构造期的缺省根环境变量改道
      （mlflow 3.15 的 ``_MLFLOW_SERVER_ARTIFACT_ROOT``：artifact_uri 未显式给定时取它；私有名，
      契约钉在 tests/test_repo_root_isolation.py——mlflow 升级若改名即红）。经 ensure_experiment
      建的实验自带显式 artifact_location（任务目录 .mlruns），不经此路。
    - CatBoost ``train_dir``：缺省 cwd 相对的 ``./catboost_info``，无环境变量可设——给估计器构造
      补缺省（显式给了的不动；sklearn clone 经 get_params 原样带回）。瘦装无 catboost 即跳过。

    契约钉：tests/test_repo_root_isolation.py（两面都真调第三方库）；会话级守卫兜「仓库根零新增」。
    """
    monkeypatch.setenv("_MLFLOW_SERVER_ARTIFACT_ROOT", str(tmp_path / "mlruns"))
    try:
        import catboost
    except ImportError:
        return
    original_init = catboost.CatBoost.__init__  # 基类构造只收一个 params dict（子类把具名实参收进它再上交）

    def _init_with_pinned_train_dir(self, params=None):
        pinned = dict(params or {})
        pinned.setdefault("train_dir", str(tmp_path / "catboost_info"))
        original_init(self, pinned)

    monkeypatch.setattr(catboost.CatBoost, "__init__", _init_with_pinned_train_dir)


# ── 测试与机器态隔离的会话级守卫（#276）：测试会话期间仓库树里不得新增文件 ──────────────
# 落点须钉到本例 tmp（task_dir / MLflow 追踪库 / CatBoost train_dir），不得落 cwd——此前 14 条用例往
# 仓库根写 catboost_info/ 与 mlruns/（都被 .gitignore 挡住不显眼）。豁免面 = 测试 / lint / 覆盖率工具链
# 自身的落点。
_TOOLING_ARTIFACTS = frozenset(
    {"__pycache__", ".pytest_cache", ".ruff_cache", ".coverage", "coverage.xml", ".mypy_cache"}
)
# 历史上被测试写进仓库的目录：已存在时（开发机的存量残留）连内容一起盯——git 视角整个目录是一条被忽略
# 条目，里面长出文件不算「新条目」，须下钻
_RESIDUE_DIRS = ("mlruns", ".mlruns", "catboost_info", "lightning_logs", "clean_sessions", "modeling_sessions")
_REPO_ROOT = Path(__file__).resolve().parent


def _tree_residue() -> set[str] | None:
    """仓库树「会话期间不该变」的条目快照：git 视角的未跟踪 + 被忽略条目（去工具链落点），外加残留目录
    的内容清单。不是 git 检出（git 不可用 / 无 .git）→ None——守卫不生效，也不假装生效。

    ``--untracked-files=all``：未跟踪**文件**逐个列出。缺省形态把未跟踪目录折叠成一条（``?? dir/``）——
    会话开始前就在的未跟踪目录里长出文件、乃至整棵树都未跟踪的全新仓库，都看不见（CI 彩排里踩到）。
    被忽略的目录（``.venv/``）仍折叠成一条，不逐文件列。"""
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "--ignored", "--untracked-files=all"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    entries: set[str] = set()
    for line in proc.stdout.splitlines():
        if not any(part in _TOOLING_ARTIFACTS for part in Path(line[3:]).parts):
            entries.add(line)
    for name in _RESIDUE_DIRS:
        base = _REPO_ROOT / name
        if base.is_dir():
            entries |= {f"residue {name}/{p.relative_to(base)}" for p in base.rglob("*")}
    return entries


@pytest.fixture(scope="session", autouse=True)
def _repo_tree_stays_clean():
    """会话级守卫：会话开始前快照、结束后比对——新增条目即 teardown ERROR、退出码非零。

    住根 conftest 而不是某个测试模块：模块里的会话夹具要到那个模块的首条用例才开始盯，之前收集的
    模块与 ``pytest packages/…`` 子集运行都在视野外（#294 CR）。"""
    before = _tree_residue()
    yield
    if before is None:
        return
    new = sorted(_tree_residue() - before)
    assert not new, (
        "测试会话期间仓库树被写入（测试未与机器态隔离，#276）——落点须钉到本例 tmp（task_dir / MLflow "
        f"追踪库 / CatBoost train_dir），不得落 cwd。新增条目（至多 15 条）：{new[:15]}"
    )


def _isolate_logging_setup():
    """logging setup() 残留的用例间隔离（prior learning: 顺序依赖红）。

    server/runner 入口（main()）与 utils 包测试的局部 teardown 都会触发
    utils.logging.setup()：console node 绑定**调用时刻**的 sys.stderr 对象
    （绑原始流是 capture 代理的设计要求——emit 期解析会撞 _RoutedStream 把日志
    灌进节点 output）并挂 root logger。pytest 捕获（capsys/全局捕获）下该流随
    用例结束关闭，node 进程级残留 → 后续任何日志触发 "--- Logging error ---"
    写向当时的 sys.stderr，在 capture_prints 窗口内污染 NodeResult.output。

    teardown 末段执行（autouse 根级晚于模块级 fixture 拆卸，能兜住局部 teardown
    重装的 node）：摘除本用例装上的 console node、恢复 root 级别、_reset()
    重建一次性门。setup() 的第三方库降噪副作用保留——与生产入口进程语义一致。

    纯生成器（非 fixture）：autouse 包装与回归钉（tests/test_logging_setup_isolation.py）
    驱动同一实现。
    """
    import logging

    import mflowy.utils.logging as mlog

    root = logging.getLogger()
    console_before = mlog._console_handler
    level_before = root.level
    yield
    console = mlog._console_handler
    if console is not None and console is not console_before:
        if console in root.handlers:
            root.removeHandler(console)
        root.setLevel(level_before)
        mlog._reset()


@pytest.fixture(autouse=True)
def _reset_logging_setup_state():
    yield from _isolate_logging_setup()


@pytest.fixture
def fake_tracking():
    """绑定内存 tracking adapter：run 生命周期与 tag/param 写入可断言，零真实 mlflow 交互。"""
    from mflowy.utils.mlflow import FakeTracking, use_tracking

    with use_tracking(FakeTracking()) as fake:
        yield fake


@pytest.fixture
def fake_artifact_window(tmp_path, monkeypatch):
    """工件落盘壳的窗口假身：mlflow.active_run 返回本地 artifact_uri 假 run。

    与 patch("mlflow.log_table") 等 fluent mock 配套——落盘壳守卫前置（窗外
    fail-loud，mlflow fluent 缺窗口会静默自建孤儿 run），fake-tracking 驱动的
    中间件用例需窗口假身才能走到 fluent mock。
    """
    from types import SimpleNamespace

    import mlflow

    fake_run = SimpleNamespace(info=SimpleNamespace(artifact_uri=(tmp_path / "arts").as_uri(), run_id="fake_window"))
    monkeypatch.setattr(mlflow, "active_run", lambda: fake_run)
    return fake_run


# ── 系统 e2e 设计（#232）：CLI 工具测试公共件（四包共用单源）─────────────────
#
# marker 语义与落位约定不住此（单源 = pyproject [tool.pytest.ini_options] + AGENTS.md
# 质量红线 7）；本段只是调用骨架。契约钉：tests/test_e2e_layers.py。


class CliResult(NamedTuple):
    """进程内 CLI 调用结果：退出码 + 两条通道（stdout = 业务数据 / stderr = 诊断）。"""

    rc: int
    out: str
    err: str

    def json(self):
        """stdout 单 JSON 文档（查询类回显契约）→ 解析对象。"""
        return json.loads(self.out)

    def fails_loud(self, needle: str) -> None:
        """CLI 领域级失败的统一断言面（四包共用）：rc=1（runner 的运行期失败码）、stderr 带领域
        原音（``needle``）、stdout 不被污染。"""
        assert self.rc == 1, self.err
        assert needle in self.err
        assert self.out == ""


@pytest.fixture
def cli_main(monkeypatch, capsys) -> Callable[..., CliResult]:
    """进程内 CLI 入口（``e2e_mock`` 骨架）：``cli_main("tool", "--flag", …)`` → CliResult。

    遥测压成 off：非 TTY 场景缺省默认开，测试绝不触网。``SystemExit`` 的码即退出码
    （0 成功 / 1 运行期 / 2 用法与参数校验——runner 单源契约）。

    测试与生产隔离：开发机 shell 的 ``MFLOWY_*`` / ``MLFLOW_*``（平台地址、执行模式、插件
    注入……）不下发给被测入口——只留 autouse 钉的按例追踪库（in-process 与子进程同一座）。"""
    tracking = os.environ.get("MLFLOW_TRACKING_URI")  # autouse 已先于本夹具钉好
    for key in list(os.environ):
        if key.startswith(("MFLOWY_", "MLFLOW_")):
            monkeypatch.delenv(key)
    if tracking is not None:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking)
    monkeypatch.setenv("MFLOWY_TELEMETRY", "off")

    def _run(*argv: str) -> CliResult:
        from mflowy.app import cli

        capsys.readouterr()  # 清窗：只收本次调用
        rc = 0
        try:
            cli.main(list(argv))
        except SystemExit as e:
            rc = 0 if e.code is None else e.code if isinstance(e.code, int) else 1
        out, err = capsys.readouterr()
        return CliResult(rc, out, err)

    return _run


class MflowyCli:
    """真 ``mflowy`` 子进程调用器（``e2e`` 骨架）：``mflowy_cli("tool", "--flags", …)`` → CompletedProcess；
    ``mflowy_cli.json("tool", **kwargs)`` = kwargs 走 ``--kwargs-json`` + stdout JSON 回读。
    ``env`` / ``cwd`` = 发给子进程的隔离缺省（用例可读）。"""

    def __init__(self, env: dict[str, str], cwd: Path) -> None:
        self.env = env
        self.cwd = cwd
        self._entry = str(Path(sys.executable).with_name("mflowy"))  # 当前解释器环境的 console script（不依赖 PATH）

    def __call__(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self._entry, *args],
            capture_output=True,
            text=True,
            check=False,
            env=self.env,
            cwd=str(self.cwd),
        )

    def json(self, tool: str, /, **kwargs) -> Any:
        """``mflowy <tool> --kwargs-json {kwargs}`` → stdout 单 JSON 文档（查询类回显契约）。
        rc≠0 即 AssertionError，带工具名与 stderr 尾——失败原因直接落在用例失败信息里。"""
        proc = self(tool, "--kwargs-json", json.dumps(kwargs, ensure_ascii=False))
        assert proc.returncode == 0, f"mflowy {tool} rc={proc.returncode}\nstderr 尾:\n{proc.stderr[-2000:]}"
        return json.loads(proc.stdout)


@pytest.fixture(scope="session")
def mflowy_cli_factory(tmp_path_factory) -> Callable[..., MflowyCli]:
    """按根目录造真 ``mflowy`` 子进程调用器——隔离缺省的单一出处（函数级 ``mflowy_cli``
    与模块级共享真跑台共用）。

    隔离缺省（真跑用例不碰机器级状态）：遥测 off；``MFLOWY_TASK_DIR`` 与 cwd 钉给定根
    （工件锚不落仓库）；HOME 隔离——``~/.mflowy`` 的 settings / credentials 不可见
    （默认追踪库自 #268 起随任务目录落位，不再在 ``~/.mflowy``）；追踪库随台自备
    （``<根>/mlflow.db``）——模块级台构造时继承到的 autouse 按例 tmp sqlite 是恰在跑的
    那个用例的私有库，跨例读它是侥幸。测试与生产隔离：开发机 shell 的 ``MFLOWY_*`` /
    ``MLFLOW_*``（平台地址、执行模式、插件注入、追踪库……）一律不继承——否则 shell 里的
    remote 设置会变成真跑用例的平台提交。执行模式钉在 local（``MFLOWY_JOB_PROVIDER=local``，
    解析序最高档）：compute 真跑恒本地，不靠「隔离 HOME 里恰好没有 settings.json」——盘上设置
    翻不动它；要测 settings 档的用例显式解钉（``MFLOWY_JOB_PROVIDER=""``）。
    ``**env`` 叠加上下文变量（同名覆盖缺省）。"""
    mpl = tmp_path_factory.getbasetemp() / "mplconfig"  # 会话级共享：matplotlib 字体缓存只建一次
    mpl.mkdir(exist_ok=True)

    def _make(root: Path, **env: str) -> MflowyCli:
        home = root / "home"
        home.mkdir(parents=True, exist_ok=True)
        inherited = {k: v for k, v in os.environ.items() if not k.startswith(("MFLOWY_", "MLFLOW_"))}
        return MflowyCli(
            {
                **inherited,
                "HOME": str(home),
                "MPLCONFIGDIR": str(mpl),
                "MFLOWY_TELEMETRY": "off",
                "MFLOWY_JOB_PROVIDER": "local",
                "MFLOWY_TASK_DIR": str(root),
                "MLFLOW_TRACKING_URI": f"sqlite:///{root / 'mlflow.db'}",
                **env,
            },
            root,
        )

    return _make


@pytest.fixture
def mflowy_cli(tmp_path, mflowy_cli_factory) -> MflowyCli:
    """真 ``mflowy`` 子进程（``e2e`` 骨架）：``mflowy_cli("tool", "--flags", …)`` → CompletedProcess。
    根 = 本例 tmp；追踪库 = ``<根>/mlflow.db``，与 autouse 给 in-process 面钉的是同一座。隔离缺省见工厂。"""
    return mflowy_cli_factory(tmp_path)


def example_source(task: str) -> Path:
    """``examples/<task>/<task>.py`` 生成器脚本路径（``examples/`` 非 package）。"""
    return _REPO_ROOT / "examples" / task / f"{task}.py"


def load_example_generator(task: str) -> ModuleType:
    """按路径加载 ``examples/<task>/<task>.py``——生成器契约钉与 CLI 测试公共件共用的唯一
    加载器；模块按 task 名登记进 ``sys.modules``。"""
    import importlib.util

    path = example_source(task)
    spec = importlib.util.spec_from_file_location(task, path)
    assert spec is not None and spec.loader is not None  # 文件存在即非 None；fail-loud 转显式断言
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _e2e_source(task: str, name: str, suffix: str) -> Path:
    """``examples/<task>/e2e/<name><suffix>`` 定位——缺文件 fail-loud 带路径。"""
    path = _REPO_ROOT / "examples" / task / "e2e" / f"{name}{suffix}"
    if not path.is_file():
        raise FileNotFoundError(f"e2e 参数单源件不存在：{path}")
    return path


@pytest.fixture(scope="session")
def e2e_params() -> Callable[..., dict]:
    """读 ``examples/<task>/e2e/<name>.json``——CLI 测试的参数与 mock 状态单源：``e2e_mock``
    与 ``e2e`` 两类用例同读同一批文件，不各自内联。"""

    def _load(task: str, name: str) -> dict:
        return json.loads(_e2e_source(task, name, ".json").read_text(encoding="utf-8"))

    return _load


@pytest.fixture(scope="session")
def e2e_steps() -> Callable[..., str]:
    """读 ``examples/<task>/e2e/<name>.yaml`` 文本，``{examples_dir}`` 替换为该任务示例目录的
    绝对路径——建模步骤片段里的生成器引用须绝对（CLI 每次调用的 cwd 不定）。"""

    def _read(task: str, name: str) -> str:
        path = _e2e_source(task, name, ".yaml")
        return path.read_text(encoding="utf-8").replace("{examples_dir}", str(path.parents[1]))

    return _read


@pytest.fixture(scope="session")
def example_data(tmp_path_factory) -> Callable[..., Path]:
    """``examples/<task>/<task>.py`` 生成器 → 落 parquet——数据集绑定的测试输入与参数单源件同根。
    生成器确定性，缺省（整表）落会话级目录跨例只读共享；``rows`` = 截断头部，**截断帧必须
    显式给 ``root``**——共享落点按任务名键（``<task>.parquet``），行数不同的截断会互相覆盖。"""
    landing = tmp_path_factory.mktemp("example_data")

    def _land(task: str, *, rows: int | None = None, root: Path | None = None) -> Path:
        if rows is not None and root is None:
            raise ValueError(
                f"example_data({task!r}, rows={rows}) 截断帧须显式指定 root——共享落点按任务名键，"
                "行数不同的截断会互相覆盖"
            )
        frame = load_example_generator(task).load()
        if rows is not None:
            frame = frame.head(rows)
        path = (root or landing) / f"{task}.parquet"
        frame.to_parquet(path, index=False)
        return path

    return _land


@pytest.fixture(scope="session")
def example_generator() -> Callable[..., ModuleType]:
    """``examples/<task>/<task>.py`` 生成器模块——要调生成器自有函数的用例（如 soft_sensor 的纯度真值）。"""
    return load_example_generator


@pytest.fixture(scope="session")
def final_run() -> Callable[..., SimpleNamespace]:
    """终训句柄读取：交付模型的 run_id 读 ``modeling_report_skeleton`` 的 ``images[].run_id``
    （#264——run 句柄入状态的状态设计票 #266 落地后只换这一处）。只走工具返回，不读盘；
    单 combo 会话恰有一个终训 run。"""

    def _read(cli: MflowyCli, anchor: str) -> SimpleNamespace:
        skeleton = cli.json("modeling_report_skeleton", observation_json=anchor)
        frozen = [image for image in skeleton["images"] if image["run_id"]]
        assert len(frozen) == 1, f"终训 run 应恰有一个（images 里带 run_id 的 {len(frozen)} 个）——先 final_train_test"
        return SimpleNamespace(anchor=anchor, key=frozen[0]["key"], run_id=frozen[0]["run_id"])

    return _read


# ── 会话开局 / 动作序列 / compute 句柄（跨包真跑共用：定义包的全工具矩阵 + 全流程链）────────
# 开局入参 = 单源件里与工具参数同名的顶层键（签名 = 约束 = 文档 = 校验——不手抄键清单）；
# 用例数据键（rows / apply / actions / …）与工具参数不同名，天然不传。


def _open_kwargs(tool: Callable[..., object], params: dict) -> dict:
    """单源件 → 开局入参：取与工具自身参数（Annotated 面）同名的顶层键；``file_path`` /
    ``observation_json`` 由调用骨架给。参数名经 driver/reflect 读取（fn 反射的唯一居所）。"""
    from mflowy.driver.reflect import annotated_param_names

    named = set(annotated_param_names(tool)) - {"file_path", "observation_json"}
    return {key: value for key, value in params.items() if key in named}


@pytest.fixture(scope="session")
def data_open() -> Callable[..., dict]:
    """``data_open(cli, data, params)``：清洗会话开局（``data_load_or_start``），回二联信封；
    ``params`` = ``examples/<task>/e2e/clean_session.json``。"""

    def _open(cli: MflowyCli, data: Path, params: dict) -> dict:
        from mflowy.data.tools import data_load_or_start

        return cli.json("data_load_or_start", file_path=str(data), **_open_kwargs(data_load_or_start, params))

    return _open


@pytest.fixture(scope="session")
def data_apply() -> Callable[..., dict]:
    """``data_apply(cli, anchor, step)``：清洗会话走一步——``step`` = 清洗会话单源件
    （``clean_session.json``）的 ``apply``；动作 / finding_ids / reason / params 的调用形态只此一处。"""

    def _apply(cli: MflowyCli, anchor: str, step: dict) -> dict:
        return cli.json(
            "data_apply",
            observation_json=anchor,
            action=step["action"],
            finding_ids=step["finding_ids"],
            reason=step["reason"],
            params=step["params"],
        )

    return _apply


@pytest.fixture(scope="session")
def modeling_open() -> Callable[..., dict]:
    """``modeling_open(cli, data, params)``：建模会话开局（``modeling_load_or_start``），回二联信封；
    ``params`` = ``examples/<task>/e2e/modeling_session.json``。"""

    def _open(cli: MflowyCli, data: Path, params: dict) -> dict:
        from mflowy.model.tools import modeling_load_or_start

        return cli.json("modeling_load_or_start", file_path=str(data), **_open_kwargs(modeling_load_or_start, params))

    return _open


@pytest.fixture(scope="session")
def modeling_train() -> Callable[..., list[dict]]:
    """``modeling_train(cli, anchor, actions)``：按单源件动作序列逐个 ``modeling_apply``，回响应序列。"""

    def _train(cli: MflowyCli, anchor: str, actions: list[dict]) -> list[dict]:
        return [
            cli.json("modeling_apply", observation_json=anchor, node=action["node"], params=action["params"])
            for action in actions
        ]

    return _train


@pytest.fixture(scope="session")
def compute_run() -> Callable[..., dict]:
    """``compute_run(cli, proc, node)``：compute 工具（DAG 类：流式上屏、无 JSON 回显）里 ``node`` 的
    run（``get_run`` 视图）——run 句柄取 stderr 回显的 ``node:<RunInfo: … run-id="…">`` 行
    （CLI 对调用方的句柄面；行格式契约钉在 driver 的 test_run_handle_line）。"""

    def _run(cli: MflowyCli, proc: subprocess.CompletedProcess[str], node: str) -> dict:
        assert proc.returncode == 0, proc.stderr[-2000:]
        found = re.search(rf'{re.escape(node)}:<RunInfo: [^>]*run-id="([0-9a-f]+)"', proc.stderr)
        assert found is not None, f"stderr 未见 {node} 的 RunInfo 行：\n{proc.stderr[-2000:]}"
        return cli.json("get_run", run_id=found[1])

    return _run


@pytest.fixture(scope="session")
def run_artifact() -> Callable[..., Path]:
    """``run_artifact(run, name)``：run 工件清单里以 ``name`` 结尾的唯一工件的本地路径。"""

    def _path(run: dict, name: str) -> Path:
        [artifact] = [a for a in run["artifacts"] if a["path"].endswith(name)]
        return Path(artifact["path"])

    return _path
