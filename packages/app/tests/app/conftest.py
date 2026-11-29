"""app 测试公共件：遥测默认 off——CLI 分发集成测试绝不触网；CLI 工具矩阵（``e2e_mock`` /
``e2e``）同形的被查状态构造件与不绑定任务工具的测试入参（系统 e2e 设计 #232——e2e_mock 与 e2e
两类用例同读一份，单源）；``e2e_remote`` 平台开发环境链的真跑台（登录态落隔离 HOME、只连开发环境）。

遥测自有测试（test_telemetry*）按用例显式管理 env/HOME，覆盖本缺省。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _telemetry_off(monkeypatch):
    monkeypatch.setenv("MFLOWY_TELEMETRY", "off")


def _mk_session(root: Path, sid: str, days_old: float) -> None:
    """造一个带 manifest 的会话目录，manifest 的 mtime 回拨 ``days_old`` 天（sessions_gc 的被扫状态）。"""
    d = root / sid
    d.mkdir(parents=True)
    (d / "manifest.json").write_text("{}", encoding="utf-8")
    stamp = time.time() - days_old * 86400
    os.utime(d / "manifest.json", (stamp, stamp))


# ── 不绑定任务的工具：测试入参（#263 裁定 2026-11-28）──────────────────────────
# 入参落 conftest 或用例内联，同为单源——e2e_mock 与 e2e 两类用例同读一份，不在两个测试文件里各写一遍。
# 这里只放「两类用例都用到」的；只用一次的入参内联在用例里。

FILE_HASH_SAMPLE = b"abc"
FILE_HASH_SAMPLE_SHA256 = (
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"  # sha256(FILE_HASH_SAMPLE)，已知字面量
)
FILE_HASH_SAMPLE_SIZE = 3
LIST_NODES_NAMESPACE = "load"  # 词表过滤的目标分组（内置 load 目录恒在）
LIST_NODES_NODE = "csv"  # get_node_info 的查询目标（load__csv）


@pytest.fixture
def list_nodes_ns() -> str:
    """list_nodes 的目标分组——两类用例同一份（测试模块不裸 import conftest：多树收集下会被
    同名 conftest 影子，故常量一律经夹具下发）。"""
    return LIST_NODES_NAMESPACE


@pytest.fixture
def node_info_target() -> SimpleNamespace:
    """get_node_info 的查询目标（``namespace`` / ``node`` / 期望键 ``key``）——两类用例同一份。"""
    return SimpleNamespace(
        namespace=LIST_NODES_NAMESPACE,
        node=LIST_NODES_NODE,
        key=f"{LIST_NODES_NAMESPACE}__{LIST_NODES_NODE}",
    )


@pytest.fixture
def hashed_file(tmp_path) -> SimpleNamespace:
    """``data.bin``（内容 = ``FILE_HASH_SAMPLE``）落 tmp——file_hash 两类用例的同一份输入；
    期望指纹 = ``FILE_HASH_SAMPLE_SHA256`` / ``FILE_HASH_SAMPLE_SIZE``。"""
    target = tmp_path / "data.bin"
    target.write_bytes(FILE_HASH_SAMPLE)
    return SimpleNamespace(path=target, sha256=FILE_HASH_SAMPLE_SHA256, size_bytes=FILE_HASH_SAMPLE_SIZE)


@pytest.fixture
def stale_sessions() -> Callable[..., SimpleNamespace]:
    """``stale_sessions(root)``：造一旧（40 天前）一新（1 天前）两个会话目录——sessions_gc 两类
    用例的同一份被扫状态；回 ``stale`` / ``fresh`` 两个会话 id。"""

    def _seed(root: Path) -> SimpleNamespace:
        root.mkdir(parents=True, exist_ok=True)
        _mk_session(root, "old", days_old=40)
        _mk_session(root, "fresh", days_old=1)
        return SimpleNamespace(stale="old", fresh="fresh")

    return _seed


def _seed_tracking(client: Any, artifact_dir: Path, *, name: str) -> SimpleNamespace:
    """给追踪库造一个追踪实验、两条 run（tag / param / metric / 工件）——mlflow 观察面工具的被查状态。"""
    exp_id = client.create_experiment(name, artifact_location=artifact_dir.as_uri())

    def _run(run_name: str, node: str) -> str:
        run = client.create_run(exp_id, run_name=run_name, tags={"mflowy.node": node})
        client.log_param(run.info.run_id, "n_estimators", "30")
        client.log_metric(run.info.run_id, "f1", 0.9)
        client.set_terminated(run.info.run_id)
        return run.info.run_id

    rf = _run("rf-search", "model__RF")
    xgb = _run("xgb-search", "model__XGB")
    client.log_text(rf, "evidence", "notes.txt")  # 文本工件直写：无本地源文件
    return SimpleNamespace(exp_id=exp_id, rf=rf, xgb=xgb)


@pytest.fixture
def seed_tracking() -> Callable[..., SimpleNamespace]:
    """``seed_tracking(client, artifact_dir, name=…)`` → exp_id / rf / xgb——矩阵两类用例同形的追踪库内状态。"""
    return _seed_tracking


# ── e2e_remote：平台开发环境链的真跑台（#263 裁定 2026-11-28）────────────────────
# login / ensure_platform_experiment 两个命令 + RemoteExperimentClient 的冒烟任务，打真实平台的
# **开发环境**。隔离三件事：HOME 是本链自己的临时目录——登录态由测试侧 OTP 引导写入，真实 ~/.mflowy
# 不被触达；遥测 off（工厂缺省）；只连开发环境（网关缺省本地 k3s = 回环地址，非回环须显式声明）。
# 产品的鉴权是 OAuth 2.1（浏览器授权），无人值守跑不了——OTP 这条路只给验收测试账号、只给本链用。
# 契约钉（不触平台）：test_remote_stage_fixture.py。

_DEV_GATEWAY = "http://localhost:30080"  # 本地 k3s dev 集群（gateway NodePort）
_DEV_EMAIL = "mflowy-base@mflowy.dev"  # 验收测试账号（平台侧「未知邮箱静默建号」）
_DEV_REDIS_CONTAINER = "mflowy-infra-redis-1"  # OTP 验证码所在容器（env 可覆盖）
_DEV_ENV_FLAG = "MFLOWY_E2E_PLATFORM_ENV"


def _dev_gateway() -> str:
    """开发环境网关（env ``MFLOWY_BASE_URL`` 可覆盖，缺省本地 k3s）。非回环地址须显式声明
    ``MFLOWY_E2E_PLATFORM_ENV=dev``——登录 / 建实验 / 提交任务都是写操作，误指生产即事故。"""
    gateway = os.environ.get("MFLOWY_BASE_URL") or _DEV_GATEWAY
    rest = gateway.split("://", 1)[-1]
    host = rest[: rest.find("]") + 1] if rest.startswith("[") else re.split(r"[:/]", rest, maxsplit=1)[0]
    if host not in {"localhost", "127.0.0.1", "[::1]"} and os.environ.get(_DEV_ENV_FLAG) != "dev":
        raise RuntimeError(
            f"网关 [{host}] 不是回环地址——e2e_remote 只连开发环境，禁止指向生产。"
            f"确认是开发环境后显式置 {_DEV_ENV_FLAG}=dev 再跑"
        )
    return gateway


_REPO_ROOT = Path(__file__).resolve().parents[4]  # conftest → app → tests → app → packages → 仓库根


def _redis_password() -> str:
    """开发集群 redis 密码：env ``MFLOWY_E2E_REDIS_PASSWORD_FILE`` 指定，缺省从**仓库根**逐级上溯找
    ``.env.redis``（monorepo 标准检出布局：平台仓在服务仓之上若干层；git worktree 检出更深）；
    找不到 = 无密码（有密码的集群上随后 redis 读码会 NOAUTH fail-loud，不会静默）。"""
    explicit = os.environ.get("MFLOWY_E2E_REDIS_PASSWORD_FILE")
    if explicit:
        sources = [Path(explicit)]
    else:
        sources = [base / ".env.redis" for base in [_REPO_ROOT, *_REPO_ROOT.parents[:6]]]
    for source in sources:
        if source.is_file():
            for line in source.read_text(encoding="utf-8").splitlines():
                if line.startswith("REDIS_PASSWORD="):
                    return line.split("=", 1)[1]
    return ""


def _redis_get(key: str) -> str:
    """从开发集群的 redis 容器读一个键（``docker exec … redis-cli get``）。密码经 ``REDISCLI_AUTH``
    环境变量下送（docker ``-e NAME`` 按名透传）——不进 argv、不出现在进程清单里。"""
    command = ["docker", "exec"]
    environment = dict(os.environ)
    if password := _redis_password():
        command += ["-e", "REDISCLI_AUTH"]
        environment["REDISCLI_AUTH"] = password
    command += [
        os.environ.get("MFLOWY_E2E_REDIS_CONTAINER") or _DEV_REDIS_CONTAINER,
        "redis-cli",
        "--no-auth-warning",
        "get",
        key,
    ]
    proc = subprocess.run(command, capture_output=True, text=True, check=False, env=environment)
    value = proc.stdout.strip()
    if proc.returncode != 0 or not value.isdigit():
        raise RuntimeError(
            f"redis 读码失败（got {value[:40]!r}）——容器名 / 密码文件对？"
            "MFLOWY_E2E_REDIS_CONTAINER / MFLOWY_E2E_REDIS_PASSWORD_FILE 可覆盖"
        )
    return value


def _otp_login(gateway: str, email: str) -> dict:
    """平台 OTP 登录（邮箱验证码）：发码 → redis 取码 → 登录，回 token 响应
    （``{token(JWT), refresh_token, expires_at, user{…}}``）。形状漂移 fail-loud（缺键即拒）。"""
    import httpx2

    with httpx2.Client(base_url=gateway, timeout=30) as client:
        sent = client.post("/api/v1/auth/send-verification-code/login", json={"email": email})
        if sent.status_code != 200:
            raise RuntimeError(f"send-verification-code HTTP {sent.status_code}（429 = 登录限流：连续登录间隔 ≥65s）")
        code = _redis_get(f"vcode:login:{email}")
        logged = client.post("/api/v1/auth/login", json={"email": email, "verification_code": code})
    if logged.status_code != 200:
        raise RuntimeError(f"OTP 登录 HTTP {logged.status_code}：{logged.text[:200]}")
    body = logged.json()
    if missing := {"token", "refresh_token", "user"} - set(body):
        raise KeyError(f"OTP 登录响应缺键 {sorted(missing)}——平台响应形状漂移，不造假凭据")
    return body


def _seed_credentials(home: Path, gateway: str, otp_response: dict) -> Any:
    """OTP 登录态 → ``<home>/.mflowy/credentials.json``：产品的凭据单形状（``Credentials``，键名映射
    ``token → access_token``；过期时刻取 JWT ``exp``），文件写法与产品的 ``_store`` 同形（原子写、
    0600、目录 0700）。``login`` 命令的幂等路径与 ``ensure_access_token`` 读的都是这个文件。"""
    from mflowy.utils import auth
    from mflowy.utils.file import write_text_atomic

    creds = auth.Credentials.from_token_response(
        auth.resolve_base_url(gateway),
        {"access_token": otp_response["token"], "refresh_token": otp_response["refresh_token"]},
        device_name="e2e_remote (pytest)",
    )
    path = home / ".mflowy" / "credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    write_text_atomic(path, json.dumps(asdict(creds), ensure_ascii=False, indent=2), mode=0o600)
    path.chmod(0o600)
    return creds


@pytest.fixture(scope="session")
def resolve_dev_gateway() -> Callable[..., str]:
    """``resolve_dev_gateway()``：开发环境网关（守卫见 ``_dev_gateway``）。"""
    return _dev_gateway


@pytest.fixture(scope="session")
def redis_password() -> Callable[..., str]:
    """``redis_password()``：开发集群 redis 密码查找（显式文件 / 仓库根上溯）。"""
    return _redis_password


@pytest.fixture(scope="session")
def otp_login() -> Callable[..., dict]:
    """``otp_login(gateway, email)``：验收测试账号的 OTP 登录（真打开发平台）。"""
    return _otp_login


@pytest.fixture(scope="session")
def seed_credentials() -> Callable[..., Any]:
    """``seed_credentials(home, gateway, otp_response)`` → ``Credentials``：登录态落指定 HOME。"""
    return _seed_credentials


@pytest.fixture(scope="session")
def remote_stage(
    mflowy_cli_factory, resolve_dev_gateway, otp_login, seed_credentials, tmp_path_factory
) -> SimpleNamespace:
    """平台开发环境真跑台：网关（守卫过）+ 隔离 HOME（OTP 引导写入登录态）+ 真子进程调用器
    （``MFLOWY_BASE_URL`` 显式指向该网关——工厂缺省会挡掉 shell 的同名变量）。"""
    gateway = resolve_dev_gateway()
    root = tmp_path_factory.mktemp("remote_stage")
    cli = mflowy_cli_factory(root, MFLOWY_BASE_URL=gateway)  # HOME = <root>/home（工厂缺省）
    creds = seed_credentials(
        Path(cli.env["HOME"]), gateway, otp_login(gateway, os.environ.get("MFLOWY_E2E_EMAIL") or _DEV_EMAIL)
    )
    return SimpleNamespace(root=root, home=Path(cli.env["HOME"]), gateway=gateway, cli=cli, user_id=creds.user_id)
