"""平台身份 OAuth 2.1 客户端——PKCE 授权流、loopback 回调、token 库。

契约快照见平台仓 ``docs/OAUTH_CLI.md``（2026-10-26）：授权码 + PKCE S256 +
loopback 单通道；token 端点走 **JSON 体**（非 RFC 6749 form）；refresh 轮换制，
复用旧值会被服务端判定失窃并全端下线——因此轮换必须整文件原子替换（单源原语
``write_text_atomic``），且刷新/落盘临界区持文件锁（同机多 agent host 并发是
现实场景）。

消费方：app 层 ``login`` 平台工具（CLI 分发，显式授权触发）与远程平台 client
（``job_provider/platform_client.py`` 经 ``ensure_access_token`` / ``LoginRequiredError`` 附 Bearer）。零第三方依赖。

测试缝（预商定）：``_http_json``（HTTP transport 单点）、``credentials_path``
（凭据根目录，telemetry ``api_key_path`` 同款）、``_load``（force 钮的等锁轮换
场景需要状态化读桩——``test_auth.py`` 状态化两读模拟，#195）。
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import platform
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from mflowy.utils.file import lock_file, write_text_atomic
from mflowy.utils.path import mflowy_home

logger = logging.getLogger(__name__)

CLIENT_ID = "mflowy-cli"  # 平台预注册 public client（无 secret）
ENV_BASE_URL = "MFLOWY_BASE_URL"  # 平台地址逃生舱：生产/自建网关可被指向
DEFAULT_BASE_URL = "http://localhost:30080"  # 本地 gateway NodePort；生产经 env 覆盖

_CALLBACK_PATH = "/callback"
# 凭据锁的时长：等待上限与租约时长是同一个值（#268 裁定）。45s 盖得住一次正常的刷新
# （HTTP 超时 30s），但它不是合法刷新时长的上界——urllib 的超时按单个 socket 操作计
# （连接、读各算一次，DNS 解析不计）。在途刷新一旦超过 45s，看门狗放锁，此后进来
# 刷新的进程会拿同一个 refresh token 再发一次，触发服务端复用检测（全端下线）。
# 这是租约锁用在含网络调用的临界区上的固有边界；要根除，得让凭据锁不参与租约接管
_CREDENTIALS_LOCK_SECONDS = 45.0
_EXPIRY_SKEW_SECONDS = 30.0  # access 视为过期的提前量（时钟漂移/请求在途）

_NOT_LOGGED_IN = "未登录：请先调用 login 工具完成平台授权"


class LoginDenied(RuntimeError):
    """用户在授权页拒绝了本次登录（error=access_denied）。"""


class StateMismatch(RuntimeError):
    """loopback 回调 state 不符——疑似回调串台/CSRF。"""


class OAuthHttpError(RuntimeError):
    """OAuth 端点非 2xx：携带 HTTP 状态与 RFC 6749 error 码。"""

    def __init__(self, url: str, status: int, error: str, description: str):
        super().__init__(f"OAuth 端点 {url} 返回 {status}: {error}（{description}）")
        self.url, self.status, self.error, self.description = url, status, error, description


class LoginRequiredError(RuntimeError):
    """本地凭据缺失/失效——消费方应引导用户重新调用 login。"""


class CorruptCredentialsError(RuntimeError):
    """凭据文件损坏（非法 JSON/未知字段）——删除后重新 login 可恢复。"""


# ── PKCE（S256）──────────────────────────────────────────────────────────────


def pkce_challenge(verifier: str) -> str:
    """S256 challenge：BASE64URL(SHA256(verifier)) 去 padding（RFC 7636）。"""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def pkce_pair() -> tuple[str, str]:
    """(verifier, challenge)：verifier 高熵随机、长度 ∈ [43,128]。"""
    verifier = secrets.token_urlsafe(64)  # 86 字符，天然落在 RFC 区间
    return verifier, pkce_challenge(verifier)


# ── 凭据库（单文件，原子整替）───────────────────────────────────────────────


def credentials_path() -> Path:
    return mflowy_home() / "credentials.json"


@dataclass
class Credentials:
    """凭据单形状：登录/轮换/展示共用，整文件原子替换。"""

    base_url: str
    client_id: str
    access_token: str
    refresh_token: str
    scope: str
    user_id: str | None
    session_id: str | None
    device_name: str | None
    obtained_at: float
    expires_at: float

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Credentials:
        """fail-loud：未知字段 = 损坏/篡改信号，不静默过滤（红线 1）。"""
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise CorruptCredentialsError(
                f"凭据文件 {credentials_path()} 含未知字段 {sorted(unknown)}——疑似损坏或被篡改，请删除该文件后重新 login"
            )
        return cls(**d)  # 缺字段 → TypeError，同为 fail-loud

    @classmethod
    def from_token_response(
        cls,
        base_url: str,
        token: dict,
        *,
        device_name: str | None,
        fallback_scope: str = "",
        prev: Credentials | None = None,
    ) -> Credentials:
        """token 端点响应 → 凭据（登录与轮换共用的单源构造）。

        claims 缺失时：轮换路径（prev 在场）回退旧凭据对应字段，登录路径回退
        请求 scope（fallback_scope）；过期时刻以 JWT ``exp`` 为准（服务端时钟真源）。
        """
        claims = jwt_payload(token["access_token"])
        return cls(
            base_url=base_url,
            client_id=CLIENT_ID,
            access_token=token["access_token"],
            refresh_token=token["refresh_token"],
            scope=token.get("scope") or (prev.scope if prev else fallback_scope),
            user_id=claims.get("sub", prev.user_id if prev else None),
            session_id=claims.get("session_id", prev.session_id if prev else None),
            device_name=device_name if device_name is not None else (prev.device_name if prev else None),
            obtained_at=time.time(),
            expires_at=float(claims.get("exp", time.time() + token.get("expires_in", 900))),
        )

    def summary(self, status: str) -> dict:
        """login 返回摘要：JWT claims 解码展示（不验签）。"""
        return {
            "status": status,
            "base_url": self.base_url,
            "user_id": self.user_id,
            "scopes": self.scope.split(),
            "access_token_expires_at": datetime.fromtimestamp(self.expires_at, timezone.utc).isoformat(),
            "device_session_id": self.session_id,
            "device_name": self.device_name,
            "credentials_path": str(credentials_path()),
        }


def jwt_payload(token: str) -> dict:
    """解码 JWT payload 段（仅展示用，不验签——资源侧统一验）。"""
    part = token.split(".")[1]
    part += "=" * (-len(part) % 4)
    return json.loads(base64.urlsafe_b64decode(part))


def _load() -> Credentials | None:
    """读凭据：缺失 = None（未登录）；损坏 = raise（不与未登录静默合并，红线 1）。"""
    path = credentials_path()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise CorruptCredentialsError(f"凭据文件 {path} 已损坏（非法 JSON: {e}）——请删除该文件后重新 login") from e
    if not isinstance(data, dict):
        raise CorruptCredentialsError(f"凭据文件 {path} 形状损坏（顶层应为 JSON 对象）——请删除后重新 login")
    return Credentials.from_dict(data)


def _store(creds: Credentials) -> None:
    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    write_text_atomic(path, json.dumps(asdict(creds), ensure_ascii=False, indent=2), mode=0o600)  # tmp 自诞生即 0600
    path.chmod(0o600)  # 幂等纠偏（外部改动过权限时拉回）


def _clear() -> None:
    credentials_path().unlink(missing_ok=True)


def _credentials_lock(seconds: float = _CREDENTIALS_LOCK_SECONDS):
    """刷新/落盘临界区互斥——委派共享锁层 ``lock_file``。

    轮换竞态会触发服务端复用检测（全端下线），所以刷新与落盘必须互斥。锁文件是
    ``credentials.json.lock``；等待上限与租约同为 ``seconds``。临界区里只有一次 HTTP
    调用、不续期——正常刷新远小于这个时长；超过它的在途刷新是已知边界，说明见
    ``_CREDENTIALS_LOCK_SECONDS``。
    """
    return lock_file(credentials_path(), lease=seconds, wait=seconds)


# ── HTTP transport（JSON 体；测试缝 = 模块级单点）────────────────────────────


def _http_json(url: str, payload: dict | None = None, *, method: str | None = None, timeout: float = 30.0) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"  # 契约：JSON 体，非 RFC 6749 form
    req = urllib.request.Request(url, data=data, headers=headers, method=method or ("POST" if data else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {}
        raise OAuthHttpError(
            url, e.code, str(parsed.get("error", "unknown")), str(parsed.get("error_description", body[:200]))
        ) from e


def resolve_base_url(base_url: str | None) -> str:
    """平台地址解析链：显式传参 > ``MFLOWY_BASE_URL`` env > 本地 NodePort 缺省。

    公开单源——auth（login/token）与 model 域平台 client（#157 决议：与 auth
    同链同缺省，不另立 PLATFORM var）共用；两处各写一份 = 同一事实两处定义。
    """
    return base_url or os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL


def _resolve_scope(base_url: str, scopes: list[str] | str | None) -> str:
    """缺省（None）拉服务端 scope 目录全集（单源：目录真源在服务端）；显式传参原样上送。

    显式空（``[]``/``""``）是明确的收窄意图，静默回退全集 = 静默改写语义（红线 1）——拒绝。
    """
    if scopes is not None:
        if not scopes:
            raise ValueError("scopes 显式为空——拒绝以空 scope 发起授权（收窄请至少给一项；缺省全集传 None）")
        return scopes if isinstance(scopes, str) else " ".join(scopes)
    meta = _http_json(f"{base_url}/.well-known/oauth-authorization-server")
    supported = meta.get("scopes_supported")
    if not supported:
        raise RuntimeError(f"{base_url} 元数据缺少 scopes_supported——无法确定缺省 scope，请显式传 scopes")
    return " ".join(supported)


def _token_request(base_url: str, payload: dict) -> dict:
    return _http_json(f"{base_url}/oauth/token", payload)


def _callback_handler(state: str, result: dict, done: threading.Event) -> type[BaseHTTPRequestHandler]:
    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != _CALLBACK_PATH:
                self.send_error(404)
                return
            query = dict(urllib.parse.parse_qsl(parsed.query))
            if query.get("error"):
                result["error"] = query["error"]
            elif query.get("state") == state and query.get("code"):
                result["code"] = query["code"]
            # 其余（state 不符/既无 code 又无 error）：不记录——login 侧以无 code 判串台
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            ok = "code" in result
            self.wfile.write(
                ("mflowy 登录成功，可关闭此页。" if ok else "mflowy 登录未完成，可关闭此页后重试。").encode("utf-8")
            )
            done.set()

        def log_message(
            self, format: str, *args: object
        ) -> None:  # 回调页非诊断面，静默（签名对齐 BaseHTTPRequestHandler）
            pass

    return CallbackHandler


def login(
    *,
    base_url: str | None = None,
    scopes: list[str] | str | None = None,
    timeout_seconds: int = 300,
    force: bool = False,
    device_name: str | None = None,
) -> dict:
    """登录 mflowy 平台：PKCE + 本机浏览器授权 + loopback 回调 + 凭据原子落盘。

    幂等：本地已有同环境凭据（refresh 在）→ 直接返回 ``already_logged_in`` 摘要，
    不弹浏览器；``force=True`` 强制重走授权。返回 ``logged_in``/``already_logged_in``
    身份摘要（user_id/scopes/过期时间/设备名/凭据路径）。

    拉不起浏览器（headless / SSH）不报错：授权链接打到终端，回调服务继续等到超时——在
    任意有浏览器的设备上打开链接、``timeout_seconds`` 内完成即可。回调地址是本机回环端口，
    浏览器所在设备须能回连它：同机直接打开；远程先把本机端口转过去（如
    ``ssh -L <port>:127.0.0.1:<port>``）再打开。

    失败面（fail-loud）：``LoginDenied``（consent 拒绝）/ ``StateMismatch``（回调
    串台）/ ``TimeoutError``（等待授权超时——含手动授权窗口）/ ``OAuthHttpError``（端点非 2xx）。
    """
    base = resolve_base_url(base_url)
    try:
        existing = _load()
    except CorruptCredentialsError as e:
        logger.warning("凭据文件损坏，将重新授权覆写：%s", e)
        existing = None
    if existing is not None and existing.base_url != base:
        logger.warning("切换平台环境：%s → %s，旧环境凭据将被覆写", existing.base_url, base)
    elif not force and existing is not None and existing.base_url == base and existing.refresh_token:
        return existing.summary("already_logged_in")

    scope = _resolve_scope(base, scopes)
    verifier, challenge = pkce_pair()
    state = secrets.token_urlsafe(32)
    device = device_name or f"{platform.node()} ({platform.system()})"

    result: dict[str, Any] = {}
    done = threading.Event()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _callback_handler(state, result, done))
    port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}{_CALLBACK_PATH}"
    authorize_url = f"{base}/oauth/authorize?" + urllib.parse.urlencode(
        {
            "response_type": "code",
            "client_id": CLIENT_ID,
            "redirect_uri": redirect_uri,
            "scope": scope,
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "device_name": device,
        }
    )

    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        # 终端打印授权链接（#243 CLI login，stderr 通道：stdout 是业务数据）。拉起来了 → INFO 留痕；
        # 拉不起来（headless / SSH / webbrowser 自己抛异常）不报错——链接与指引打进 WARNING，回调服务照常等：
        # 在任意有浏览器的设备上打开链接、超时前完成即可；回调地址是本机回环端口，浏览器所在设备须能回连它
        # （同机直接开；远程先把本机端口转过去）。等待时限从拉起调用返回后起算（文本浏览器会阻塞到退出）
        failure: str | None = None
        try:
            opened = webbrowser.open(authorize_url)
        except Exception as e:  # 失败面不止返回 False（如畸形 $BROWSER 在切词处抛）——一律转手动授权
            opened, failure = False, f"{type(e).__name__}: {e}"
        if opened:
            logger.info("授权链接：%s", authorize_url)
        else:
            logger.warning(
                "本机拉不起浏览器%s——改为手动授权：请在有浏览器的设备上打开下面的授权链接（%ss 内完成）。\n"
                "  %s\n"
                "回调地址是本机回环 %s，浏览器所在设备须能回连它：同机直接打开；远程先把本机端口转过去"
                "（如 ssh -L %d:127.0.0.1:%d）再打开",
                f"（{failure}）" if failure else "",
                timeout_seconds,
                authorize_url,
                redirect_uri,
                port,
                port,
            )
        if not done.wait(timeout_seconds):
            raise TimeoutError(f"等待浏览器完成授权超时（{timeout_seconds}s）：请重试 login；已记住的同意会直接通过")
    finally:
        server.shutdown()
        server.server_close()

    if result.get("error"):
        raise LoginDenied(f"用户在授权页拒绝了本次登录（error={result['error']}）")
    if "code" not in result:
        raise StateMismatch("loopback 回调 state 不符——疑似回调串台，请重试 login")

    token = _token_request(
        base,
        {
            "grant_type": "authorization_code",
            "code": result["code"],
            "code_verifier": verifier,
            "client_id": CLIENT_ID,
            "redirect_uri": redirect_uri,
        },
    )
    creds = Credentials.from_token_response(base, token, device_name=device, fallback_scope=scope)
    with _credentials_lock():
        _store(creds)
    logger.info("login 完成：user_id=%s scope=%s", creds.user_id, creds.scope)
    return creds.summary("logged_in")


def ensure_access_token(base_url: str | None = None, *, force: bool = False) -> str:
    """取效 access token：未过期直返；过期 → 持锁 → 双检 → refresh grant。

    refresh 为轮换制（每次返回新 refresh token，旧值立即作废）——整文件原子替换，
    且临界区持文件锁：并发二次提交旧值会触发服务端复用检测（账号全端下线）。

    ``force``（#157 决议，平台 client 401 强刷用）：绕过未过期快路径直接走锁内
    刷新——服务端已判 token 无效（本地时钟漂移/服务端吊销）时，本地 exp 判断不可信。
    例外：等锁期间凭据已被并发轮换（access token 变了）则直接复用新值，不空刷。

    失败面：无凭据 / 环境不符 / refresh 失效 → ``LoginRequiredError``（invalid_grant
    时已清本地凭据，文案含全端下线风险提示）；端点其他错误 → ``OAuthHttpError``。
    """
    creds = _load()
    if creds is None:
        raise LoginRequiredError(_NOT_LOGGED_IN)
    if base_url is not None and base_url != creds.base_url:
        raise LoginRequiredError(f"本地凭据属于 {creds.base_url}，与请求环境 {base_url} 不符——请用对应环境重新 login")
    if not force and time.time() < creds.expires_at - _EXPIRY_SKEW_SECONDS:
        return creds.access_token
    stale_access = creds.access_token

    with _credentials_lock():
        creds = _load()  # 双检：等锁期间他人已刷新则直接复用
        if creds is None:
            raise LoginRequiredError(_NOT_LOGGED_IN)
        if not force and time.time() < creds.expires_at - _EXPIRY_SKEW_SECONDS:
            return creds.access_token
        if force and creds.access_token != stale_access:
            return creds.access_token  # 并发轮换已发生——新 token 即所求，不空刷
        try:
            token = _token_request(
                creds.base_url,
                {
                    "grant_type": "refresh_token",
                    "refresh_token": creds.refresh_token,
                    "client_id": creds.client_id,
                },
            )
        except OAuthHttpError as e:
            if e.error == "invalid_grant":
                _clear()
                raise LoginRequiredError(
                    "登录凭据已失效（invalid_grant），本地凭据已清除，请重新调用 login。"
                    "若非本人操作：refresh 复用会触发平台复用检测导致账号全端下线，"
                    "请到平台 /account 检查已登录设备列表。"
                ) from e
            raise
        rotated = Credentials.from_token_response(creds.base_url, token, device_name=None, prev=creds)
        _store(rotated)
        logger.info("token 已轮换：user_id=%s", rotated.user_id)
        return rotated.access_token
