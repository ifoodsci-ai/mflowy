"""``e2e_remote`` 真跑台公共件的契约钉（不触平台）。

公共件住 app tests conftest：开发环境网关守卫、OTP 登录态落隔离 HOME、marker 注册与缺省选入规则。
这些是测试基础设施自己的行为——错了会让平台链误指生产、或让 ``make test`` 吃到需要平台的用例，
所以钉住。真实平台的链路本体住 ``test_app_cli_e2e_remote.py``（``make e2e-remote`` 选入）。
"""

from __future__ import annotations

import base64
import json
import tomllib
from pathlib import Path

import pytest
from mflowy.utils import auth

_REPO_ROOT = Path(__file__).resolve().parents[4]
_GATEWAY = "http://localhost:30080"


def _fake_jwt(*, sub: str, exp: int) -> str:
    """形状同平台的 JWT（三段 base64url；签名段不验）——``jwt_payload`` 只读中段 claims。"""

    def seg(obj: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()

    return ".".join(
        [seg({"alg": "RS256", "typ": "JWT"}), seg({"sub": sub, "user_id": sub, "exp": exp, "iat": 0}), "sig"]
    )


def _fake_otp_response(*, sub: str = "11111111-2222-3333-4444-555555555555", exp: int = 4_102_444_800) -> dict:
    """平台 OTP 登录响应的形状：``{token(JWT), refresh_token, expires_at, user{id,email…}, message}``。"""
    return {
        "token": _fake_jwt(sub=sub, exp=exp),
        "refresh_token": "66666666-7777-8888-9999-000000000000",
        "expires_at": exp,
        "user": {"id": sub, "email": "e2e@example.dev", "role": "user"},
        "message": "登录成功",
    }


class TestDevGateway:
    """开发环境网关守卫：缺省本地 k3s（回环）；非回环须显式 ``MFLOWY_E2E_PLATFORM_ENV=dev``。"""

    def test_defaults_to_local_k3s(self, resolve_dev_gateway, monkeypatch):
        for key in ("MFLOWY_BASE_URL", "MFLOWY_E2E_PLATFORM_ENV"):
            monkeypatch.delenv(key, raising=False)

        assert resolve_dev_gateway() == _GATEWAY

    def test_refuses_non_loopback_without_dev_declaration(self, resolve_dev_gateway, monkeypatch):
        monkeypatch.setenv("MFLOWY_BASE_URL", "https://platform.example.internal")
        monkeypatch.delenv("MFLOWY_E2E_PLATFORM_ENV", raising=False)

        with pytest.raises(RuntimeError, match="只连开发环境"):
            resolve_dev_gateway()

    @pytest.mark.parametrize("gateway", ["https://dev-cluster.example.internal", "http://127.0.0.2:30080"])
    def test_accepts_non_loopback_with_dev_declaration(self, resolve_dev_gateway, monkeypatch, gateway):
        monkeypatch.setenv("MFLOWY_BASE_URL", gateway)
        monkeypatch.setenv("MFLOWY_E2E_PLATFORM_ENV", "dev")

        assert resolve_dev_gateway() == gateway

    @pytest.mark.parametrize("gateway", ["http://localhost:30080", "http://127.0.0.1:30080", "http://[::1]:30080"])
    def test_loopback_forms_need_no_declaration(self, resolve_dev_gateway, monkeypatch, gateway):
        monkeypatch.setenv("MFLOWY_BASE_URL", gateway)
        monkeypatch.delenv("MFLOWY_E2E_PLATFORM_ENV", raising=False)

        assert resolve_dev_gateway() == gateway

    def test_wrong_declaration_is_refused(self, resolve_dev_gateway, monkeypatch):
        monkeypatch.setenv("MFLOWY_BASE_URL", "https://platform.example.internal")
        monkeypatch.setenv("MFLOWY_E2E_PLATFORM_ENV", "prod")

        with pytest.raises(RuntimeError, match="只连开发环境"):
            resolve_dev_gateway()


class TestSeedCredentials:
    """OTP 登录态 → 隔离 HOME 的 ``~/.mflowy/credentials.json``：产品的凭据单形状（``Credentials``），
    ``login`` 命令的幂等路径与 ``ensure_access_token`` 读的都是它。"""

    def test_writes_product_credential_shape_under_the_given_home(self, seed_credentials, tmp_path):
        home = tmp_path / "home"
        response = _fake_otp_response()

        creds = seed_credentials(home, _GATEWAY, response)

        path = home / ".mflowy" / "credentials.json"
        assert creds.access_token == response["token"] and creds.refresh_token == response["refresh_token"]
        assert creds.base_url == auth.DEFAULT_BASE_URL and creds.user_id == "11111111-2222-3333-4444-555555555555"
        assert creds.expires_at == response["expires_at"]  # 过期时刻以 JWT exp 为准（服务端时钟真源）
        assert creds.client_id == auth.CLIENT_ID
        # 落盘件 = 产品读得回的同一形状（from_dict 对未知字段 fail-loud）+ 秘密文件权限
        assert auth.Credentials.from_dict(json.loads(path.read_text(encoding="utf-8"))) == creds
        assert path.stat().st_mode & 0o777 == 0o600 and path.parent.stat().st_mode & 0o777 == 0o700

    def test_malformed_otp_response_fails_loud(self, seed_credentials, tmp_path):
        with pytest.raises(KeyError):  # 平台响应形状漂移（缺 token / refresh_token）——不静默造一份假凭据
            seed_credentials(tmp_path, _GATEWAY, {"token": _fake_jwt(sub="x", exp=1)})


class TestRedisPasswordLookup:
    """redis 密码查找：显式文件优先；找不到 = 无密码（交由 redis 读码 fail-loud，不在这里猜）。"""

    def test_reads_explicit_file(self, redis_password, monkeypatch, tmp_path):
        source = tmp_path / ".env.redis"
        source.write_text("REDIS_PASSWORD=s3cret\nOTHER=1\n", encoding="utf-8")
        monkeypatch.setenv("MFLOWY_E2E_REDIS_PASSWORD_FILE", str(source))

        assert redis_password() == "s3cret"

    def test_missing_file_means_no_password(self, redis_password, monkeypatch, tmp_path):
        monkeypatch.setenv("MFLOWY_E2E_REDIS_PASSWORD_FILE", str(tmp_path / "absent"))

        assert redis_password() == ""


class TestMarkerContract:
    """``e2e_remote``：pytest 注册的第三个 marker；``make test`` 缺省不选入它（规则单源住 pyproject）。"""

    def test_marker_registered_and_deselected_by_default(self):
        config = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"][
            "ini_options"
        ]
        names = {m.split(":", 1)[0] for m in config["markers"]}

        assert names == {"e2e_mock", "e2e", "e2e_remote"}
        assert config["addopts"] == ["-m", "not e2e and not e2e_remote"]
