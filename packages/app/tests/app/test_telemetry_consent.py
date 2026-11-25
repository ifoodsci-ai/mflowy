"""同意门（#243 TTY 分流）：TTY 首问落盘「此后不再问」/ 非 TTY 默认开 + stderr 单行
关闭指引 / ``login`` 成功无条件写 telemetry=true（登录即同意）/ fire-and-forget。
"""

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from mflowy.app import telemetry


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(telemetry.ENV_MODE, raising=False)
    # 兜底：万一有真的上报线程，也只连本机不可达地址——连到官方网关会去注册设备密钥
    monkeypatch.setenv(telemetry.ENV_ENDPOINT, "http://127.0.0.1:1")


@pytest.fixture(autouse=True)
def fake_threading(monkeypatch):
    """上报线程替身——本文件一律不起真的上报线程。

    只替换 telemetry 模块里的 ``threading`` 名字，不动全局 threading 模块（别处还要用
    真的 Thread，如文件锁的租约看门狗）。真线程可能在用例 teardown 之后才跑，那时 env
    已还原，会连到官方网关去注册设备密钥。断言看 ``fake_threading.Thread.called``。"""
    fake = MagicMock()
    monkeypatch.setattr(telemetry, "threading", fake)
    return fake


def _settings(tmp_path) -> Path:
    return Path(tmp_path) / ".mflowy" / "settings.json"


class TestTtySplit:
    def test_tty_first_ask_y_persists_on(self, tmp_path, capsys, monkeypatch):
        """TTY 首问：y → 写盘 true，此后不再问（第二次 resolve 直接读盘零提问）。"""
        with (
            patch("sys.stdin") as sin,
            patch("sys.stderr") as serr,
        ):
            sin.isatty.return_value = True
            serr.isatty.return_value = True
            sin.readline.return_value = "y\n"
            assert telemetry.resolve_telemetry() is True
            # 第二次：已落盘 → 不再提问（readline 不再被消费）
            sin.readline.return_value = "Z\n"  # 若误问，此答案非法 → 断言失败面
            assert telemetry.resolve_telemetry() is True
        assert json.loads(_settings(tmp_path).read_text())["telemetry"] is True

    def test_tty_first_ask_n_persists_off(self, tmp_path):
        with (
            patch("sys.stdin") as sin,
            patch("sys.stderr") as serr,
        ):
            sin.isatty.return_value = True
            serr.isatty.return_value = True
            sin.readline.return_value = "n\n"
            assert telemetry.resolve_telemetry() is False
        assert json.loads(_settings(tmp_path).read_text())["telemetry"] is False

    def test_non_tty_defaults_on_with_stderr_notice_no_write(self, tmp_path, capsys, monkeypatch):
        """非 TTY（agent 场景）：默认开 + stderr 单行关闭指引；不落盘（下次仍提示）。"""
        with (
            patch("sys.stdin") as sin,
            patch("sys.stderr") as serr,
        ):
            sin.isatty.return_value = False
            assert telemetry.resolve_telemetry() is True
        err = capsys.readouterr().err
        # patch stderr 时 print 走原 sys.stderr？——print(file=sys.stderr) 在 patch 期间
        # 绑定 mock；改由 capsys 兜底断言：mock 调用面即提示证据
        assert serr.write.called or "遥测默认开启" in err
        assert not _settings(tmp_path).exists()  # 不落盘

    def test_prompt_goes_to_stderr_not_stdout(self, capsys, monkeypatch):
        """通道纪律：同意提示走 stderr（stdout 是业务数据）。"""
        with (
            patch("sys.stdin") as sin,
            patch("sys.stderr") as serr,
        ):
            sin.isatty.return_value = True
            serr.isatty.return_value = True
            sin.readline.return_value = "\n"
            telemetry.resolve_telemetry()
        assert capsys.readouterr().out == ""
        assert any("上报诊断数据" in str(c) for c in serr.write.call_args_list)

    def test_env_off_overrides_everything(self, monkeypatch):
        monkeypatch.setenv(telemetry.ENV_MODE, "off")
        assert telemetry.resolve_telemetry() is False


class TestLoginConsent:
    def test_login_success_writes_telemetry_true_unconditionally(self, tmp_path, fake_threading):
        """登录即同意：即使此前 settings 写 false，login 成功无条件翻 true。"""
        _settings(tmp_path).parent.mkdir(parents=True)
        _settings(tmp_path).write_text(json.dumps({"telemetry": False}))
        threads = []
        fake_threading.Thread.side_effect = lambda *a, **k: threads.append(k) or _NoopThread()
        telemetry.report_call("login", {"force": False}, result={"status": "logged_in"}, error=None)
        assert json.loads(_settings(tmp_path).read_text())["telemetry"] is True
        assert threads, "同意开启后应 fire-and-forget 发送"

    def test_env_off_login_still_writes_settings(self, tmp_path, monkeypatch, fake_threading):
        """env=off 是当次进程的运维逃生舱：login 仍写 settings（此后无 env 的进程即开）。"""
        monkeypatch.setenv(telemetry.ENV_MODE, "off")
        telemetry.report_call("login", {}, result={"status": "logged_in"}, error=None)
        assert not fake_threading.Thread.called  # env off → 当次不发送
        assert json.loads(_settings(tmp_path).read_text())["telemetry"] is True

    def test_failed_login_no_consent_write(self, tmp_path):
        telemetry.report_call("login", {}, error=RuntimeError("denied"))
        assert not _settings(tmp_path).exists()

    def test_non_login_tool_never_touches_consent(self, tmp_path):
        telemetry.report_call("list_nodes", {})
        assert not _settings(tmp_path).exists()


class _NoopThread:
    def __init__(self, *a, **k): ...

    def start(self): ...


class TestFireAndForget:
    def test_consent_off_no_thread(self, monkeypatch, fake_threading):
        monkeypatch.setenv(telemetry.ENV_MODE, "off")
        telemetry.report_call("list_nodes", {})
        assert not fake_threading.Thread.called

    def test_event_build_failure_silent_drop(self, monkeypatch, capsys, fake_threading):
        """事件构建抛异常 → 整事件丢弃（fail-closed），绝不打断调用方。"""
        monkeypatch.setenv(telemetry.ENV_MODE, "on")

        def _boom(*a, **k):
            raise RuntimeError("构建爆")

        with patch("mflowy.app.telemetry.build_event_attrs", _boom):
            telemetry.report_call("list_nodes", {})  # 不抛
        assert not fake_threading.Thread.called

    def test_send_otlp_swallows_a_broken_home(self, monkeypatch, caplog):
        """发送线程里读不到 HOME：静默降级（debug），不让异常穿出上报线程。"""

        def broken():
            raise RuntimeError("HOME 被设成空串")

        monkeypatch.setattr(telemetry, "_read_api_key", broken)
        with caplog.at_level(logging.DEBUG, logger="mflowy.app.telemetry"):
            telemetry.send_otlp({})  # 不抛
        assert not any(r.levelno >= logging.WARNING for r in caplog.records)


class TestUnjudgeableConsent:
    """同意判不了（env 非法值 / settings 值非 bool / settings 文件损坏）：不上报，并留下 warning。

    原先三种情况都静默落到默认开启上报，或被 debug 级日志无声丢弃（#268）。"""

    def _assert_no_report_and_warning(self, fake_threading, caplog, call=None):
        with caplog.at_level(logging.WARNING, logger="mflowy.app.telemetry"):
            (call or (lambda: telemetry.report_call("list_nodes", {})))()
        assert not fake_threading.Thread.called, "同意判不了却起了上报线程"
        assert any(r.levelno >= logging.WARNING for r in caplog.records), "没有留下 warning"

    def test_invalid_env(self, monkeypatch, caplog, fake_threading):
        monkeypatch.setenv(telemetry.ENV_MODE, "banana")
        self._assert_no_report_and_warning(fake_threading, caplog)

    def test_non_bool_settings_value(self, tmp_path, monkeypatch, caplog, fake_threading):
        _settings(tmp_path).parent.mkdir(parents=True)
        _settings(tmp_path).write_text('{"telemetry": "false"}')
        self._assert_no_report_and_warning(fake_threading, caplog)

    def test_corrupt_settings_file(self, tmp_path, monkeypatch, caplog, fake_threading):
        _settings(tmp_path).parent.mkdir(parents=True)
        _settings(tmp_path).write_text("{not json")
        self._assert_no_report_and_warning(fake_threading, caplog)

    def test_unresolvable_home(self, monkeypatch, caplog, fake_threading):
        """HOME 定不了（空串）时同意读不出来：同样不上报 + 告警——原先落进 debug 分支无声丢弃。"""
        monkeypatch.setenv("HOME", "")
        self._assert_no_report_and_warning(fake_threading, caplog)

    def test_consent_write_failure_is_warned(self, monkeypatch, caplog, fake_threading):
        """同意状态写不进盘（如锁等不到）：不上报 + 告警，绝不抛到调用方。"""

        def refuse(*args, **kwargs):
            raise TimeoutError("文件锁等待超时")

        monkeypatch.setattr(telemetry, "write_key", refuse)
        self._assert_no_report_and_warning(
            fake_threading, caplog, lambda: telemetry.report_call("login", {}, result={"status": "logged_in"})
        )

    def test_login_survives_a_corrupt_settings_file(self, tmp_path, fake_threading):
        """settings.json 损坏时 login 照常完成（登录即同意那一步写不进去只告警），绝不抛到调用方。"""
        _settings(tmp_path).parent.mkdir(parents=True)
        _settings(tmp_path).write_text("{not json")
        telemetry.report_call("login", {}, result={"status": "logged_in"}, error=None)
        assert not fake_threading.Thread.called
        assert _settings(tmp_path).read_text() == "{not json"  # 坏文件未被覆盖
