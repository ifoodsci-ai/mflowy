"""``e2e_remote``：平台开发环境链（系统 e2e 设计 #232 / #263 裁定 2026-11-28）。

真 ``mflowy`` 子进程 + 真实平台的**开发环境** + 进程内 ``RemoteExperimentClient``，一条链：

1. ``login`` 命令——确认隔离 HOME 里的登录态（OAuth 幂等路径，不开浏览器）；
2. ``ensure_platform_experiment`` 命令——建平台实验、把冒烟脚本同步到 uploads（二次幂等）；
3. ``platform_client``——提交 ``-h/--help >> ./result.txt`` 镜像冒烟任务、轮询日志、取回
   outputs zip，全部经 client 的方法面断言。

隔离：HOME 是本链自己的临时目录，登录态由测试侧 OTP 引导写入（验收测试账号，见 conftest）——
真实 ``~/.mflowy`` 不被触达；遥测 off；只连开发环境（非回环网关须显式
``MFLOWY_E2E_PLATFORM_ENV=dev``）。前提不满足即失败，不跳过：本地 k3s dev 集群可达 +
redis 容器可读（取验证码）+ 镜像已按被测版本导入（runbook S0.1）+ preset 在列
（``MFLOWY_E2E_PRESET``，缺省 cpu-standard）。副作用落在验收账号：一个 ``e2e_remote_<时间戳>``
实验、uploads 下一个脚本、一个冒烟任务（均可弃）。

缺省不选入（pyproject ``addopts``），入口 ``make e2e-remote``。
"""

from __future__ import annotations

import os
import re
import time
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from mflowy.app.tools import _tool_entry_points  # 注册表唯一消费口——镜像冒烟的期望清单
from mflowy.model.job_provider.platform_client import (
    JOB_TERMINAL_STATUSES,
    PlatformNotFoundError,
    RemoteExperimentClient,
    download_presigned,
)

pytestmark = pytest.mark.e2e_remote

_JOB_TIMEOUT_S = 1800.0  # 冒烟任务终态的等待上限（含镜像拉起）
_OUTPUTS_TIMEOUT_S = 120.0  # 任务终态后 outputs zip 可见的等待上限
_POLL_INTERVAL_S = 10.0
_TAIL_LINES = 200
_UPLOADS = "/user-data/uploads"
_SMOKE_NAME = "image_smoke.sh"

# 镜像冒烟任务载荷（平台 ``sh`` 执行；uploads 只读、无执行位）：mflowy --help 与全部工具 -h 逐条
# 追加到 ./result.txt，末尾把工作区打包到 outputs/{job_id}.zip（与 mflowy-job 的 zip 往返同形）。
# 清单取自镜像内注册表；解释器取 mflowy 入口脚本旁的那个（与 CLI 同一环境，不赌 PATH 上的 python）。
_SMOKE = """#!/bin/sh
# 镜像冒烟任务载荷（e2e_remote，#263 裁定）——全部工具 -h/--help >> ./result.txt
set -u
export MFLOWY_TELEMETRY=off
cd "${MFLOWY_TASK_DIR:-/user-data/workspace}"
echo "== mflowy --help ==" >> ./result.txt
mflowy --help >> ./result.txt 2>&1 || echo "UNEXPECTED: mflowy --help rc=$?" >> ./result.txt
MPY=python; MCLI="$(command -v mflowy || true)"
[ -n "$MCLI" ] && [ -x "${MCLI%/*}/python" ] && MPY="${MCLI%/*}/python"
TOOLS="$("$MPY" -c "from mflowy.app.tools import _tool_entry_points as eps; print(' '.join(sorted(ep.name for ep in eps())))" 2>> ./result.txt)" \\
  || echo "UNEXPECTED: 镜像内注册表读不出" >> ./result.txt
[ -n "$TOOLS" ] || echo "UNEXPECTED: 镜像内工具注册表为空" >> ./result.txt
for t in $TOOLS; do
  echo "== mflowy $t -h ==" >> ./result.txt
  mflowy "$t" -h >> ./result.txt 2>&1 || echo "UNEXPECTED: mflowy $t -h rc=$?" >> ./result.txt
done
mkdir -p /user-data/outputs
zip -qr "/user-data/outputs/${MFLOWY_JOB_ID}.zip" . && echo "image smoke done job=$MFLOWY_JOB_ID"
"""
_SMOKE_HEADER = re.compile(r"^== mflowy (?P<target>\S+) -h ==$", re.MULTILINE)


def _await(probe, done, what: str, *, timeout_s: float):
    """轮询至谓词成立；超时 fail-loud 带最后一次观测。"""
    deadline = time.monotonic() + timeout_s
    while True:
        last = probe()
        if done(last):
            return last
        assert time.monotonic() < deadline, f"{what} {timeout_s:.0f}s 内未就绪：{last}"
        time.sleep(_POLL_INTERVAL_S)


@pytest.fixture(scope="session")
def smoke_script(tmp_path_factory) -> Path:
    """镜像冒烟脚本落 tmp（经 ``ensure_platform_experiment --files`` 同步到 uploads）。"""
    path = tmp_path_factory.mktemp("remote_payload") / _SMOKE_NAME
    path.write_text(_SMOKE, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def experiment(remote_stage, smoke_script) -> SimpleNamespace:
    """建平台实验 + 同步冒烟脚本（创建模式）。"""
    out = remote_stage.cli.json(
        "ensure_platform_experiment",
        name=f"e2e_remote_{time.strftime('%Y%m%d_%H%M%S')}",
        desc="系统 e2e 设计 #232：e2e_remote 平台开发环境链（可弃）",
        files=[str(smoke_script)],
    )
    return SimpleNamespace(id=out["platform_experiment_id"], created=out, script=smoke_script)


@pytest.fixture
def client(remote_stage, monkeypatch) -> RemoteExperimentClient:
    """进程内的平台 client：HOME 切到本链的隔离 HOME——``ensure_access_token`` 读的就是 OTP 引导
    写入的那份登录态（与 ``login`` / ``ensure_platform_experiment`` 子进程读的同一份）。"""
    monkeypatch.setenv("HOME", str(remote_stage.home))
    return RemoteExperimentClient(remote_stage.gateway)


# ── ① login 命令 ───────────────────────────────────────────────────────────


def test_login_confirms_seeded_session_without_browser(remote_stage):
    out = remote_stage.cli.json("login", timeout_seconds=5)  # 未登录 = 浏览器流程快败，不挂满缺省 300s

    assert out["status"] == "already_logged_in"
    assert out["user_id"] == remote_stage.user_id
    assert out["credentials_path"] == str(
        remote_stage.home / ".mflowy" / "credentials.json"
    )  # 隔离 HOME，不是真实 ~/.mflowy
    assert out["base_url"] == remote_stage.gateway


# ── ② ensure_platform_experiment 命令 ──────────────────────────────────────


def test_ensure_platform_experiment_creates_experiment_and_syncs_smoke_script(remote_stage, experiment):
    files = experiment.created["files"]

    assert experiment.id
    assert files["uploaded"] == [{"local": str(experiment.script), "remote": f"{_UPLOADS}/{_SMOKE_NAME}"}]
    assert files["updated"] == files["skipped"] == []  # 新实验：首同步即全量上传
    assert experiment.created["inheritable"] == []  # outputs 下无可继承 zip


def test_ensure_platform_experiment_resync_is_idempotent(remote_stage, experiment):
    out = remote_stage.cli.json(
        "ensure_platform_experiment", platform_experiment_id=experiment.id, files=[str(experiment.script)]
    )

    assert out["platform_experiment_id"] == experiment.id
    assert out["files"]["skipped"] == [
        {"local": str(experiment.script), "remote": f"{_UPLOADS}/{_SMOKE_NAME}"}
    ]  # MD5↔etag 全等：零重传
    assert out["files"]["uploaded"] == out["files"]["updated"] == []


def test_ensure_platform_experiment_unknown_experiment_exits_one(remote_stage):
    proc = remote_stage.cli("ensure_platform_experiment", "--platform-experiment-id", "no-such-experiment")

    assert proc.returncode == 1
    assert "确认 id 存在或先创建" in proc.stderr  # 404：绝不静默转创建


# ── ③ platform_client：提交冒烟任务 → 轮询日志 → outputs zip ───────────────


def _preset_id(client: RemoteExperimentClient) -> str:
    """preset 名 → id（``MFLOWY_E2E_PRESET``，缺省 cpu-standard）：fresh 解析，不命中带候选。"""
    name = os.environ.get("MFLOWY_E2E_PRESET") or "cpu-standard"
    presets = client.list_presets()
    match = [p for p in presets if p.name == name]
    assert match, f"preset {name!r} 不在列——可用：{sorted({p.name for p in presets})}"
    return match[0].id


def test_platform_client_runs_help_smoke_job_and_reads_outputs_zip(client, experiment, tmp_path):
    """client 九方法面里的任务与文件面走真平台：create_job → get_job 轮询至终态 → get_job_logs →
    list_files(outputs) → get_download_url + download_presigned → zip 里的 result.txt 是镜像的 -h/--help。"""
    job = client.create_job("sh", [f"{_UPLOADS}/{_SMOKE_NAME}"], experiment.id, _preset_id(client))

    assert job.id and job.cmd == "sh" and job.args == [f"{_UPLOADS}/{_SMOKE_NAME}"]

    final = _await(
        lambda: client.get_job(job.id),
        lambda j: j.status in JOB_TERMINAL_STATUSES,
        f"冒烟任务 {job.id} 终态",
        timeout_s=_JOB_TIMEOUT_S,
    )
    if final.status != "succeeded":
        pytest.fail(
            f"冒烟任务终态 {final.status}（{final.error_code} {final.error_message}）：\n{client.get_job_logs(job.id, _TAIL_LINES)[-3000:]}"
        )
    logs = client.get_job_logs(job.id, _TAIL_LINES)
    assert f"image smoke done job={job.id}" in logs

    entries = _await(
        lambda: client.list_files(experiment.id, "outputs"),
        lambda found: f"{job.id}.zip" in {e.filename for e in found},
        f"outputs/{job.id}.zip",
        timeout_s=_OUTPUTS_TIMEOUT_S,
    )
    [entry] = [e for e in entries if e.filename == f"{job.id}.zip"]
    assert entry.size > 0

    url, metadata = client.get_download_url(experiment.id, "outputs", entry.filename)
    assert metadata.size == entry.size
    landed = tmp_path / f"{job.id}.zip"
    download_presigned(url, landed)
    with zipfile.ZipFile(landed) as archive:
        result = archive.read("result.txt").decode("utf-8")

    assert "UNEXPECTED" not in result
    assert "== mflowy --help ==" in result and "MFlowy 能力 CLI" in result  # 裸 --help：工具分组清单
    # 每个工具一段：段头 + 紧随的 usage 行；清单与被测版本的注册表逐项一致（镜像未按本分支重建即红）
    assert _SMOKE_HEADER.findall(result) == sorted(ep.name for ep in _tool_entry_points()), (
        "镜像内工具清单与被测版本注册表不一致——镜像未按本分支重建导入？（runbook S0.1）"
    )
    for name in _SMOKE_HEADER.findall(result):
        assert f"usage: mflowy {name} [" in result, name  # 每个工具的 -h 都出了 usage


def test_platform_client_maps_gateway_not_found(client):
    """网关 404 → ``PlatformNotFoundError``（真网关上的错误族映射，不靠 mock 传输层）。id 须是
    合法 UUID：形状不合法的 id 网关在路由层就回 400，到不了 404。"""
    with pytest.raises(PlatformNotFoundError, match="确认 id 存在或先创建"):
        client.get_job(str(uuid.uuid4()))
