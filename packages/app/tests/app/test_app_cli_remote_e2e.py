"""``e2e``（平台绑定）：app 包定义的平台绑定 CLI 工具的真跑（系统 e2e 设计 #232）。

真 ``mflowy`` 子进程 + 真实平台 + 真实登录态（``~/.mflowy/credentials.json``——HOME 不
伪造）。缺省不选入：根 conftest 按 ``MFLOWY_E2E_REMOTE=1`` 选入本模块（缺省展示为
deselected 而非 skip），入口 ``make e2e-remote-tools``。前提不满足即失败，不跳过：

- 已登录——``mflowy login`` 需本机浏览器授权，人工先行；本模块只确认登录态；
- 平台可达（``MFLOWY_BASE_URL``，缺省本机 dev 集群地址）；
- 远程受理段需 ``MFLOWY_PLATFORM_JOB_PRESET`` 指定平台 preset 名（平台侧可变数据，工具面
  无硬编码缺省——未设即提交侧 fail-loud）。

链路：登录态 → 实验就绪（建实验 + 同步生成器脚本，二次幂等）→ 远程受理一次搜索作业
（执行模式钉在子进程 env，不动 settings.json）→ 轮询日志至终态 → outputs zip 在场 →
拉取产物。副作用落在你的平台账号：一个 ``e2e_remote_<时间戳>`` 实验、uploads 下一个
脚本文件、一个作业。
"""

import os
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TypeVar

import pytest
from mflowy.utils.constants import REMOTE_UPLOADS_DIR

E2E_REQUIRES_PLATFORM = True  # 根 conftest 据此缺省反选本模块的 e2e 用例
PLATFORM_BOUND_TOOLS = {
    "login",
    "ensure_platform_experiment",
    "get_platform_job_logs",
    "download_platform_job_artifacts",
}

pytestmark = pytest.mark.e2e

_POLL_TIMEOUT_S = 1800.0  # 作业终态 / outputs zip 在场的等待上限（含镜像拉起）
_POLL_INTERVAL_S = 15.0
_TAIL_LINES = 200
T = TypeVar("T")


@pytest.fixture(scope="module")
def remote(mflowy_cli_factory, tmp_path_factory) -> SimpleNamespace:
    """模块级真跑台：真实 HOME（登录态在位）、cwd 置临时目录；``submit`` 另把执行模式钉在
    子进程 env（remote 受理面，不动 settings.json）。"""
    root = tmp_path_factory.mktemp("remote_stage")
    home = os.environ["HOME"]
    return SimpleNamespace(
        cli=mflowy_cli_factory(root, HOME=home),
        submit=mflowy_cli_factory(root, HOME=home, MFLOWY_JOB_PROVIDER="remote").json,
        root=root,
    )


def _await(probe: Callable[[], T], done: Callable[[T], bool], what: str) -> T:
    """轮询至谓词成立；超时 fail-loud 带最后一次观测。"""
    deadline = time.monotonic() + _POLL_TIMEOUT_S
    while True:
        last = probe()
        if done(last):
            return last
        assert time.monotonic() < deadline, f"{what} {_POLL_TIMEOUT_S:.0f}s 内未就绪：{last}"
        time.sleep(_POLL_INTERVAL_S)


@pytest.fixture(scope="module")
def experiment(remote, example_script) -> SimpleNamespace:
    """建实验 + 同步建模步骤片段引用的生成器脚本（远端名 = uploads 下同名文件）。"""
    script = example_script("iris")
    name = f"e2e_remote_{time.strftime('%Y%m%d_%H%M%S')}"

    out = remote.cli.json(
        "ensure_platform_experiment",
        name=name,
        desc="系统 e2e 设计 #232：平台绑定工具真跑（可弃）",
        files=[str(script)],
    )

    return SimpleNamespace(id=out["platform_experiment_id"], created=out, script=script)


@pytest.fixture(scope="module")
def job(remote, experiment, e2e_steps) -> SimpleNamespace:
    """远程受理一次搜索作业并等到终态 + outputs zip 在场——日志 / 拉取 / 可继承面的共同前置。

    片段 = 本地单源片段换寻址根（容器内 = uploads）；受理即返回，在途观察走
    get_platform_job_logs 轮询。"""
    submitted = remote.submit(
        "hyperparameters_search",
        modeling_steps=e2e_steps("iris", "modeling_steps", root=REMOTE_UPLOADS_DIR),
        name="e2e-remote-hpo",
        desc="系统 e2e 设计 #232：平台绑定工具真跑（可弃）",
        platform_experiment_id=experiment.id,
    )
    job_id = submitted["job_id"]
    view = _await(
        lambda: remote.cli.json("get_platform_job_logs", job_id=job_id, tail_lines=_TAIL_LINES),
        lambda v: bool(v["terminal"]),
        f"job {job_id} 终态",
    )
    _await(
        lambda: remote.cli.json("ensure_platform_experiment", platform_experiment_id=experiment.id)["inheritable"],
        lambda entries: job_id in {entry["job_id"] for entry in entries},
        f"job {job_id} 的 outputs zip",
    )
    return SimpleNamespace(id=job_id, submitted=submitted, view=view)


# ── login ──────────────────────────────────────────────────────────────────


def test_login_confirms_existing_session_without_browser(remote):
    out = remote.cli.json("login", timeout_seconds=5)  # 未登录 = 浏览器流程快败，不挂满缺省 300s

    assert out["status"] == "already_logged_in"
    assert out["user_id"] and out["scopes"] and out["credentials_path"]


# ── ensure_platform_experiment ─────────────────────────────────────────────


def test_ensure_platform_experiment_creates_experiment_and_syncs_files(remote, experiment):
    files = experiment.created["files"]

    assert experiment.id
    assert [f["remote"] for f in files["uploaded"]] == [f"{REMOTE_UPLOADS_DIR}/{experiment.script.name}"]
    assert Path(files["uploaded"][0]["local"]) == experiment.script
    assert files["updated"] == files["skipped"] == []  # 新实验：首同步即全量上传
    assert experiment.created["inheritable"] == []  # outputs 下无可继承 zip


def test_ensure_platform_experiment_resync_is_idempotent(remote, experiment):
    out = remote.cli.json(
        "ensure_platform_experiment", platform_experiment_id=experiment.id, files=[str(experiment.script)]
    )

    assert out["platform_experiment_id"] == experiment.id
    [skipped] = out["files"]["skipped"]
    assert skipped["remote"] == f"{REMOTE_UPLOADS_DIR}/{experiment.script.name}"  # MD5↔etag 全等：零重传
    assert out["files"]["uploaded"] == out["files"]["updated"] == []


def test_ensure_platform_experiment_reports_inheritable_job(remote, experiment, job):
    out = remote.cli.json("ensure_platform_experiment", platform_experiment_id=experiment.id)

    assert {"job_id": job.id, "status": job.view["status"]} in out["inheritable"]  # outputs zip 在场即归属


def test_ensure_platform_experiment_unknown_experiment_exits_one(remote):
    proc = remote.cli("ensure_platform_experiment", "--platform-experiment-id", "no-such-experiment")

    assert proc.returncode == 1
    assert "确认 id 存在或先创建" in proc.stderr  # 404：绝不静默转创建


# ── get_platform_job_logs ──────────────────────────────────────────────────


def test_get_platform_job_logs_polls_job_to_succeeded(remote, job):
    view = job.view

    assert view["status"] == "succeeded", view["logs"][-3000:]  # 远程受理门禁：作业须真跑成功
    assert view["job_id"] == job.id and view["terminal"] is True
    assert view["tail_lines"] == _TAIL_LINES and view["logs"]  # 状态与日志尾合并返回


def test_get_platform_job_logs_unknown_job_exits_one(remote):
    proc = remote.cli("get_platform_job_logs", "--job-id", "no-such-job")

    assert proc.returncode == 1
    assert "失败" in proc.stderr  # job 不存在 404 fail-loud（瞬态仅限 logs 端点）


# ── download_platform_job_artifacts ────────────────────────────────────────


def test_download_platform_job_artifacts_unpacks_job_workspace_idempotently(remote, experiment, job, tmp_path):
    target = tmp_path / "pulled"
    target.mkdir()
    kwargs = {"job_id": job.id, "platform_experiment_id": experiment.id, "target_dir": str(target)}

    out = remote.cli.json("download_platform_job_artifacts", **kwargs)
    again = remote.cli.json("download_platform_job_artifacts", **kwargs)

    assert again == out  # 重拉 = 原子替换，幂等
    assert out["job_id"] == job.id and out["platform_experiment_id"] == experiment.id
    assert out["local_task_dir"] == str(target / job.id) and out["file_count"] > 0
    assert out["mlflow_db"] is not None and Path(out["mlflow_db"]).is_file()  # 追踪库随工作区落盘
