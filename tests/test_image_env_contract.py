"""镜像 ENV 契约（docker/Dockerfile 运行时阶段，#161 / #276）。

镜像把任务锚与追踪库都钉在 /user-data/workspace——镜像内所有产物落任务目录（pack 进 outputs zip）；
遥测烧 off——镜像缺省部署在无网环境。Dockerfile 改了这几项、调用方契约（jobwrap / 远程 provider /
e2e_remote 冒烟载荷）却没跟上，就在这里红。"""

import re
from pathlib import Path

_DOCKERFILE = Path(__file__).resolve().parents[1] / "docker" / "Dockerfile"


def _runtime_env() -> dict[str, str]:
    """运行时阶段的 ENV 块（续行拼回一行；只认 ``KEY=value`` 形态）。"""
    text = _DOCKERFILE.read_text(encoding="utf-8")
    runtime = text.split("FROM python:3.12-slim-bookworm\n", 1)[1]  # 第二个 FROM（无 AS 后缀）= 运行时阶段
    match = re.search(r"^ENV ((?:.*\\\n)*.*)$", runtime, flags=re.M)
    assert match is not None, "运行时阶段没有 ENV 块"
    block = match.group(1)
    return {k: v.strip('"') for k, v in re.findall(r"(\w+)=(\"[^\"]*\"|\S+)", block.replace("\\\n", " "))}


def test_image_pins_the_task_anchor_and_its_default_db():
    """``MLFLOW_TRACKING_URI`` 恰是锚推出的默认库串（``sqlite:////<MFLOWY_TASK_DIR>/mlflow.db``）：库与锚同根，
    setup() 的 env 优先分支下默认实验根仍随锚（utils 测试钉），工件进得了 outputs zip。"""
    env = _runtime_env()
    anchor = env["MFLOWY_TASK_DIR"]
    assert anchor == "/user-data/workspace"
    assert env["MLFLOW_TRACKING_URI"] == f"sqlite:///{anchor}/mlflow.db"


def test_image_turns_telemetry_off():
    """镜像缺省部署在无网环境（裁定 2026-12-02）：遥测烧 off，否则每次工具调用都向网关发起注定失败的注册。"""
    assert _runtime_env()["MFLOWY_TELEMETRY"] == "off"
