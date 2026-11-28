"""``e2e``：app 包定义的本地可跑 CLI 工具的真跑（系统 e2e 设计 #232）。

真 ``mflowy`` 子进程——可调通、输出契约、落盘工件。平台绑定工具（login / ensure /
logs / download）不对平台测（#263 裁定：平台侧只连开发环境跑镜像冒烟），覆盖面住 ``e2e_mock``
的平台替身。app 工具入参即例内临时状态（不绑定任务的工具
入参落位待裁定——#263 未裁项）；被查状态构造与 ``e2e_mock`` 同形（包级 conftest 公共件）。
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.e2e


@pytest.fixture
def seeded(mflowy_cli, seed_tracking, tmp_path) -> SimpleNamespace:
    """在被查的追踪库里造实验与 run——与子进程同一个库。"""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=mflowy_cli.env["MLFLOW_TRACKING_URI"])
    return seed_tracking(client, tmp_path / "arts", name="e2e_real_exp")


# ── file_hash ──────────────────────────────────────────────────────────────


def test_file_hash_fingerprints_real_file(mflowy_cli, tmp_path):
    target = tmp_path / "data.bin"
    target.write_bytes(b"abc")

    out = mflowy_cli.json("file_hash", path=str(target))

    assert out == {
        "path": str(target),
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "size_bytes": 3,
    }  # sha256("abc") 已知字面量


# ── list_nodes / get_node_info ─────────────────────────────────────────────


def test_list_nodes_lists_real_catalog(mflowy_cli):
    out = mflowy_cli.json("list_nodes", namespace="load")

    assert [ns["namespace"] for ns in out] == ["load"]
    assert "load__csv" in [node["name"] for node in out[0]["nodes"]]


def test_get_node_info_returns_real_node_schema(mflowy_cli):
    info = mflowy_cli.json("get_node_info", namespace="load", node_name="csv")

    assert info["key"] == "load__csv"
    assert "source" in info["parameters_schema"]["required"]


# ── get_experiment / get_run ───────────────────────────────────────────────


def test_get_experiment_dashboards_runs_of_real_store(mflowy_cli, seeded):
    out = mflowy_cli.json("get_experiment", experiment_id=seeded.exp_id)

    assert out["experiment_id"] == seeded.exp_id
    assert out["name"] == "e2e_real_exp"
    assert {(r["run_id"], r["node"], r["status"]) for r in out["runs"]} == {
        (seeded.rf, "model__RF", "FINISHED"),
        (seeded.xgb, "model__XGB", "FINISHED"),
    }


def test_get_run_returns_real_run_with_resolvable_artifact(mflowy_cli, seeded):
    out = mflowy_cli.json("get_run", run_id=seeded.rf)

    assert out["info"]["run_id"] == seeded.rf
    assert out["data"]["params"]["n_estimators"] == "30"
    assert out["data"]["metrics"]["f1"] == 0.9
    [artifact] = out["artifacts"]
    landed = Path(artifact["path"])
    assert landed.is_file() and landed.read_text(encoding="utf-8") == "evidence"  # 路径可直接访问


# ── sessions_gc ────────────────────────────────────────────────────────────


def test_sessions_gc_lists_then_deletes_real_stale_sessions(mflowy_cli, tmp_path, mk_session):
    root = tmp_path / "clean_sessions"
    mk_session(root, "old", days_old=40)
    mk_session(root, "fresh", days_old=1)

    listed = mflowy_cli.json("sessions_gc", root=str(root))

    assert [e["session_id"] for e in listed["would_delete"]] == ["old"]
    assert (root / "old").is_dir()  # 缺省只列不删

    swept = mflowy_cli.json("sessions_gc", root=str(root), dry_run=False)

    assert [e["session_id"] for e in swept["deleted"]] == ["old"]
    assert not (root / "old").exists()
    assert (root / "fresh").is_dir()
