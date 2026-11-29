"""``e2e``：app 包定义的本地可跑 CLI 工具的真跑（系统 e2e 设计 #232）。

真 ``mflowy`` 子进程——可调通、输出契约、落盘工件。平台绑定工具（login / ensure /
logs / download）不对平台测（#263 裁定：平台侧只连开发环境跑镜像冒烟），覆盖面住 ``e2e_mock``
的平台替身。不绑定任务的工具入参落包级 conftest（两类用例同读）或用例内联，同为单源
（#263 裁定）。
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


def test_file_hash_fingerprints_real_file(mflowy_cli, hashed_file):
    out = mflowy_cli.json("file_hash", path=str(hashed_file.path))

    assert out == {"path": str(hashed_file.path), "sha256": hashed_file.sha256, "size_bytes": hashed_file.size_bytes}


# ── list_nodes / get_node_info ─────────────────────────────────────────────


def test_list_nodes_lists_real_catalog(mflowy_cli, node_info_target):
    out = mflowy_cli.json("list_nodes", namespace=node_info_target.namespace)

    assert [ns["namespace"] for ns in out] == [node_info_target.namespace]
    assert node_info_target.key in [node["name"] for node in out[0]["nodes"]]


def test_get_node_info_returns_real_node_schema(mflowy_cli, node_info_target):
    info = mflowy_cli.json("get_node_info", namespace=node_info_target.namespace, node_name=node_info_target.node)

    assert info["key"] == node_info_target.key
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


def test_sessions_gc_lists_then_deletes_real_stale_sessions(mflowy_cli, tmp_path, stale_sessions):
    root = tmp_path / "clean_sessions"
    stale = stale_sessions(root)

    listed = mflowy_cli.json("sessions_gc", root=str(root))

    assert [e["session_id"] for e in listed["would_delete"]] == [stale.stale]
    assert (root / stale.stale).is_dir()  # 缺省只列不删

    swept = mflowy_cli.json("sessions_gc", root=str(root), dry_run=False)

    assert [e["session_id"] for e in swept["deleted"]] == [stale.stale]
    assert not (root / stale.stale).exists()
    assert (root / stale.fresh).is_dir()
