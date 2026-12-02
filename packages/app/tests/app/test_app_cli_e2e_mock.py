"""``e2e_mock``：app 包定义的 CLI 工具经 CLI 入口的行为（系统 e2e 设计 #232）。

进程内 ``cli_main(argv)``：真注册表 → 旗标编译 → 分发 → 输出契约 / fail-loud 退出码。
领域层接口按 adapter 缝替换——节点目录（``fake_plugins``）、平台 client
（``tools._platform_client``）、平台登录（``utils.auth.login``）；追踪观察面的被查状态
用 tmp sqlite 真库（输入 / 状态受控）。不绑定任务的工具入参落包级 conftest（两类用例同读）
或用例内联，同为单源（#263 裁定）。每个工具至少一条正常路径 + 一条关键失败路径。
"""

import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.e2e_mock


def _seed_catalog(fake_plugins, namespace):
    """伪目录：``namespace`` 组一个桩节点 + clean 组一个节点（可选分组清单随报的断言用——节点名无关）。"""
    fake_plugins.setdefault(namespace, {})["stub"] = lambda: None
    fake_plugins.setdefault("clean", {})["drop_missing_rows"] = lambda: None


@pytest.fixture
def tracking_store(tmp_path, monkeypatch, seed_tracking):
    """追踪观察面的被查状态：tmp sqlite 真库（全局 client 缓存随库切换）。"""
    import mlflow
    from mflowy.app import tools

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(tools, "_client", None)
    mlflow.set_tracking_uri(uri)
    return seed_tracking(mlflow.MlflowClient(), tmp_path / "arts", name="e2e_mock_exp")


class _FakePlatform:
    """平台 client 替身（adapter 缝 ``tools._platform_client``）：记录调用面、按剧本回放。"""

    def __init__(self):
        self.calls = []
        self.job_status = "Running"
        self.logs = "line-1\nline-2"

    def get_experiment(self, experiment_id):
        self.calls.append(("get_experiment", experiment_id))
        return SimpleNamespace(id=experiment_id)

    def create_experiment(self, name, desc=""):
        self.calls.append(("create_experiment", name, desc))
        return SimpleNamespace(id="exp-new-1")

    def list_files(self, experiment_id, mount_type="", prefix=""):
        return []

    def get_job(self, job_id):
        self.calls.append(("get_job", job_id))
        return SimpleNamespace(id=job_id, status=self.job_status)

    def get_job_logs(self, job_id, tail_lines):
        self.calls.append(("get_job_logs", tail_lines))
        return self.logs

    def get_download_url(self, experiment_id, mount_type, filename):
        self.calls.append(("get_download_url", experiment_id, mount_type, filename))
        return f"s3://bucket/{filename}", SimpleNamespace(size=1)


@pytest.fixture
def fake_platform(monkeypatch):
    from mflowy.app import tools

    fake = _FakePlatform()
    monkeypatch.setattr(tools, "_platform_client", lambda: fake)
    return fake


@pytest.fixture
def fake_download(monkeypatch, tmp_path):
    """下载段替身：把预置 zip 写到目标路径（S3 段不属 CLI 层测试面）。"""

    def _stage(files: dict[str, bytes]) -> None:
        zip_path = tmp_path / "payload.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for name, content in files.items():
                zf.writestr(name, content)
        monkeypatch.setattr(
            "mflowy.model.job_provider.platform_client.download_presigned",
            lambda url, dest, **kw: dest.write_bytes(zip_path.read_bytes()),
        )

    return _stage


# ── mflowy --help（发现面）与跨工具的 fail-loud 家族 ─────────────────────────


def test_bare_help_lists_core_tools_in_domain_groups(cli_main):
    """``mflowy --help`` 真源全表：核心工具在场、四个域分组标签齐全（词表 = 运行期目录的同型断言）。"""
    result = cli_main("--help")

    assert result.rc == 0
    for name in ("list_nodes", "modeling", "data_load_or_start", "bo_ask", "login"):
        assert name in result.out, f"分组清单缺 {name}"
    for label in ("平台", "数据清洗域", "建模域", "BO 推荐域"):
        assert f"{label}（" in result.out, f"分组清单缺分组 {label}"


def test_unknown_tool_exits_one_with_candidates(cli_main):
    result = cli_main("no-such-tool")

    assert result.rc == 1
    assert "Unknown tool" in result.err
    assert "list_nodes" in result.err  # 候选清单随报


# ── file_hash ──────────────────────────────────────────────────────────────


def test_file_hash_returns_fingerprint_json(cli_main, hashed_file):
    result = cli_main("file_hash", "--path", str(hashed_file.path))

    assert result.rc == 0
    assert result.json() == {
        "path": str(hashed_file.path),
        "sha256": hashed_file.sha256,
        "size_bytes": hashed_file.size_bytes,
    }


def test_file_hash_missing_path_exits_one(cli_main):
    result = cli_main("file_hash", "--path", "/no/such/file.bin")

    assert result.rc == 1
    # #288：单前缀——异常文案不自带「错误:」，前缀归 runner 回显单源
    assert result.err.strip() == "Error: 文件不存在: /no/such/file.bin"
    assert result.out == ""  # 业务数据通道不被污染


# ── list_nodes ─────────────────────────────────────────────────────────────


def test_list_nodes_filters_by_namespace_flag(cli_main, fake_plugins, list_nodes_ns):
    _seed_catalog(fake_plugins, list_nodes_ns)

    result = cli_main("list_nodes", "--namespace", list_nodes_ns)

    assert result.rc == 0
    assert [ns["namespace"] for ns in result.json()] == [list_nodes_ns]


def test_list_nodes_kwargs_json_escape_hatch(cli_main, fake_plugins, list_nodes_ns):
    _seed_catalog(fake_plugins, list_nodes_ns)

    result = cli_main("list_nodes", "--kwargs-json", '{"namespace": "clean"}')

    assert result.rc == 0
    assert [ns["namespace"] for ns in result.json()] == ["clean"]


def test_list_nodes_unknown_namespace_exits_one_with_options(cli_main, fake_plugins, list_nodes_ns):
    _seed_catalog(fake_plugins, list_nodes_ns)

    result = cli_main("list_nodes", "--namespace", "nope")

    assert result.rc == 1
    assert "not found" in result.err
    assert "'clean'" in result.err and f"'{list_nodes_ns}'" in result.err  # 可选 namespace 随报


def test_named_flag_and_kwargs_json_same_key_exits_two(cli_main, fake_plugins, list_nodes_ns):
    _seed_catalog(fake_plugins, list_nodes_ns)

    result = cli_main("list_nodes", "--namespace", list_nodes_ns, "--kwargs-json", '{"namespace": "clean"}')

    assert result.rc == 2
    assert "参数来源冲突" in result.err


# ── get_node_info ──────────────────────────────────────────────────────────


def test_get_node_info_returns_node_schema(cli_main, node_info_target):
    result = cli_main("get_node_info", "--namespace", node_info_target.namespace, "--node-name", node_info_target.node)

    assert result.rc == 0
    info = result.json()
    assert info["key"] == node_info_target.key
    assert "source" in info["parameters_schema"]["required"]


def test_get_node_info_missing_extra_reports_unavailable(cli_main, monkeypatch):
    """读得到但导不进（import 失败）：结构化降级——available=false + 原生原因 + 所需 extra，
    不出参数 schema；原因原生透传，不拼装安装句（#261/#273）。节点目录经 adapter 缝
    （``_DEFAULT_CATALOG``）替换：条目元数据照常（requires 由它出），只让节点读不进。"""
    import mflowy.driver.discover as discover_mod

    real = discover_mod._DEFAULT_CATALOG

    def _unreadable(key):
        raise ModuleNotFoundError("No module named 'sklearn'", name="sklearn")

    monkeypatch.setattr(
        discover_mod,
        "_DEFAULT_CATALOG",
        SimpleNamespace(
            node=_unreadable, edge=real.edge, find_edge=real.find_edge, list_all=real.list_all, entry=real.entry
        ),
    )

    result = cli_main("get_node_info", "--namespace", "model", "--node-name", "MLP")

    assert result.rc == 0
    info = result.json()
    assert info["available"] is False
    assert info["reason"] == "No module named 'sklearn'"
    assert info["requires"] == "local"
    assert "parameters_schema" not in info


def test_get_node_info_unknown_node_exits_one_with_available(cli_main):
    result = cli_main("get_node_info", "--namespace", "model", "--node-name", "NoSuchModule")

    assert result.rc == 1
    assert "Available" in result.err  # 词表 miss 带 Available 清单原音透传


# ── get_experiment / get_run（mlflow 观察面）─────────────────────────────────


def test_get_experiment_returns_dashboard_with_run_directory(cli_main, tracking_store):
    result = cli_main("get_experiment", "--experiment-id", tracking_store.exp_id)

    assert result.rc == 0
    out = result.json()
    assert out["experiment_id"] == tracking_store.exp_id
    assert out["name"] == "e2e_mock_exp"
    assert sorted(r["run_id"] for r in out["runs"]) == sorted([tracking_store.rf, tracking_store.xgb])
    assert {r["node"] for r in out["runs"]} == {"model__RF", "model__XGB"}
    assert {r["status"] for r in out["runs"]} == {"FINISHED"}


def test_get_experiment_filter_steps_keeps_one_node(cli_main, tracking_store):
    result = cli_main("get_experiment", "--experiment-id", tracking_store.exp_id, "--filter-steps", '["model__RF"]')

    assert result.rc == 0
    assert [r["run_id"] for r in result.json()["runs"]] == [tracking_store.rf]


def test_get_experiment_unknown_id_exits_one(cli_main, tracking_store):
    result = cli_main("get_experiment", "--experiment-id", "999999")

    assert result.rc == 1
    assert "999999" in result.err


def test_get_run_returns_params_metrics_and_artifacts(cli_main, tracking_store):
    result = cli_main("get_run", "--run-id", tracking_store.rf)

    assert result.rc == 0
    out = result.json()
    assert out["info"]["run_id"] == tracking_store.rf
    assert out["data"]["params"]["n_estimators"] == "30"
    assert out["data"]["metrics"]["f1"] == 0.9
    assert out["data"]["tags"]["mflowy.node"] == "model__RF"
    assert [Path(a["path"]).name for a in out["artifacts"]] == ["notes.txt"]
    assert Path(out["artifacts"][0]["path"]).is_file()  # 工件路径是可直接访问的本地路径


def test_get_run_unknown_id_exits_one(cli_main, tracking_store):
    missing = "0" * 32

    result = cli_main("get_run", "--run-id", missing)

    assert result.rc == 1
    assert missing in result.err  # 被查 id 随报


# ── sessions_gc ────────────────────────────────────────────────────────────


def test_sessions_gc_dry_run_lists_stale_sessions(cli_main, tmp_path, stale_sessions):
    stale = stale_sessions(tmp_path)

    result = cli_main("sessions_gc", "--root", str(tmp_path), "--ttl-days", "30")

    assert result.rc == 0
    out = result.json()
    assert out["scanned_roots"] == [str(tmp_path)]
    assert [e["session_id"] for e in out["would_delete"]] == [stale.stale]
    assert (tmp_path / stale.stale).is_dir()  # 缺省只列不删（安全缺省）


def test_sessions_gc_no_dry_run_deletes_stale_only(cli_main, tmp_path, stale_sessions):
    stale = stale_sessions(tmp_path)

    result = cli_main("sessions_gc", "--root", str(tmp_path), "--no-dry-run")

    assert result.rc == 0
    assert [e["session_id"] for e in result.json()["deleted"]] == [stale.stale]
    assert not (tmp_path / stale.stale).exists()
    assert (tmp_path / stale.fresh).is_dir()


def test_sessions_gc_non_integer_ttl_is_usage_error(cli_main, tmp_path):
    result = cli_main("sessions_gc", "--root", str(tmp_path), "--ttl-days", "soon")

    assert result.rc == 2
    assert "--ttl-days" in result.err


# ── login ──────────────────────────────────────────────────────────────────


def test_login_delegates_flags_to_auth(cli_main, monkeypatch):
    from mflowy.utils import auth

    seen = {}

    def fake_login(**kwargs):
        seen.update(kwargs)
        return {"status": "logged_in", "device_name": kwargs["device_name"]}

    monkeypatch.setattr(auth, "login", fake_login)

    result = cli_main("login", "--base-url", "http://platform.local", "--force", "--device-name", "box")

    assert result.rc == 0
    assert result.json() == {"status": "logged_in", "device_name": "box"}
    assert seen == {
        "base_url": "http://platform.local",
        "scopes": None,
        "timeout_seconds": 300,
        "force": True,
        "device_name": "box",
    }


def test_login_refused_exits_one(cli_main, monkeypatch):
    from mflowy.utils import auth

    def refused(**kwargs):
        raise RuntimeError("授权被拒绝")

    monkeypatch.setattr(auth, "login", refused)

    result = cli_main("login")

    assert result.rc == 1
    assert "授权被拒绝" in result.err


# ── ensure_platform_experiment ─────────────────────────────────────────────


def test_ensure_platform_experiment_query_mode_reports_existing(cli_main, fake_platform):
    result = cli_main("ensure_platform_experiment", "--platform-experiment-id", "exp-7")

    assert result.rc == 0
    assert result.json() == {
        "platform_experiment_id": "exp-7",
        "files": {"uploaded": [], "updated": [], "skipped": []},
        "inheritable": [],
    }
    assert fake_platform.calls == [("get_experiment", "exp-7")]


def test_ensure_platform_experiment_create_mode_names_experiment(cli_main, fake_platform):
    result = cli_main("ensure_platform_experiment", "--name", "新平台实验", "--desc", "首轮")

    assert result.rc == 0
    assert result.json()["platform_experiment_id"] == "exp-new-1"
    assert fake_platform.calls == [("create_experiment", "新平台实验", "首轮")]


def test_ensure_platform_experiment_id_with_name_conflicts(cli_main, fake_platform):
    result = cli_main("ensure_platform_experiment", "--platform-experiment-id", "exp-7", "--name", "新平台实验")

    assert result.rc == 1
    assert "参数来源冲突" in result.err
    assert fake_platform.calls == []  # 拒绝在前，不触平台


def test_ensure_platform_experiment_without_id_or_name_exits_one(cli_main, fake_platform):
    result = cli_main("ensure_platform_experiment")

    assert result.rc == 1
    assert "name 必填" in result.err


# ── get_platform_job_logs ──────────────────────────────────────────────────


def test_get_platform_job_logs_returns_merged_status_view(cli_main, fake_platform):
    result = cli_main("get_platform_job_logs", "--job-id", "job-1", "--tail-lines", "50")

    assert result.rc == 0
    assert result.json() == {
        "job_id": "job-1",
        "status": "Running",
        "terminal": False,
        "tail_lines": 50,
        "logs": "line-1\nline-2",
    }


def test_get_platform_job_logs_out_of_range_tail_rejected_locally(cli_main, fake_platform):
    result = cli_main("get_platform_job_logs", "--job-id", "job-1", "--tail-lines", "0")

    assert result.rc == 1
    assert "tail_lines 须在 1–10000" in result.err
    assert fake_platform.calls == []  # 越界本地拒绝，不发出请求


# ── download_platform_job_artifacts ────────────────────────────────────────


def test_download_platform_job_artifacts_lands_job_dir(cli_main, fake_platform, fake_download, tmp_path):
    sink = tmp_path / "downloaded"
    sink.mkdir()
    fake_download({"mlflow.db": b"db", "plots/a.png": b"png"})

    result = cli_main(
        "download_platform_job_artifacts",
        "--job-id",
        "job-1",
        "--platform-experiment-id",
        "exp-1",
        "--target-dir",
        str(sink),
    )

    assert result.rc == 0
    assert result.json() == {
        "job_id": "job-1",
        "platform_experiment_id": "exp-1",
        "local_task_dir": str(sink / "job-1"),
        "file_count": 2,
        "mlflow_db": str(sink / "job-1" / "mlflow.db"),
    }
    assert (sink / "job-1" / "plots" / "a.png").is_file()
    assert fake_platform.calls == [("get_download_url", "exp-1", "outputs", "job-1.zip")]


def test_download_platform_job_artifacts_missing_target_dir_exits_one(cli_main, fake_platform, tmp_path):
    result = cli_main(
        "download_platform_job_artifacts",
        "--job-id",
        "job-1",
        "--platform-experiment-id",
        "exp-1",
        "--target-dir",
        str(tmp_path / "absent"),
    )

    assert result.rc == 1
    assert "target_dir 不存在" in result.err
    assert fake_platform.calls == []  # 本地预检在前，不触平台
