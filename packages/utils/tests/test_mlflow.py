"""mflowy.utils.mlflow 工具函数测试"""

import os
from pathlib import Path

import pytest
from mflowy.utils import mlflow as mlflow_util


@pytest.fixture
def tmp_mlflow_db(tmp_path, monkeypatch):
    """临时 sqlite mlflow db，返回 experiment_id；task_dir 一并绑到 tmp（用毕还原）。"""
    from mflowy.utils.path import reset_task_dir, set_task_dir

    db_path = tmp_path / "mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db_path}")
    token = set_task_dir(tmp_path / "anchor.csv")

    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    eid = mlflow.create_experiment("test_exp")
    yield eid
    reset_task_dir(token)


def _create_terminated_run(eid, name, mflowy_step, status="FINISHED"):
    """创建 run 并通过 client 终止（避免 start_run 的 active run 冲突）"""
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    tags = {"mflowy.node": mflowy_step} if mflowy_step else {}
    run = client.create_run(experiment_id=eid, run_name=name, tags=tags)
    rid = run.info.run_id
    client.set_terminated(rid, status)
    return rid


def _create_tagged_run(eid, name, tags, status="FINISHED"):
    """任意 tag 的 run（通用查询的领域无关面：tag 名由调用方给）。"""
    from mlflow.tracking import MlflowClient

    run = MlflowClient().create_run(experiment_id=eid, run_name=name, tags=tags)
    MlflowClient().set_terminated(run.info.run_id, status)
    return run.info.run_id


class TestSearchFinishedRunsByTag:
    """utils 只留领域无关的通用查询：tag 名与前缀由调用方给，键不拆、命名空间不认
    （model 族的包装住 model 域 step_options）。"""

    def test_returns_tag_value_to_run_id_filtered_by_prefix(self, tmp_mlflow_db):
        eid = tmp_mlflow_db
        a = _create_tagged_run(eid, "a", {"owner": "team.x"})
        _create_tagged_run(eid, "b", {"owner": "team.y"})
        _create_tagged_run(eid, "c", {"owner": "user.z"})
        _create_tagged_run(eid, "d", {"owner": "team.dead"}, status="FAILED")  # 非 FINISHED 不取

        result = mlflow_util.search_finished_runs_by_tag(eid, tag="owner", prefix="team.")
        assert result == {"team.x": a, "team.y": result["team.y"]}  # 键 = tag 原值，不拆

    def test_keys_are_verbatim_node_keys_not_split(self, tmp_mlflow_db):
        eid = tmp_mlflow_db
        _create_terminated_run(eid, "XGB", "model__XGB", "FINISHED")
        _create_terminated_run(eid, "loader", "model__loader", "FINISHED")

        result = mlflow_util.search_finished_runs_by_tag(eid, tag="mflowy.node", prefix="model__")
        assert set(result) == {"model__XGB", "model__loader"}

    def test_prefix_matches_literally_not_as_sql_like_wildcard(self, tmp_mlflow_db):
        """前缀按字面匹配。SQL LIKE 的 ``_`` 是单字符通配——``model__%`` 的真义是「model + 任意两字符」，
        会把 ``modeling__loader`` 这类值一并捞进来（修前此用例红：下游按 ``__`` 拆键，它被当成模型 loader）。"""
        _create_terminated_run(tmp_mlflow_db, "XGB", "model__XGB", "FINISHED")
        _create_terminated_run(tmp_mlflow_db, "other", "modeling__loader", "FINISHED")

        result = mlflow_util.search_finished_runs_by_tag(tmp_mlflow_db, tag="mflowy.node", prefix="model__")
        assert set(result) == {"model__XGB"}

    def test_nonexistent_experiment_returns_empty(self, tmp_mlflow_db, caplog):
        """实验不存在时 warning + 返回空 dict，不抛异常"""
        with caplog.at_level("WARNING"):
            result = mlflow_util.search_finished_runs_by_tag("999999", tag="mflowy.node")
        assert result == {}
        assert any("999999" in r.message for r in caplog.records)

    def test_empty_experiment_returns_empty(self, tmp_mlflow_db):
        """实验存在但无匹配 run → 返回空 dict"""
        result = mlflow_util.search_finished_runs_by_tag(tmp_mlflow_db, tag="mflowy.node")
        assert result == {}

    def test_same_tag_value_keeps_latest_run(self, tmp_mlflow_db):
        """同 tag 值多条 FINISHED run → dict 只保留 start_time 最近的一条（ASC 序 + 覆盖 = 最后写入者胜）。

        旧 docstring 声称「最早」——与实现相反；此处钉住真实行为（prune / resume 复用的是最新那次训练）。"""
        import time

        _create_terminated_run(tmp_mlflow_db, "XGB_0", "model__XGB", "FINISHED")
        time.sleep(0.05)  # start_time 毫秒级——确保后建的更晚
        latest = _create_terminated_run(tmp_mlflow_db, "XGB_1", "model__XGB", "FINISHED")

        result = mlflow_util.search_finished_runs_by_tag(tmp_mlflow_db, tag="mflowy.node")
        assert result == {"model__XGB": latest}


class TestDefaultTrackingUri:
    """默认追踪库 = 任务目录下的 mlflow.db（未绑定时工作目录）。

    追踪态是业务工件，跟工作空间走——与容器内的 zip 契约同语义（mlflow.db 与
    .mlruns/ 同根，#155）。#268 起不再落机器级 ~/.mflowy/mlflow.db。"""

    def test_follows_task_dir_without_side_effects(self, tmp_path):
        from mflowy.utils.mlflow import default_tracking_uri
        from mflowy.utils.path import pin_task_dir, reset_task_dir

        token = pin_task_dir(str(tmp_path))
        try:
            assert default_tracking_uri() == f"sqlite:///{tmp_path}/mlflow.db"
        finally:
            reset_task_dir(token)
        assert list(tmp_path.iterdir()) == []  # 纯函数：不建目录、不建库

    def test_unbound_falls_back_to_workspace(self, tmp_path, monkeypatch):
        from mflowy.utils.mlflow import default_tracking_uri
        from mflowy.utils.path import _TaskDir

        monkeypatch.chdir(tmp_path)
        token = _TaskDir.set(None)  # 未绑定（防同进程其他用例泄漏绑定）
        try:
            assert default_tracking_uri() == f"sqlite:///{tmp_path.resolve()}/mlflow.db"
        finally:
            _TaskDir.reset(token)

    def test_setup_env_override(self, monkeypatch):
        import mflowy.utils.mlflow as m
        import mlflow

        captured = {}
        monkeypatch.setattr(mlflow, "set_tracking_uri", lambda u: captured.update(uri=u))
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///x/y.db")
        m.setup()
        assert captured["uri"] == "sqlite:///x/y.db"

    @pytest.mark.parametrize("env_value", [None, ""], ids=["unset", "empty"])
    def test_setup_default_same_db_as_query_tools(self, tmp_path, monkeypatch, env_value):
        """``MLFLOW_TRACKING_URI`` 未设置或为空串：都落默认库（空串按未设置，同 ``MFLOWY_TASK_DIR``）。

        原先空串原样交给 mlflow——它把没有 scheme 的 URI 认成 filestore 后端，首次用库就抛
        maintenance mode 异常，而不是落到任务目录下的 mlflow.db。期望值写字面量，不借
        ``default_tracking_uri()`` 现算。"""
        import mflowy.utils.mlflow as m
        import mlflow
        from mflowy.utils.path import pin_task_dir, reset_task_dir

        captured = {}
        monkeypatch.setattr(mlflow, "set_tracking_uri", lambda u: captured.update(uri=u))
        if env_value is None:
            monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        else:
            monkeypatch.setenv("MLFLOW_TRACKING_URI", env_value)
        token = pin_task_dir(str(tmp_path))  # 缺省库落 tmp——绝不落仓库根
        try:
            m.setup()
            assert captured["uri"] == f"sqlite:///{tmp_path}/mlflow.db"
        finally:
            reset_task_dir(token)


class TestArtifactShellContract:
    """工件落盘壳契约（经公有业务接口观察）：active run 守卫 fail-loud、graceful
    降级、Saved 通知走 logger（stdout 是业务数据通道，落盘通知属过程诊断）。"""

    @pytest.fixture(autouse=True)
    def _no_dangling_run(self):
        import mlflow

        yield
        if mlflow.active_run() is not None:  # 红阶段的 fluent 自动建 run 兜底清理
            mlflow.end_run()

    @pytest.mark.parametrize(
        "call",
        [
            lambda m: m.log_table(None, "x.json"),
            lambda m: m.log_dict({}, "x.json"),
            lambda m: m.log_figure(
                type("F", (), {"subplots_adjust": lambda self, **k: None, "set_dpi": lambda self, d: None})(),
                "x.png",
            ),
            lambda m: m.log_pickle(object(), "x.pkl"),
        ],
    )
    def test_no_active_run_fail_loud(self, call):
        import mlflow

        assert mlflow.active_run() is None  # 前置：窗外
        with pytest.raises(RuntimeError, match="active run"):
            call(mlflow_util)

    def test_graceful_skips_with_warning(self, caplog):
        """直调形态：窗口外 skip + warning + None，不抛不落盘。"""
        import logging

        import mlflow

        assert mlflow.active_run() is None
        with caplog.at_level(logging.WARNING):
            result = mlflow_util.log_dict({"k": 1}, "x.json", graceful=True)
        assert result is None
        assert any("跳过工件落盘" in r.message for r in caplog.records)

    def test_log_figure_graceful_zero_side_effect(self, caplog):
        """log_figure 窗外跳过零副作用：图形微调随 writer 进壳——不触 subplots_adjust/set_dpi。"""
        import logging

        import mlflow

        calls: list[str] = []
        fig = type(
            "F",
            (),
            {
                "subplots_adjust": staticmethod(lambda **k: calls.append("adjust")),
                "set_dpi": staticmethod(lambda d: calls.append("dpi")),
            },
        )()
        assert mlflow.active_run() is None
        with caplog.at_level(logging.WARNING):
            assert mlflow_util.log_figure(fig, "x.png", graceful=True) is None
        assert calls == []  # 微调未发生——副作用与落盘同窗

    @pytest.fixture
    def run_window(self, tmp_path, monkeypatch):
        """显式本地 artifact 根的 run 窗口（sqlite 缺省根落 CWD——防仓库污染）。"""
        import mlflow

        db = tmp_path / "mlflow.db"
        monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db}")
        mlflow.set_tracking_uri(f"sqlite:///{db}")
        eid = mlflow.create_experiment("shell_exp", artifact_location=(tmp_path / "arts").as_uri())
        return mlflow.start_run(experiment_id=eid)

    def test_saved_via_logger_stdout_clean(self, run_window, caplog, capsys):
        """Saved 通知走 logger.info 且为解析后本地路径；stdout（业务数据通道）纯净。"""
        import logging

        import pandas as pd

        with run_window, caplog.at_level(logging.INFO):
            mlflow_util.log_table(pd.DataFrame({"a": [1]}), "t.json")
        saved = [r.message for r in caplog.records if r.message.startswith("Saved:")]
        assert len(saved) == 1
        assert saved[0].endswith("t.json")
        assert capsys.readouterr().out == ""

    def test_log_file_uploads_source(self, run_window, tmp_path):
        """log_file：本地文件原样挂 run 工件树（study 投影等原始文件面）——落盘后工件树可见。"""
        src = tmp_path / "study_X.db"
        src.write_bytes(b"sqlite-bytes")

        with run_window as run:
            mlflow_util.log_file(src)

        assert "study_X.db" in mlflow_util.run_artifacts(run.info.run_id)

    def test_pickle_writes_resolved_destination(self, run_window, tmp_path):
        """直写形态：writer 收到的目的地即工件树终路径（无 tmp 暂存/二次拷贝）。"""
        import os

        with run_window as run:
            mlflow_util.log_pickle({"x": 1}, "split.pkl")
            rid = run.info.run_id
        assert (tmp_path / "arts" / rid / "artifacts" / "split.pkl").is_file()
        assert os.path.getsize(tmp_path / "arts" / rid / "artifacts" / "split.pkl") > 0

    def test_direct_write_remote_scheme_fail_loud(self, monkeypatch):
        """直写形态远程 artifact 根 fail-loud（直写只对本地工件树成立）。"""
        import mlflow

        fake = type("R", (), {"info": type("I", (), {"artifact_uri": "s3://bucket/root"})()})()
        monkeypatch.setattr(mlflow, "active_run", lambda: fake)
        with pytest.raises(ValueError, match="非本地"):
            mlflow_util.log_pickle(object(), "x.pkl")

    def test_log_model_graceful_without_run(self, caplog):
        """log_model 直调形态：窗外降级 None + warning（守卫前置，不触 sklearn）。"""
        import logging

        with caplog.at_level(logging.WARNING):
            uri = mlflow_util.log_model(object(), name="final")
        assert uri is None
        assert any("跳过工件落盘" in r.message for r in caplog.records)


class TestMetricsShellContract:
    """metrics 落盘壳契约（对齐工件壳）：active run 守卫前置 fail-loud、graceful
    直调降级 warning、窗口内委托 fluent——fluent 无窗口会静默自建孤儿 run。"""

    def test_no_active_run_fail_loud(self):
        import mlflow

        assert mlflow.active_run() is None  # 前置：窗外
        with pytest.raises(RuntimeError, match="active run"):
            mlflow_util.log_metrics({"m": 1.0})

    def test_graceful_skips_with_warning(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            mlflow_util.log_metrics({"m": 1.0}, graceful=True)
        assert any("跳过metrics" in r.message for r in caplog.records)

    def test_windowed_delegates_to_fluent(self, tmp_path, monkeypatch):
        import mlflow

        db = tmp_path / "mlflow.db"
        monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db}")
        mlflow.set_tracking_uri(f"sqlite:///{db}")
        eid = mlflow.create_experiment("metrics_shell", artifact_location=(tmp_path / "arts").as_uri())
        with mlflow.start_run(experiment_id=eid) as run:
            mlflow_util.log_metrics({"score": 0.91})
        assert mlflow.get_run(run.info.run_id).data.metrics["score"] == 0.91


class TestTrackingSeam:
    """Tracking seam 契约：ContextVar 绑定 + FakeTracking 内存 adapter（内核测试的观察面）。"""

    def test_use_tracking_swaps_active_adapter(self):
        from mflowy.utils.mlflow import FakeTracking, active_tracking, use_tracking

        fake = FakeTracking()
        assert active_tracking() is not fake
        with use_tracking(fake):
            assert active_tracking() is fake
        assert active_tracking() is not fake  # 退出绑定回默认 MlflowTracking

    def test_fake_run_lifecycle(self):
        from mflowy.utils.mlflow import FakeTracking

        fake = FakeTracking()
        assert fake.active_run_id is None  # 窗外无活跃 run
        with fake.node_run("节点A", "e1") as run:
            rid = run.info.run_id
            assert fake.run_status(rid) == "RUNNING"
            assert fake.active_run_id == rid  # 窗口断言面
        assert fake.active_run_id is None  # 窗口已关
        # 窗口关闭后写入仍可记录（adapter 不限制调用时机，仅 run 窗口面由 node_run 表达）
        fake.set_tag("mflowy.node", "load__csv")
        fake.set_tags({"mflowy.data_sha256": "deadbeef"})
        fake.log_params({"a": 1, "b": "x"})
        assert fake.run_status(rid) == "FINISHED"
        assert fake.tags["mflowy.node"] == "load__csv"
        assert fake.tags["mflowy.data_sha256"] == "deadbeef"
        assert fake.params == {"a": 1, "b": "x"}
        assert ("mflowy.node", "load__csv") in fake.tag_log  # 调用序可断言（替代 patch 断言）

    def test_fake_failed_run_records_failed_and_propagates(self):
        from mflowy.utils.mlflow import FakeTracking

        fake = FakeTracking()
        run_id: str | None = None
        with pytest.raises(ValueError, match="boom"):
            with fake.node_run("坏节点", "e1") as run:
                run_id = run.info.run_id  # with 内先行取（body 抛错后 run 绑定不再可靠）
                raise ValueError("boom")
        assert run_id is not None
        assert fake.run_status(run_id) == "FAILED"  # 失败也记账（输入证据）

    def test_fake_run_ids_unique(self):
        """重复 run = 新 run_id（执行不记忆语义的 fake 投影）。"""
        from mflowy.utils.mlflow import FakeTracking

        fake = FakeTracking()
        with fake.node_run("a", "e1") as r1:
            pass
        with fake.node_run("a", "e1") as r2:
            pass
        assert r1.info.run_id != r2.info.run_id

    def test_fake_nested_windows_preserve_outer(self):
        """嵌套窗口栈保真（对齐 mlflow fluent 栈）：内层退出后外层 run 仍活跃。"""
        from mflowy.utils.mlflow import FakeTracking

        fake = FakeTracking()
        with fake.node_run("outer", "e1") as o:
            outer_id = o.info.run_id
            with fake.node_run("inner", "e1"):
                assert fake.active_run_id != outer_id  # 内层窗口在顶
            assert fake.active_run_id == outer_id  # 内层退出，外层恢复——不清成 None
        assert fake.active_run_id is None

    def test_tracking_protocol_declares_observation_face(self):
        """interface 完整性：active_run_id 观察面在 Protocol 声明内（adapter 不得缺）。"""
        from mflowy.utils.mlflow import Tracking

        assert "active_run_id" in getattr(Tracking, "__protocol_attrs__")  # noqa: B009 — 协议运行期内部属性  # 协议运行期内部属性，经 getattr 访问

    def test_run_artifacts_query_face(self):
        """run_artifacts 查询面在 Protocol 声明内；FakeTracking 播种清单可断言，未知 run 不吞。"""
        from mflowy.utils.mlflow import FakeTracking, Tracking

        assert "run_artifacts" in getattr(Tracking, "__protocol_attrs__")  # noqa: B009 — 协议运行期内部属性，经 getattr 访问
        fake = FakeTracking()
        with fake.node_run("n", "e1") as run:
            fake.artifacts[run.info.run_id] = ["t.json", "t.png"]
            assert fake.run_artifacts(run.info.run_id) == ["t.json", "t.png"]
        with pytest.raises(KeyError):
            fake.run_artifacts("nope")

    def test_set_experiment_tag_face(self):
        """实验 tag 写入面：Protocol 声明 + FakeTracking 记录（未知实验不吞）。"""
        from mflowy.utils.mlflow import FakeTracking, Tracking

        assert "set_experiment_tag" in getattr(Tracking, "__protocol_attrs__")  # noqa: B009 — 协议运行期内部属性，经 getattr 访问
        fake = FakeTracking()
        eid = fake.ensure_experiment("e", "d").experiment_id
        fake.set_experiment_tag(eid, "mflowy.graph", "```mermaid\n```")
        assert fake.experiment_tags[eid]["mflowy.graph"].startswith("```mermaid")
        with pytest.raises(KeyError):
            fake.set_experiment_tag("nope", "k", "v")

    def test_describe_run_face(self):
        """run 描述写入面（mlflow.note.content tag 的 account 期通道）：Protocol 声明 + Fake 记录。"""
        from mflowy.utils.mlflow import FakeTracking, Tracking

        assert "describe_run" in getattr(Tracking, "__protocol_attrs__")  # noqa: B009 — 协议运行期内部属性，经 getattr 访问
        fake = FakeTracking()
        with fake.node_run("n", "e1") as run:
            fake.describe_run(run.info.run_id, "业务输出\nValueError('boom')")
        assert fake.descriptions[run.info.run_id] == "业务输出\nValueError('boom')"
        with pytest.raises(KeyError):
            fake.describe_run("nope", "x")

    def test_mlflow_tracking_describe_run_writes_note_tag(self, tmp_mlflow_db):
        """生产 adapter：描述落 mlflow.note.content tag（超长截断同 clip）。"""
        from mflowy.utils.mlflow import MlflowTracking

        rid = _create_terminated_run(tmp_mlflow_db, "r", None)
        MlflowTracking().describe_run(rid, "x" * 9000)
        import mlflow

        v = mlflow.get_run(rid).data.tags["mlflow.note.content"]
        assert len(v) == 8000 and v.endswith("…")

    def test_mlflow_tracking_set_experiment_tag_clips(self, tmp_mlflow_db):
        """生产 adapter：超长图 tag 截断（实验 tag 上限 5000——run tag 8000 为另一类约束）。"""
        import mlflow
        from mflowy.utils.mlflow import MlflowTracking

        MlflowTracking().set_experiment_tag(tmp_mlflow_db, "mflowy.graph", "x" * 9000)
        v = mlflow.get_experiment(tmp_mlflow_db).tags["mflowy.graph"]
        assert len(v) == 5000 and v.endswith("…")  # 实验 tag 上限 5000（run tag 8000——两类约束）

    def test_mlflow_tracking_run_artifacts_lists_paths(self, tmp_mlflow_db):
        """生产 adapter：工件树路径清单（account 快照的数据源）。"""
        from mflowy.utils.mlflow import MlflowTracking
        from mlflow.tracking import MlflowClient

        rid = _create_terminated_run(tmp_mlflow_db, "r", None)
        MlflowClient().log_dict(rid, {"a": 1}, "report.json")
        assert MlflowTracking().run_artifacts(rid) == ["report.json"]

    def test_clip_tag_value_mlflow_limit(self):
        """mlflow tag 值上限截断（backend 约束由 adapter 吸收）——宽 fan-in 血缘不炸 run。"""
        from mflowy.utils.mlflow import clip_tag_value

        assert clip_tag_value("x" * 10) == "x" * 10  # 短值原样
        clipped = clip_tag_value("x" * 9000)
        assert len(clipped) == 8000 and clipped.endswith("…")

    def test_fake_ensure_experiment_idempotent(self):
        from mflowy.utils.mlflow import FakeTracking

        fake = FakeTracking()
        e1 = fake.ensure_experiment("exp_a", "描述")
        e2 = fake.ensure_experiment("exp_a", "描述")
        assert e1.experiment_id == e2.experiment_id  # 同名实验幂等
        assert e1.name == "exp_a"
        assert fake.ensure_experiment("exp_b", "d").experiment_id != e1.experiment_id
        with fake.node_run("r", "e") as run:  # 重复 ensure(exp_a) 不烧计数器：只算了 exp_a/exp_b 两个
            assert run.info.run_id == "fake_run_3"  # 旧实现（setdefault 急切求值）此处会是 fake_run_4

    def test_fake_run_status_unknown_run_raises(self):
        """review 教训：fake 不吞业务错误——未知 run 查询 KeyError 透传，不返默认值掩盖。"""
        from mflowy.utils.mlflow import FakeTracking

        with pytest.raises(KeyError):
            FakeTracking().run_status("nope")


class TestSetupDefaultArtifactRoot:
    """mlflow **默认实验**的工件根恒收到 ``<任务锚>/.mlruns``（#294 全局收敛）——库在哪由
    ``MLFLOW_TRACKING_URI``（env 优先）决定，工件落点归任务锚，两者互不相干。

    mlflow 建 store 时 artifact_uri 未显式给定就取 ``DEFAULT_ARTIFACT_ROOT_ENV``，缺省 cwd 相对的
    ``./mlruns``——裸 fluent 的 run 会落进 cwd（容器里 cwd=/app，对 nobody 不可写）。mflowy 只管自己写的
    那一份（锚换了跟着换），外部设的值一律尊重。环境变量名是 mlflow 私有的，真调验证住
    tests/test_repo_root_isolation.py。记账的用例间归零住根 conftest 的 _reset_mlflow_global_state。"""

    def test_default_db_converges_default_experiment_root(self, tmp_path, monkeypatch):
        from mflowy.utils.path import file_uri_to_local_path, reset_task_dir, set_task_dir

        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        monkeypatch.delenv(mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV, raising=False)
        token = set_task_dir(tmp_path / "anchor.csv")
        try:
            mlflow_util.setup()
            root = Path(file_uri_to_local_path(os.environ[mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV]))
            assert root == (tmp_path / ".mlruns").resolve()
        finally:
            reset_task_dir(token)

    def test_own_setting_follows_the_current_anchor(self, tmp_path, monkeypatch):
        """一进程多锚（独立 CR）：默认实验根与默认追踪库都是 mflowy 自己写的 → 跟着当前任务锚走，不停在首次
        setup 的锚。mlflow 会把 set_tracking_uri 的值回写进 MLFLOW_TRACKING_URI——env 里有值不等于调用方
        显式设了库，第二次 setup 不得因此把自己的根撤掉。"""
        import mlflow
        from mflowy.utils.path import file_uri_to_local_path, reset_task_dir, set_task_dir

        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        monkeypatch.delenv(mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV, raising=False)
        sub = tmp_path / "sub"
        sub.mkdir()
        for anchor, expected in (
            (tmp_path / "anchor.csv", tmp_path / ".mlruns"),
            (sub / "anchor.csv", sub / ".mlruns"),
        ):
            token = set_task_dir(anchor)
            try:
                mlflow_util.setup()
                root = Path(file_uri_to_local_path(os.environ[mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV]))
                assert root == expected.resolve()
                assert mlflow.get_tracking_uri() == f"sqlite:///{expected.parent / 'mlflow.db'}"
            finally:
                reset_task_dir(token)

    def test_explicit_tracking_uri_keeps_the_anchor_based_root(self, tmp_path, monkeypatch):
        """显式 MLFLOW_TRACKING_URI 只接管库的地址，默认实验根仍随锚（裁定 2026-12-02：env 优先不变——镜像把锚与
        库都钉在 /user-data/workspace，库地址归 env、工件落点归锚）；外部设的默认实验根不动。"""
        import mlflow
        from mflowy.utils.path import file_uri_to_local_path, reset_task_dir, set_task_dir

        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        monkeypatch.delenv(mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV, raising=False)
        token = set_task_dir(tmp_path / "anchor.csv")
        try:
            monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mine.db")
            mlflow_util.setup()
            assert mlflow.get_tracking_uri() == f"sqlite:///{tmp_path}/mine.db"  # env 优先：库归调用方
            root = Path(file_uri_to_local_path(os.environ[mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV]))
            assert root == (tmp_path / ".mlruns").resolve()  # 工件落点仍归锚

            monkeypatch.setenv(mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV, "s3://theirs/mlruns")  # 外部设的
            mlflow_util.setup()
            assert os.environ[mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV] == "s3://theirs/mlruns"
        finally:
            reset_task_dir(token)

    def test_image_env_combination_keeps_default_root_under_the_anchor(self, tmp_path, monkeypatch):
        """镜像烧的两个 ENV 同时在场（docker/Dockerfile）：MFLOWY_TASK_DIR 钉锚、MLFLOW_TRACKING_URI 恰等于锚推出
        的默认库串——库走 env、默认实验根仍落 ``<锚>/.mlruns``。修前 setup() 把它当成调用方显式设库、不写默认
        实验根：容器里 mlflow 落 cwd 相对的 ./mlruns（/app，任务目录之外、不进 outputs zip）。"""
        import mlflow
        from mflowy.utils.path import file_uri_to_local_path, pin_task_dir, reset_task_dir

        token = pin_task_dir(tmp_path)  # = 镜像的 MFLOWY_TASK_DIR
        monkeypatch.setenv("MLFLOW_TRACKING_URI", mlflow_util.default_tracking_uri())  # = 镜像烧的那一串
        monkeypatch.delenv(mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV, raising=False)
        try:
            mlflow_util.setup()
            assert mlflow.get_tracking_uri() == f"sqlite:///{tmp_path}/mlflow.db"
            root = Path(file_uri_to_local_path(os.environ[mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV]))
            assert root == (tmp_path / ".mlruns").resolve()
        finally:
            reset_task_dir(token)

    def test_existing_setting_is_respected(self, tmp_path, monkeypatch):
        from mflowy.utils.path import reset_task_dir, set_task_dir

        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        monkeypatch.setenv(mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV, "s3://mine/mlruns")
        token = set_task_dir(tmp_path / "anchor.csv")
        try:
            mlflow_util.setup()
        finally:
            reset_task_dir(token)
        assert os.environ[mlflow_util.DEFAULT_ARTIFACT_ROOT_ENV] == "s3://mine/mlruns"
