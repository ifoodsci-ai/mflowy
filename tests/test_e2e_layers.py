"""系统 e2e 设计（#232）测试公共件的契约钉。

公共件住根 ``conftest.py``（四包共用单源）。这些是测试基础设施自己的行为——错了会让
门禁静默失真（真跑用例写进机器级状态、吃到开发机的生产配置），所以钉住。
marker 语义单源住 ``pyproject [tool.pytest.ini_options]``；分层与落位约定见 AGENTS.md
质量红线 7。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from _load_root_conftest import root_conftest


class TestCliMainFixture:
    """``cli_main``：进程内调 CLI 入口，回退出码与两条通道；遥测恒 off（绝不触网）。

    工具自身的成功/失败语义归各定义包的 ``e2e_mock`` 用例——它们经本骨架断言 rc 与
    两条通道；这里只钉骨架自有的行为。"""

    def test_help_goes_to_stdout(self, cli_main):
        result = cli_main("--help")

        assert result.rc == 0
        assert "mflowy" in result.out
        assert result.err == ""

    def test_telemetry_forced_off(self, request, monkeypatch):
        monkeypatch.setenv("MFLOWY_TELEMETRY", "on")  # 开发机的真实设置

        request.getfixturevalue("cli_main")  # 之后才起公共件

        assert os.environ["MFLOWY_TELEMETRY"] == "off"

    def test_shields_the_developers_environment(self, request, monkeypatch):
        """测试与生产隔离：开发机 shell 的 MFLOWY_* / MLFLOW_* 不下发——平台地址、执行模式都不在；
        autouse 钉的按例追踪库保留（in-process 与子进程同一座库）。"""
        monkeypatch.setenv("MFLOWY_BASE_URL", "https://platform.example.internal")
        monkeypatch.setenv("MFLOWY_JOB_PROVIDER", "remote")  # shell 里钉住的执行模式（解析序最高）
        tracking = os.environ["MLFLOW_TRACKING_URI"]

        request.getfixturevalue("cli_main")  # 之后才起公共件

        assert "MFLOWY_BASE_URL" not in os.environ and "MFLOWY_JOB_PROVIDER" not in os.environ
        assert os.environ["MLFLOW_TRACKING_URI"] == tracking

    def test_json_reads_business_channel(self, cli_main, tmp_path):
        """``result.json()``：查询类回显的单 JSON 文档 → 解析对象（空文件 sha256 = 已知字面量）。"""
        target = tmp_path / "empty.csv"
        target.write_bytes(b"")

        result = cli_main("file_hash", "--path", str(target))

        assert result.rc == 0
        assert result.json()["sha256"] == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


class TestExampleSourceFixtures:
    """``e2e_params`` / ``example_data``：CLI 测试的参数与状态单源在 ``examples/``（#263）——
    ``e2e_mock`` 与 ``e2e`` 两类用例同读同一批文件，不各自内联。"""

    def test_e2e_params_reads_task_bound_json(self, e2e_params):
        params = e2e_params("soft_sensor", "clean_session")

        assert params["prior"]["target"] == "purity"
        assert params["apply"]["action"] == "fill_median"

    def test_e2e_params_missing_file_fails_loud_with_path(self, e2e_params):
        with pytest.raises(FileNotFoundError, match=r"examples/soft_sensor/e2e/no_such\.json"):
            e2e_params("soft_sensor", "no_such")

    def test_open_kwargs_take_single_source_keys_named_like_tool_params(self, e2e_params):
        """开局入参 = 单源件里与工具参数同名的顶层键（签名即约束，红线 2；不手抄键清单）——
        用例数据键（rows / apply / actions / …）与工具参数不同名，天然不传。"""
        from mflowy.data.tools import data_load_or_start
        from mflowy.model.tools import modeling_load_or_start

        open_kwargs = root_conftest()._open_kwargs

        assert set(open_kwargs(data_load_or_start, e2e_params("soft_sensor", "clean_session"))) == {
            "prior",
            "domain",
            "goal",
            "max_steps",
        }
        assert set(open_kwargs(modeling_load_or_start, e2e_params("soft_sensor", "modeling_session"))) == {
            "cv_card",
            "target",
            "task",
            "metric",
            "candidates",
            "max_steps",
            "id_columns",
            "goal",
        }

    def test_example_data_lands_truncated_generator_frame(self, example_data, tmp_path):
        import pandas

        path = example_data("soft_sensor", rows=300, root=tmp_path)

        assert path == tmp_path / "soft_sensor.parquet"  # 显式落点
        frame = pandas.read_parquet(path)
        assert len(frame) == 300
        assert "purity" in frame.columns
        assert int(frame["T3"].isna().sum()) == 31  # 传感器故障缺失随生成器种子确定性复现

    def test_example_data_defaults_to_shared_session_landing(self, example_data):
        assert example_data("iris").is_file()
        assert example_data("iris") == example_data("iris")  # 会话级同一落点：确定性数据跨例只读共享

    def test_example_data_truncated_frame_requires_explicit_root(self, example_data):
        """截断帧必须显式给落点：共享落点按任务名键，行数不同的截断会互相覆盖（顺序依赖的温床）。"""
        with pytest.raises(ValueError, match="截断帧须显式指定 root"):
            example_data("soft_sensor", rows=300)

    def test_e2e_steps_substitutes_examples_dir(self, e2e_steps):
        examples_iris = Path(__file__).resolve().parents[1] / "examples" / "iris"

        text = e2e_steps("iris", "modeling_steps")

        assert "{examples_dir}" not in text
        assert f'source: "{examples_iris / "iris.py"}:load"' in text  # 生成器引用绝对化：CLI 每次调用的 cwd 不定

    def test_e2e_steps_missing_file_fails_loud_with_path(self, e2e_steps):
        with pytest.raises(FileNotFoundError, match=r"examples/iris/e2e/no_such\.yaml"):
            e2e_steps("iris", "no_such")

    def test_example_generator_exposes_the_generator_module(self, example_generator):
        """生成器模块可取——生成器自有函数（如 soft_sensor 的纯度真值）可被用例直接调用。"""
        mod = example_generator("soft_sensor")

        assert callable(mod.load) and callable(mod.purity_truth)


class TestStageFactory:
    """``mflowy_cli_factory``：真跑台的隔离缺省单源——只看 env 字典，不起子进程。"""

    def test_stage_owns_its_tracking_db(self, mflowy_cli_factory, tmp_path):
        """追踪库随台自备（``<根>/mlflow.db``）：模块级台不继承 autouse 的按例 tmp sqlite——
        那是构造台时恰在跑的那个用例的私有库，跨例读它是侥幸。"""
        stage = tmp_path / "stage"
        stage.mkdir()

        cli = mflowy_cli_factory(stage)

        assert cli.env["MLFLOW_TRACKING_URI"] == f"sqlite:///{stage / 'mlflow.db'}"

    def test_function_stage_shares_the_autouse_tracking_db(self, mflowy_cli):
        """函数级 ``mflowy_cli``（根 = 本例 tmp）的库 = autouse 钉的那座——例内 in-process 与子进程同一个库。"""
        assert mflowy_cli.env["MLFLOW_TRACKING_URI"] == os.environ["MLFLOW_TRACKING_URI"]

    def test_explicit_env_overrides_stage_defaults(self, mflowy_cli_factory, tmp_path):
        explicit = f"sqlite:///{tmp_path / 'elsewhere.db'}"

        cli = mflowy_cli_factory(tmp_path, MLFLOW_TRACKING_URI=explicit)

        assert cli.env["MLFLOW_TRACKING_URI"] == explicit

    def test_stage_shields_the_developers_mflowy_and_mlflow_environment(
        self, mflowy_cli_factory, tmp_path, monkeypatch
    ):
        """测试与生产隔离：开发机 shell 里的 MFLOWY_* / MLFLOW_*（平台地址、执行模式、插件注入、
        追踪库……）一律不进真跑子进程——子进程的这两族变量只有工厂给的隔离缺省与用例显式传入。
        执行模式钉在 local（解析序最高档）：compute 真跑恒本地，不靠「隔离 HOME 里恰好没有
        settings.json」。"""
        monkeypatch.setenv("MFLOWY_BASE_URL", "https://platform.example.internal")
        monkeypatch.setenv("MFLOWY_JOB_PROVIDER", "remote")
        monkeypatch.setenv("MFLOWY_EXTRA_MODULES", "shell-injected-plugin")
        monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "7")

        env = mflowy_cli_factory(tmp_path).env

        assert {k: v for k, v in env.items() if k.startswith(("MFLOWY_", "MLFLOW_"))} == {
            "MFLOWY_TELEMETRY": "off",  # CLI e2e 关遥测
            "MFLOWY_JOB_PROVIDER": "local",  # 执行模式钉 local——shell 里的 remote 不进子进程
            "MFLOWY_TASK_DIR": str(tmp_path),
            "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'mlflow.db'}",
        }

    def test_factory_pin_yields_to_explicit_env(self, mflowy_cli_factory, tmp_path, monkeypatch):
        """工厂的 local 钉让位给用例显式传入：换别的模式，或传空串解钉（要测 settings 档的用例）。"""
        monkeypatch.setenv("MFLOWY_JOB_PROVIDER", "remote")

        pinned = mflowy_cli_factory(tmp_path)
        overridden = mflowy_cli_factory(tmp_path, MFLOWY_JOB_PROVIDER="remote")
        unpinned = mflowy_cli_factory(tmp_path, MFLOWY_JOB_PROVIDER="")

        assert pinned.env["MFLOWY_JOB_PROVIDER"] == "local"  # shell 的 remote 不进子进程
        assert overridden.env["MFLOWY_JOB_PROVIDER"] == "remote"
        assert unpinned.env["MFLOWY_JOB_PROVIDER"] == ""


@pytest.mark.e2e
class TestMflowyCliFixture:
    """``mflowy_cli``：真 ``mflowy`` 子进程调用骨架——自身即真跑用例，归 ``make e2e``。
    隔离缺省：遥测 off、工件锚与 cwd 钉 tmp、HOME 隔离。"""

    def test_runs_real_cli(self, mflowy_cli):
        proc = mflowy_cli("--help")

        assert proc.returncode == 0
        assert "mflowy" in proc.stdout

    def test_isolates_machine_level_state(self, mflowy_cli, tmp_path):
        assert mflowy_cli.env["MFLOWY_TELEMETRY"] == "off"
        assert mflowy_cli.env["MFLOWY_TASK_DIR"] == str(tmp_path)
        assert Path(mflowy_cli.env["HOME"]) == tmp_path / "home"  # ~/.mflowy 的 settings/credentials 不可见
        assert mflowy_cli.cwd == tmp_path

    def test_json_passes_kwargs_and_reads_stdout(self, mflowy_cli, tmp_path):
        """``json(tool, **kwargs)``：kwargs 走 ``--kwargs-json`` 逃生舱，stdout 单 JSON 文档回读。"""
        target = tmp_path / "empty.csv"
        target.write_bytes(b"")

        out = mflowy_cli.json("file_hash", path=str(target))

        assert out == {
            "path": str(target),
            "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "size_bytes": 0,
        }

    def test_json_surfaces_failure_with_stderr(self, mflowy_cli):
        """失败不静默：rc≠0 即抛，带工具名与 stderr 尾——用例失败信息里直接看得到原因。"""
        with pytest.raises(AssertionError, match="file_hash") as raised:
            mflowy_cli.json("file_hash", path="/no/such/file.csv")

        assert "文件不存在" in str(raised.value)

    def test_factory_pins_shared_stage_to_given_root(self, mflowy_cli_factory, tmp_path):
        """模块级共享真跑台：按给定根目录造调用器，隔离缺省与函数级骨架同源，可叠加上下文 env。"""
        stage = tmp_path / "stage"

        cli = mflowy_cli_factory(stage)

        assert cli.cwd == stage
        assert cli.env["MFLOWY_TASK_DIR"] == str(stage)
        assert Path(cli.env["HOME"]) == stage / "home"
        target = stage / "data.bin"
        target.write_bytes(b"abc")
        assert cli.json("file_hash", path=str(target))["size_bytes"] == 3

    def test_stage_stays_local_even_if_the_isolated_home_pins_remote(self, mflowy_cli_factory, tmp_path):
        """隔离 HOME 里出现一份写了 remote 的 settings.json（谁往里写都一样）——子进程仍解析 local：
        钉在 env 档，盘上设置翻不动，compute 真跑不会变成平台提交。"""
        (tmp_path / "home" / ".mflowy").mkdir(parents=True)
        (tmp_path / "home" / ".mflowy" / "settings.json").write_text('{"job_provider": "remote"}', encoding="utf-8")

        out = mflowy_cli_factory(tmp_path).json("switch_job_provider")

        assert out["active"] == "local"


@pytest.mark.e2e
class TestFinalRunFixture:
    """``final_run``：终训句柄只走工具返回——正常路径由 model 真跑矩阵与全流程链覆盖，这里钉失败契约。"""

    def test_untrained_session_fails_loud(self, mflowy_cli, example_data, final_run):
        """未终训的会话没有交付模型——读取器给出明确失败，而非裸 StopIteration。"""
        opened = mflowy_cli.json(
            "modeling_load_or_start",
            file_path=str(example_data("iris")),
            cv_card="cv: 2",
            target="target",
            task="classification",
            candidates=[{"method": "RF"}],
        )

        with pytest.raises(AssertionError, match="终训 run 应恰有一个"):
            final_run(mflowy_cli, opened["observation_json"])
