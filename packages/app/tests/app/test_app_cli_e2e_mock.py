"""``e2e_mock``：app 包定义的 CLI 工具经 CLI 入口的行为（系统 e2e 设计 #232）。

进程内 ``cli_main(argv)``，真注册表 + mock 节点目录（adapter 缝 ``_DEFAULT_CATALOG``）
——解析真 entry point → 旗标编译 → 分发 → stdout JSON 回读的整条应用层链路。原 CLI
冒烟脚本的断言段迁此（#262）：清单 / JSON 回读 / 逃生舱 / fail-loud 退出码；旗标
编译段住 data 包（被测工具 ``data_load_or_start`` 定义在那里）。分组清单的格式化
住 ``test_cli.py::TestGroupedHelp``（探针工具）。
"""

import pytest

pytestmark = pytest.mark.e2e_mock


def _seed_catalog(fake_plugins):
    fake_plugins.setdefault("load", {})["csv"] = lambda: None
    fake_plugins.setdefault("clean", {})["drop_missing_rows"] = lambda: None


def test_bare_help_lists_core_tools_in_domain_groups(cli_main):
    """``mflowy --help`` 真源全表：核心工具在场、四个域分组标签齐全（词表 = 运行期目录的同型断言）。"""
    result = cli_main("--help")

    assert result.rc == 0
    for name in ("list_nodes", "modeling", "data_load_or_start", "bo_ask", "login"):
        assert name in result.out, f"分组清单缺 {name}"
    for label in ("平台", "数据清洗域", "建模域", "BO 推荐域"):
        assert f"{label}（" in result.out, f"分组清单缺分组 {label}"


def test_list_nodes_filters_by_namespace_flag(cli_main, fake_plugins):
    _seed_catalog(fake_plugins)

    result = cli_main("list_nodes", "--namespace", "load")

    assert result.rc == 0
    assert [ns["namespace"] for ns in result.json()] == ["load"]


def test_list_nodes_kwargs_json_escape_hatch(cli_main, fake_plugins):
    _seed_catalog(fake_plugins)

    result = cli_main("list_nodes", "--kwargs-json", '{"namespace": "clean"}')

    assert result.rc == 0
    assert [ns["namespace"] for ns in result.json()] == ["clean"]


def test_unknown_tool_exits_one_with_candidates(cli_main):
    result = cli_main("no-such-tool")

    assert result.rc == 1
    assert "Unknown tool" in result.err
    assert "list_nodes" in result.err  # 候选清单随报


def test_named_flag_and_kwargs_json_same_key_exits_two(cli_main, fake_plugins):
    _seed_catalog(fake_plugins)

    result = cli_main("list_nodes", "--namespace", "load", "--kwargs-json", '{"namespace": "clean"}')

    assert result.rc == 2
    assert "参数来源冲突" in result.err
