"""``e2e_mock``：data 包定义的 CLI 工具经 CLI 入口的行为（系统 e2e 设计 #232）。

进程内 ``cli.main(argv)``；状态 = 命令自身的真实签名（旗标编译单源消费）。原 CLI
冒烟脚本的「旗标编译 + 嵌套 schema 揭示」断言段迁此（#262）；瘦装下全命令 ``-h``
可启归 ``make e2e-smoke``。
"""

import pytest

pytestmark = pytest.mark.e2e_mock


def test_load_or_start_help_compiles_flags_and_reveals_prior_schema(cli_main):
    """``-h`` 即 API 文档：寻址锚与先验旗标在场，CleanPrior 嵌套字段面揭示。"""
    result = cli_main("data_load_or_start", "-h")

    assert result.rc == 0
    assert "--observation-json" in result.out and "--prior" in result.out
    flat = "".join(result.out.split())  # argparse 折行是版面工件，不构成「字段未揭示」
    for key in ("target", "id_columns", "expected_ranges", "invariants"):
        assert key in flat
