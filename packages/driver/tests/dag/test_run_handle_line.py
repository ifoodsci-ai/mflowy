"""mlflow_log 的 run 句柄行：每个 node run 向诊断通道回显一行
``<node>:<RunInfo: run-name="…", run-id="…">``——DAG 类工具（compute）流式上屏、无 JSON 回显，
CLI 调用方（agent / 真跑用例）从这行取 run 句柄，再经 get_run 寻址工件。格式即契约面。
"""

import logging

from mflowy.driver.config import Conf, NodeConf
from mflowy.driver.context import Context
from mflowy.driver.dag import DAG
from mflowy.driver.node import node

_LOGGER = "mflowy.driver.builtin_middleware"


@node()
def _handle_node(**kwargs):
    return "ok"


def test_node_run_echoes_its_handle_line_on_the_diagnostic_channel(fake_plugins, fake_tracking, caplog):
    """句柄行 = 节点键 + run 名 + run id，逐字可期；run id 即该节点执行记账的 run（CLI 调用方据此寻址）。"""
    fake_plugins.setdefault("load", {})["node"] = _handle_node
    ctx = Context(NodeConf(name="句柄行节点", node_key="load__node"), [])
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        flow = DAG(conf=Conf(name="handle_line", description=""), nodes=[ctx]).run()

    assert flow.status == "finished"
    [line] = [record.getMessage() for record in caplog.records if "<RunInfo:" in record.getMessage()]
    assert line == f'load__node:<RunInfo: run-name="句柄行节点", run-id="{flow.runs[0].run_id}">'
