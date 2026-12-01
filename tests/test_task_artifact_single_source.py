"""锚下工件目录的单源门（#294）：``<任务锚>/<名字>`` 的拼装只住 ``mflowy.utils.path.task_artifact_dir``。

生产代码不得各写一遍 ``task_anchor() / "…"`` 或 ``task_dir() / "…"``——第二份拼装出现即分叉（新落点漏
收敛到任务锚、兜底语义各改各的；独立 CR 抓到过 ``get_artifact_uri`` 的 ``task_dir() / ".mlruns"`` 漏在
只认 task_anchor 的门外面）。取锚本身（如 ``base = task_anchor()`` 后再 glob）不算拼装，不在门内。
已知消费面逐个点名：缺了谁，谁就退回了「缺省落 cwd」。"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
_PROD = ROOT / "packages"
_COMPOSE = re.compile(r"task_(anchor|dir)\(\)\s*/")
_CONSUMERS = (
    "utils/mflowy/utils/mlflow.py",  # 默认追踪库 mlflow.db、默认实验工件根 .mlruns
    "builtin_plugins/data/mflowy/data/session.py",  # clean_sessions
    "builtin_plugins/model/mflowy/model/session.py",  # modeling_sessions
    "builtin_plugins/model/mflowy/model/model/_mlp.py",  # lightning_logs
    "builtin_plugins/model/mflowy/model/model/_catboost.py",  # catboost_info
)


def test_no_production_module_composes_the_anchor_itself():
    offenders = sorted(
        p.relative_to(ROOT).as_posix()
        for p in _PROD.rglob("*.py")
        if "/mflowy/" in p.as_posix() and p.name != "path.py" and _COMPOSE.search(p.read_text(encoding="utf-8"))
    )
    assert offenders == [], f"这些模块自己拼了任务锚下的路径——改经 mflowy.utils.path.task_artifact_dir：{offenders}"


def test_known_consumers_go_through_the_single_source():
    missing = [rel for rel in _CONSUMERS if "task_artifact_dir(" not in (_PROD / rel).read_text(encoding="utf-8")]
    assert missing == [], f"这些消费面没经单源派生（退回缺省落 cwd）：{missing}"
