"""系统 e2e 设计收尾（#265 / #263 裁定）：旧 e2e 入口与平台绑定工具的 e2e 真跑入口已退役，且不得回潮。

旧脚本与旧 Makefile 目标随新覆盖（#263 全工具矩阵、#264 全流程链）落地后删除——这里钉住
「删了就是删了」：脚本本体、引用面（含 Makefile 里回潮的目标名）都不许再现，避免重新出现
两套 e2e 入口。CHANGELOG 是追加式历史，豁免。
"""

import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

_SELF = Path(__file__).resolve()
ROOT = _SELF.parents[1]
# 四个 Makefile 旧目标 + 四个脚本：目标名只要回潮就一定以引用的形式出现在 Makefile 里（.PHONY、help、配方），
# 归引用面扫描管——不另设 Makefile 专用用例
_RETIRED = (
    "e2e-bench",
    "e2e-info",
    "e2e-statistic",
    "e2e-cli",
    "_e2e_bench",
    "_e2e_cli",
    "_e2e_payload",
    "_e2e_remote_tools",
    # 平台绑定工具的 e2e 真跑入口与选入开关（#263 裁定 2026-11-28：平台侧只保留 e2e_remote 链——只连
    # 开发环境，不连生产），以及被它取代的 curl 版 S0/S1 平台契约回归三件（#153 / #165 入仓）
    "e2e-remote-tools",
    "MFLOWY_E2E_REMOTE",
    "_e2e_remote_platform",
    "_e2e_remote_task",
    "_e2e_remote_payload",
)
# 退役名前后不贴字母数字：`e2e-cli` 不得命中 `e2e-client` 这类同前缀词
_RETIRED_PATTERN = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, _RETIRED)) + r")(?![A-Za-z0-9])")
_EXEMPT = {"CHANGELOG.md", _SELF.relative_to(ROOT).as_posix()}  # 追加式历史；本钉自身（持有词表）


def test_retired_scripts_are_gone():
    present = sorted(
        script.name for script in (ROOT / "scripts").glob("_e2e*.py") if _RETIRED_PATTERN.search(script.name)
    )

    assert present == [], f"退役脚本仍在 scripts/：{present}"


def _tracked_text_files() -> Iterator[str]:
    """受控文件里的文本件（豁免件已剔除）——二进制嗅探同 git（首 8KB 含 NUL 即二进制）。不设扩展名
    白名单：引用面落在哪种文件里就扫哪种，白名单一漏就是回潮的藏身处。"""
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    except subprocess.CalledProcessError as e:  # stderr 被 capture——不转述就只剩一句裸 CalledProcessError
        tail = e.stderr.decode(errors="replace")[-500:]
        raise RuntimeError(f"回潮守卫枚举受控文件须在 git 检出里跑（git ls-files 失败）：{tail}") from e
    for raw in out.stdout.split(b"\0"):
        if not raw:
            continue
        path = raw.decode()
        if path in _EXEMPT:
            continue
        try:
            with (ROOT / path).open("rb") as handle:  # 只读嗅探窗——不为 8KB 把整个文件读进来
                head = handle.read(8192)
        except FileNotFoundError:  # 受控但工作树里没有（删除未暂存）——文件不在，谈不上引用
            continue
        if b"\0" not in head:
            yield path


def test_no_references_outside_changelog():
    offenders = []
    for path in _tracked_text_files():
        if _RETIRED_PATTERN.search(path):  # 退役名作为文件名 / 目录名回潮——内容扫描不扫路径本身
            offenders.append(f"{path}:<路径>")
            continue
        offenders += [
            f"{path}:{number}"
            for number, line in enumerate(
                (ROOT / path).read_text(encoding="utf-8", errors="replace").splitlines(), start=1
            )
            if _RETIRED_PATTERN.search(line)
        ]

    assert offenders == [], f"退役旧物的引用面须清账（CHANGELOG 历史段除外）：{offenders}"
