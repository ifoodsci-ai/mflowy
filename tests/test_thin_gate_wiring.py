"""瘦装门单源接线（#290）：CI thin job 与 ``make gate-thin`` 调同一份 ``scripts/_thin_gate.py``。

瘦装门此前只在 CI 跑（断言内联在 ci.yml），本地没有靶子——#261 的起因。接线错了门禁会静默失真
（CI 与本地各跑一份、漂移后本地绿 CI 红），所以钉住：thin job 只负责裸装后调脚本、不内联断言；
``make gate-thin`` 调同一脚本的 ``--local``；脚本开头自检——在全量环境里跑过等于没跑。
"""

import importlib.util
import pathlib
import re
import subprocess
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).parent.parent
CI = ROOT / ".github" / "workflows" / "ci.yml"
MAKEFILE = ROOT / "Makefile"
SCRIPT = ROOT / "scripts" / "_thin_gate.py"
GATE_COMMAND = "uv run python scripts/_thin_gate.py"


def _ci() -> dict:
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


def test_thin_job_calls_the_script_and_inlines_nothing():
    """thin job = 裸装 + 调脚本，别无其它（会话冒烟与 CLI 冒烟也住脚本四段里）。"""
    job = _ci()["jobs"]["thin"]
    runs = [step["run"] for step in job["steps"] if "run" in step]
    assert runs == ["uv sync --all-groups", GATE_COMMAND], runs
    assert "python - <<" not in CI.read_text(encoding="utf-8"), "CI 里不得内联 python 断言——门禁规则住脚本单源"


def _is_index_override(key: str) -> bool:
    """uv 的索引覆写旋钮：UV_DEFAULT_INDEX / UV_INDEX / UV_INDEX_URL / UV_EXTRA_INDEX_URL / 动态 UV_INDEX_<NAME>。"""
    return key in ("UV_DEFAULT_INDEX", "UV_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL") or key.startswith("UV_INDEX_")


_INDEX_FLAGS = ("--default-index", "--index-url", "--index ", "--extra-index-url")


def _index_overrides(ci: dict) -> list[str]:
    """全工作流的索引覆写携带点：workflow / job / step 三级 env 的键 + 步骤 run 里的行内 env 前缀与旗标。"""
    found = [f"workflow env: {k}" for k in (ci.get("env") or {}) if _is_index_override(k)]
    for job, spec in ci["jobs"].items():
        found += [f"{job} env: {k}" for k in (spec.get("env") or {}) if _is_index_override(k)]
        for step in spec["steps"]:
            found += [f"{job} / {step.get('name')} env: {k}" for k in (step.get("env") or {}) if _is_index_override(k)]
            for line in str(step.get("run") or "").splitlines():
                stripped = line.strip()
                if any(stripped.startswith(k) or f" {k}=" in stripped for k in ("UV_DEFAULT_INDEX", "UV_INDEX")) or any(
                    flag in stripped for flag in _INDEX_FLAGS
                ):
                    found.append(f"{job} / {step.get('name')} run: {stripped}")
    return found


def test_lint_job_checks_the_lockfile_before_install():
    """锁文件是否最新有门（#290 债务②）：在安装之前校验；全工作流不再有索引覆写——安装与校验同一源
    （锁里的源），否则 CI 重解析后把锁改写成另一个形态、下一步又锁回去。覆写携带点逐个查：三级 env
    与步骤 run 里的行内 env / 旗标（独立 CR：只盯步骤级 UV_DEFAULT_INDEX 有盲区）。"""
    ci = _ci()
    steps = ci["jobs"]["lint"]["steps"]
    names = [step.get("name", step.get("uses")) for step in steps]
    check = names.index("Lockfile is current (uv lock --check)")
    install = names.index("Install dev deps")
    assert check < install
    assert _index_overrides(ci) == [], f"这些地方还带着索引覆写（#295 试验已证可去）：{_index_overrides(ci)}"


def test_index_override_detector_catches_every_carrier():
    """探测器本身有牙：三级 env、行内 env 前缀、索引旗标、动态 UV_INDEX_<NAME> 都得抓到；正常步骤不误报。"""
    ci = {
        "env": {"UV_INDEX": "x"},
        "jobs": {
            "a": {
                "env": {"UV_INDEX_URL": "x", "MFLOWY_TELEMETRY": "off"},
                "steps": [{"name": "s1", "run": "UV_DEFAULT_INDEX=https://pypi.org/simple uv sync", "env": {}}],
            },
            "b": {"steps": [{"name": "s2", "run": "uv sync --default-index https://pypi.org/simple", "env": {}}]},
            "c": {"steps": [{"name": "s3", "run": "uv run make lint", "env": {"UV_INDEX_TORCH": "x", "PATH": "/bin"}}]},
            "d": {"steps": [{"name": "s4", "run": "uv sync --all-groups", "env": {"MFLOWY_TELEMETRY": "off"}}]},
        },
    }

    found = _index_overrides(ci)

    assert sorted(found) == [
        "a / s1 run: UV_DEFAULT_INDEX=https://pypi.org/simple uv sync",
        "a env: UV_INDEX_URL",
        "b / s2 run: uv sync --default-index https://pypi.org/simple",
        "c / s3 env: UV_INDEX_TORCH",
        "workflow env: UV_INDEX",
    ]


def test_make_gate_thin_runs_the_same_script():
    makefile = MAKEFILE.read_text(encoding="utf-8")
    recipe = re.search(r"^gate-thin:\n((?:\t.*\n)+)", makefile, re.MULTILINE)
    assert recipe and recipe.group(1) == "\tuv run python scripts/_thin_gate.py --local\n", (
        "make gate-thin 须调同一脚本的 --local"
    )
    assert "gate-thin" in makefile.splitlines()[0], "gate-thin 须进 .PHONY"
    assert "make gate-thin" in makefile  # help 清单里有一行


def test_script_wires_all_four_stages():
    """四段都在 run_gate 的阶段表里（删段即红）：local 态 / 非 local 态 / 会话冒烟 / CLI 冒烟。"""
    source = SCRIPT.read_text(encoding="utf-8")
    body = source[source.index("def run_gate()") : source.index("def export_worktree")]
    for stage in ("stage_local", "stage_non_local", "stage_session_smoke", "stage_cli_smoke"):
        assert stage in body, f"run_gate 缺阶段 {stage}"


@pytest.mark.skipif(
    importlib.util.find_spec("xgboost") is None, reason="本环境是瘦装——脚本会真的跑整门，自检用例无靶子"
)
def test_script_refuses_a_full_environment():
    """全量环境（装了重栈）里直接跑脚本 = 没跑：自检拒绝、非零退出、指引 make gate-thin。"""
    proc = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, check=False, cwd=str(ROOT))
    assert proc.returncode != 0
    assert "make gate-thin" in proc.stderr and "瘦装门须在裸装环境里跑" in proc.stderr
