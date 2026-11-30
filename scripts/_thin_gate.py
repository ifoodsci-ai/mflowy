"""瘦装门（#216 Q6.3/#217 + #210 + #243 单一安装形态；本地靶子 #290）：裸装聚合包 = CLI 完全面——
零本地建模重栈（重栈全进 model 包 [local]）。CI thin job 与 ``make gate-thin`` 调同一份脚本。

四段，全部在**裸装环境**里跑（开头自检：装了重栈即拒绝——在全量环境里跑过等于没跑）：

1. local 态（缺依赖 = 词表可见 + 编译期拒绝）：零重栈自证（optuna 除外——随 bo 硬依赖牵入，#175，
   by design）+ bo 工具可用 + 重栈节点条目 available=false 带原生原因 + 内置节点条目全部可读
   （#270：全词表无 upstream=null）+ RF 可用 + get-node-info 不可用形状 + 会话面只出可用
   （#271/#275）+ 引用不可用节点的 DAG 编译期被拒。
2. 非 local 态（mock provider 受理，#261 两态之二）：同重栈节点 available=true、schema 完整、
   方法清单五个内置方法全含、同一份 YAML 可编译；CLI ``hyperparameters_search`` 受理即返。
3. 瘦装会话远程冒烟（start→select_model→run_hpo→observe，#218）——住 ``_thin_session_smoke.py``。
4. CLI 冒烟（全部工具 -h 旗标面，瘦装可启）——住 ``make e2e-smoke``。

本地跑法（瘦装门此前只在 CI 跑，瘦装红了本地没有靶子——#261 的起因就是这个缺口）::

    make gate-thin

= 导出工作树（gitignore 生效——不带 .venv 与本地产物）到临时目录 → 裸装 ``uv sync --all-groups``
→ 在裸装环境里跑本脚本四段。不进 ``make test``（需要独立的裸装环境）；改到 ``extras.py`` /
重栈导入 / entry point 就跑一次。CI 已是裸装检出：thin job 直接 ``uv run python scripts/_thin_gate.py``。
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HEAVY = ("lightgbm", "xgboost", "catboost", "shap", "torch")

STEPS = """\
- load__file:
    name: 导入
    params:
      file_path: thin:gate

- x_y:
    name: 划分目标
    params:
      target: y

- cv__split:
    name: 划分

- model__XGB:
    name: 缺重栈的模型步
"""

MOCK_PROVIDER = '''"""瘦装门 mock provider：受理即返（remote 提交路径自证——零本地重栈依赖）。"""


class MockProvider:
    async def hyperparameters_search(
        self,
        *,
        modeling_steps: str,
        name: str,
        desc: str,
        resume_study_from: str | None = None,
        platform_experiment_id: str | None = None,
        inherit_platform_job_id: str | None = None,
        headers=None,
    ):
        from mflowy.model.job_provider.protocol import JobOutcome

        return JobOutcome.submitted(job_id="mock-job", platform_experiment_id="mock-exp")
'''

# 段 2 的进程内断言（另起进程带 provider 环境跑——可用性回调按执行模式现算，不与段 1 的 local 态同进程）
_NON_LOCAL_PROBE = """\
from mflowy.app.tools import get_node_info, list_nodes
from mflowy.model.tools import validate_modeling_steps

STEPS = %(steps)r
info = get_node_info("model", "XGB")
assert info["available"] is True and "reason" not in info, info
assert "n_estimators" in info["parameters_schema"]["properties"], info
# MLP 与 SHAP 链同态（#270）：available=true、不出 reason，MLP schema 完整
entries = {e["name"]: e for info in list_nodes() for e in info["nodes"]}
for key in ("model__MLP", "shap__explanation", "shap__load", "plot__sample_waterfall"):
    assert entries[key]["available"] is True and "reason" not in entries[key], entries[key]
assert "hidden_dims" in get_node_info("model", "MLP")["parameters_schema"]["properties"]
# 会话面随之放开（#271）：方法清单五个内置方法全含
from mflowy.model.registry import modeling_methods

assert sorted(modeling_methods()) == ["CAT", "LGBM", "MLP", "RF", "XGB"], modeling_methods()
res = validate_modeling_steps(STEPS)
assert res["valid"] is True, res
print("非 local 态契约成立：XGB/MLP/SHAP 链 available=true、schema 完整，方法清单五个内置方法全含，同一份 YAML 可编译")
"""


def _banner(text: str) -> None:
    print(f"\n=== 瘦装门 · {text} ===", flush=True)


def _assert_bare_environment() -> None:
    installed = [mod for mod in HEAVY if importlib.util.find_spec(mod) is not None]
    if installed:
        raise SystemExit(
            f"瘦装门须在裸装环境里跑——当前环境装了重栈 {installed}。"
            "本地用 make gate-thin（它导出工作树后裸装再跑本脚本）；CI 由 thin job 裸装后调用"
        )


def _clean_env() -> dict[str, str]:
    """子进程环境：开发机 shell 的 MFLOWY_* / MLFLOW_* 一律挡在外（与 e2e 调用骨架同尺）；遥测恒 off。"""
    inherited = {k: v for k, v in os.environ.items() if not k.startswith(("MFLOWY_", "MLFLOW_"))}
    return {**inherited, "MFLOWY_TELEMETRY": "off"}


def stage_local() -> None:
    """段 1：local 态断言。"""
    # 瘦装不装重栈：节点经 available_callback 声明可用性（#261/#270）——缺依赖 = 词表可见 + 编译期拒绝。
    # sklearn 经 mlflow 传递随行；optuna 随 bo 硬依赖牵入（#210，by design）。
    import pandas as pd
    from mflowy.app.tools import get_node_info, list_nodes
    from mflowy.bo.tools import bo_ask, bo_tell  # noqa: F401 —— bo 六工具随聚合安装完全在场（ask 恒本地）
    from mflowy.model.protocol import CVCard
    from mflowy.model.registry import modeling_methods, unavailable_methods
    from mflowy.model.tools import validate_modeling_steps

    ns = next(n for n in list_nodes(namespace="model") if n["namespace"] == "model")
    by = {e["name"]: e for e in ns["nodes"]}
    # 重栈节点（模块级零重栈导入）：条目可见、bindings 在、available=false、原因原生
    # （MLP 查 torch / pytorch_lightning 两件，先缺的 torch 为原因；SHAP 链 = 三个用 shap 的节点）
    catalog = list_nodes()
    entries = {e["name"]: e for info in catalog for e in info["nodes"]}
    for key, lib in (
        ("model__XGB", "xgboost"),
        ("model__LGBM", "lightgbm"),
        ("model__CAT", "catboost"),
        ("model__MLP", "torch"),
        ("shap__explanation", "shap"),
        ("shap__load", "shap"),
        ("plot__sample_waterfall", "shap"),
    ):
        e = entries[key]
        assert isinstance(e["upstream"], list) and e["available"] is False, e
        assert e["reason"] == f"No module named {lib!r}", e
    # 内置节点全部读得到条目（#270 收口：不再有靠 import 失败降级的）——全词表无 upstream=null
    unreadable = [name for name, e in entries.items() if e["upstream"] is None]
    assert not unreadable, f"瘦装下读不到条目的节点：{unreadable}"
    # RF 的模块级依赖只有 sklearn（硬依赖）：不声明回调，恒可用
    assert by["model__RF"]["available"] is True and "reason" not in by["model__RF"], by["model__RF"]
    requires = ns.get("requires", {})
    assert requires.get("XGB") == "local", f"requires 标注须 XGB→local，得到 {requires}"
    # get-node-info：不可用节点只回身份、available=false 与原生原因——不出 schema
    info = get_node_info("model", "XGB")
    assert info == {
        "key": "model__XGB",
        "namespace": "model",
        "node_name": "XGB",
        "available": False,
        "reason": "No module named 'xgboost'",
        "requires": "local",
    }, info
    # 会话面只出可用（#271/#275）：local 下方法清单只剩 RF，缺省候选不指派 baseline；
    # 点名 XGB 开局即拒并报原生原因
    assert sorted(modeling_methods()) == ["RF"], modeling_methods()
    assert sorted(unavailable_methods()) == ["CAT", "LGBM", "MLP", "XGB"], unavailable_methods()
    frame = pd.DataFrame({"x": range(30), "y": range(30)})
    card = CVCard.build(frame, target="y", task="regression", metric="mae", cv=3)
    assert [(c["method"], c["baseline"]) for c in card.candidates] == [("RF", False)], card.candidates
    try:
        CVCard.build(frame, target="y", task="regression", metric="mae", cv=3, candidates=[{"method": "XGB"}])
    except ValueError as e:
        assert "No module named 'xgboost'" in str(e), e
    else:
        raise AssertionError("点名当前环境不可用的方法须在开局被拒")
    # 引用不可用节点的 DAG 在编译期被拒（禁止执行）
    res = validate_modeling_steps(STEPS)
    assert res["valid"] is False, res
    assert "model__XGB" in res["error"] and "No module named 'xgboost'" in res["error"], res
    print(
        "local 态契约成立：XGB/LGBM/CAT/MLP/SHAP 链在 local 下不可用（词表可见 + 编译期拒绝），"
        "RF 可用，内置节点条目全部可读；bo 工具在场"
    )


def stage_non_local(scratch: Path) -> None:
    """段 2：非 local 态（mock provider 受理）——两态之二（#261）：进程内断言 + CLI 提交受理，各起一个子进程。"""
    mock_dir = scratch / "mockprov"
    mock_dir.mkdir(parents=True)
    (mock_dir / "mock_provider.py").write_text(MOCK_PROVIDER, encoding="utf-8")
    env = {**_clean_env(), "MFLOWY_JOB_PROVIDER": "mock_provider:MockProvider", "PYTHONPATH": str(mock_dir)}
    subprocess.run([sys.executable, "-c", _NON_LOCAL_PROBE % {"steps": STEPS}], env=env, cwd=str(REPO), check=True)
    import json

    # 当前裸装环境的 console script（不依赖 PATH；Windows 的 Scripts/ 下带 .exe）
    entry = next(
        (p for p in (Path(sys.executable).with_name(n) for n in ("mflowy", "mflowy.exe")) if p.is_file()), None
    )
    assert entry is not None, f"裸装环境缺 mflowy 入口（{Path(sys.executable).parent}）"
    kwargs = json.dumps({"modeling_steps": STEPS, "name": "thin-gate", "desc": "mock submit"}, ensure_ascii=False)
    proc = subprocess.run(
        [str(entry), "hyperparameters_search", "--kwargs-json", kwargs],
        env=env,
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    print(proc.stdout, end="")
    assert proc.returncode == 0 and "submitted" in proc.stdout, (
        f"CLI 提交未受理：rc={proc.returncode}\n{proc.stderr[-2000:]}"
    )


def stage_session_smoke() -> None:
    """段 3：瘦装会话远程冒烟（#218 第 5 条）。"""
    subprocess.run(
        [sys.executable, str(REPO / "scripts/_thin_session_smoke.py")], env=_clean_env(), cwd=str(REPO), check=True
    )


def stage_cli_smoke() -> None:
    """段 4：CLI 冒烟（全部工具 -h 旗标面）——规则单源住 ``make e2e-smoke``。"""
    subprocess.run(["make", "e2e-smoke"], env=_clean_env(), cwd=str(REPO), check=True)


def run_gate() -> int:
    """在裸装环境里跑四段。"""
    _assert_bare_environment()
    with tempfile.TemporaryDirectory(prefix="mflowy_thin_gate_") as td:
        stages = (
            ("local 态：零重栈 + 节点可用性（词表可见、编译期拒绝）", stage_local),
            ("非 local 态：mock provider 受理 + CLI 提交", lambda: stage_non_local(Path(td))),
            ("瘦装会话远程冒烟", stage_session_smoke),
            ("CLI 冒烟（全部工具 -h）", stage_cli_smoke),
        )
        for title, stage in stages:
            _banner(title)
            stage()
    print("\n瘦装门通过（四段）")
    return 0


def export_worktree(dest: Path) -> int:
    """导出工作树到 dest：git 列出的已跟踪 + 未忽略的未跟踪文件（不带 .venv 与本地产物）——检出的就是将要提交的东西。
    返回实际导出的文件数（已删未提交的条目 ls-files -c 仍列出，不计）。"""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "-co", "--exclude-standard"], cwd=str(REPO), capture_output=True, check=True
    ).stdout
    files = [p for p in listed.decode("utf-8").split("\0") if p]
    copied = 0
    for rel in files:
        src = REPO / rel
        if not src.is_file():  # 已删未提交的文件：ls-files -c 仍列出
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel)
        copied += 1
    return copied


def run_local() -> int:
    """``--local``：导出工作树 → 裸装 → 在裸装环境里跑四段（CI thin job 的本地镜像）。"""
    with tempfile.TemporaryDirectory(prefix="mflowy_gate_thin_") as td:
        exported = Path(td) / "src"
        exported.mkdir()
        count = export_worktree(exported)
        print(f"工作树导出 {count} 个文件 → {exported}")
        _banner("裸装（uv sync --all-groups，不带 [local]）")
        subprocess.run(["uv", "sync", "--all-groups"], cwd=str(exported), env=_clean_env(), check=True)
        subprocess.run(  # 经 uv 进裸装环境（venv 布局跨平台交给 uv），在导出目录里跑四段
            ["uv", "run", "python", "scripts/_thin_gate.py"], cwd=str(exported), env=_clean_env(), check=True
        )
    return 0


def main() -> int:
    return run_local() if "--local" in sys.argv[1:] else run_gate()


if __name__ == "__main__":
    sys.exit(main())
