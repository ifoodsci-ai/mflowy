"""测试与机器态隔离（#276）：「缺省落 cwd」的第三方产物不落仓库根——生产侧收敛到任务锚，测试侧只钉绕过生产入口的那条路。

- **生产侧**（#294 全局收敛）：CatBoost ``train_dir`` 与 mlflow 默认实验的工件根都随任务锚
  （``mflowy.utils.path.task_artifact_dir`` 单源）——用例把锚指到本例 tmp，真调第三方库验证落点。
- **测试侧**：未经 ``setup()`` 直接用裸 fluent 的用例走不到生产入口，根 conftest 的 autouse 夹具
  ``_pin_mlflow_default_artifact_root`` 把 mlflow 默认实验的工件根钉到本例 tmp（store 构造期的缺省根
  环境变量，mlflow 私有名——本文件真调验证，升级若改名即红）。

本文件同时钉住会话级守卫 ``_repo_tree_stays_clean`` 的检测面（守卫本体住根 conftest——它得对整场
会话生效，住进某个测试模块就只盯那个模块之后的部分）。
"""

import pathlib

import pytest
from _load_root_conftest import root_conftest

ROOT = pathlib.Path(__file__).parent.parent


def test_mlflow_default_experiment_artifacts_follow_task_anchor(tmp_path, monkeypatch):
    """默认追踪库路径（生产侧）：setup() 把 mlflow 默认实验的工件根一并收到 ``<任务锚>/.mlruns``——
    去掉根 conftest 的测试侧钉，真调 mlflow（私有环境变量名在这里得到验证）。"""
    import mlflow
    from mflowy.utils.mlflow import DEFAULT_ARTIFACT_ROOT_ENV, setup
    from mflowy.utils.path import file_uri_to_local_path, reset_task_dir, set_task_dir

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv(DEFAULT_ARTIFACT_ROOT_ENV, raising=False)
    token = set_task_dir(tmp_path / "anchor.csv")
    try:
        setup()
        with mlflow.start_run(run_name="isolation-probe") as run:
            artifact_root = pathlib.Path(file_uri_to_local_path(run.info.artifact_uri or ""))
    finally:
        reset_task_dir(token)
    expected = (tmp_path / ".mlruns").resolve()
    assert artifact_root.resolve().is_relative_to(expected), (
        f"默认实验工件根没落在任务锚的 .mlruns 下：{artifact_root}（期望在 {expected} 之下——"
        "落 cwd 相对的 ./mlruns 即工作目录污染成因；mlflow 改了这个环境变量名也会这样红）"
    )


def test_catboost_train_dir_follows_task_anchor(tmp_path):
    """生产侧：估计器构造即补缺省 ``train_dir = <任务锚>/catboost_info``——参数面与真跑落点两面都钉。"""
    pytest.importorskip("catboost")  # 瘦装无重栈
    import pandas as pd
    from mflowy.model.model._catboost import model_cls
    from mflowy.model.model.types import TASKTYPE
    from mflowy.utils.path import reset_task_dir, set_task_dir

    token = set_task_dir(tmp_path / "anchor.csv")
    try:
        estimator = model_cls[TASKTYPE.REGRESSION](iterations=2, verbose=False)
        train_dir = pathlib.Path(estimator.get_params()["train_dir"])
        assert train_dir == tmp_path / "catboost_info", f"CatBoost train_dir 没跟任务锚：{train_dir}"
        x = pd.DataFrame({"a": [float(i) for i in range(12)]})
        y = pd.Series([float(i % 2) for i in range(12)])
        estimator.fit(x, y)  # 真跑：训练快照落 train_dir
    finally:
        reset_task_dir(token)
    assert train_dir.is_dir(), f"fit 后 train_dir 应已建出：{train_dir}"
    assert not (ROOT / "catboost_info").exists(), "fit 把 catboost_info 写进了仓库根"


def test_explicit_train_dir_is_respected(tmp_path):
    """只补缺省：显式给了 train_dir 的估计器原样保留（不改写调用方意图）。"""
    pytest.importorskip("catboost")

    from mflowy.model.model._catboost import model_cls
    from mflowy.model.model.types import TASKTYPE
    from mflowy.utils.path import reset_task_dir, set_task_dir

    given = tmp_path / "my_train_dir"
    token = set_task_dir(tmp_path / "anchor.csv")
    try:
        estimator = model_cls[TASKTYPE.CLASSIFICATION](iterations=1, train_dir=str(given))
    finally:
        reset_task_dir(token)
    assert pathlib.Path(estimator.get_params()["train_dir"]) == given


# ── 会话级守卫的检测面（守卫本体 = 根 conftest 的 `_repo_tree_stays_clean`）──────────────────


def test_guard_sees_a_new_file_anywhere_in_the_tree():
    """新文件无论落在仓库树的哪一层都进快照（此前只比顶层条目名——tests/mlruns/ 这类嵌套泄漏看不见）。
    探针文件用毕即删：本例结束时树复原，守卫在会话末尾的比对不受影响。"""
    probe = ROOT / "packages" / "utils" / "mflowy" / "leak_probe_by_guard_test.tmp"
    guard = root_conftest()
    before = guard._tree_residue()
    assert before is not None, "本测须在 git 检出里跑（守卫对非 git 目录不生效）"
    probe.write_text("x", encoding="utf-8")
    try:
        assert root_conftest()._tree_residue() - before == {f"?? {probe.relative_to(ROOT)}"}
    finally:
        probe.unlink()
    assert root_conftest()._tree_residue() == before


def test_guard_ignores_tooling_artifacts():
    """豁免面只有工具链自身的落点：快照里不出现 __pycache__ / .pytest_cache / .ruff_cache / .coverage。"""
    snapshot = root_conftest()._tree_residue()
    assert snapshot is not None
    leaked_allowlisted = [
        line
        for line in snapshot
        if any(part in root_conftest()._TOOLING_ARTIFACTS for part in pathlib.Path(line[3:]).parts)
    ]
    assert not leaked_allowlisted, leaked_allowlisted[:5]


# 守卫本体（根 conftest 的会话级 autouse 夹具 `_repo_tree_stays_clean`）的端到端牙齿不在此自测：
# 要让它红须往树里留文件直到会话结束——那会让本会话真的失败。验证方式 = 人为放一条泄漏用例跑一次
# 子集，确认 teardown ERROR 且退出码非零（#294 CR 时实测过）。
