"""测试与机器态隔离（#276）：真跑面里「缺省落 cwd」的第三方产物一律钉到本例 tmp——不动 cwd。

未绑定 task_dir 的用例从仓库根跑 pytest 时，两类第三方产物会写进仓库根（被 .gitignore 挡住
不显眼）：mlflow **默认实验**的工件根（cwd 相对的 ``./mlruns``——经 ensure_experiment 建的
实验带显式 artifact_location，不受影响）、CatBoost 的 ``train_dir``（缺省 cwd 相对的
``./catboost_info``）。根 conftest 的 autouse 夹具 ``_pin_cwd_artifact_roots`` 把两者钉到本例
tmp；本文件钉住这件事，并钉住会话级守卫 ``_repo_tree_stays_clean`` 的检测面（守卫本体住根
conftest——它得对整场会话生效，住进某个测试模块就只盯那个模块之后的部分）。

契约钉法：夹具只改环境落点、不替身行为——两条用例都真调第三方库（裸 fluent 的默认实验 /
CatBoost 估计器参数面），断言解析出的落点在本例 tmp 之下。
"""

import pathlib

import pytest
from _load_root_conftest import root_conftest

ROOT = pathlib.Path(__file__).parent.parent


def test_mlflow_default_experiment_artifacts_land_under_tmp(tmp_path):
    """裸 fluent 的默认实验（不经 ensure_experiment）：工件根落本例 tmp，不落 cwd 的 ``./mlruns``。"""
    import mlflow
    from mflowy.utils.mlflow import setup
    from mflowy.utils.path import file_uri_to_local_path

    setup()
    with mlflow.start_run(run_name="isolation-probe") as run:
        artifact_root = pathlib.Path(file_uri_to_local_path(run.info.artifact_uri or ""))
    assert artifact_root.resolve().is_relative_to(tmp_path.resolve()), (
        f"默认实验工件根落在本例 tmp 之外：{artifact_root}（cwd 相对的 ./mlruns 即仓库根污染成因）"
    )


def test_catboost_train_dir_lands_under_tmp(tmp_path):
    """CatBoost 的 train_dir（缺省 cwd 相对的 ``./catboost_info``）落本例 tmp：参数面与真跑落点两面都钉。"""
    catboost = pytest.importorskip("catboost")  # 瘦装无重栈：夹具同样按 ImportError 跳过
    import pandas as pd

    estimator = catboost.CatBoostRegressor(iterations=2, verbose=False)
    train_dir = pathlib.Path(estimator.get_params()["train_dir"])
    assert train_dir.resolve().is_relative_to(tmp_path.resolve()), f"CatBoost train_dir 落在本例 tmp 之外：{train_dir}"
    x = pd.DataFrame({"a": [float(i) for i in range(12)]})
    y = pd.Series([float(i % 2) for i in range(12)])
    estimator.fit(x, y)  # 真跑：训练快照落 train_dir
    assert train_dir.is_dir(), f"fit 后 train_dir 应已建出：{train_dir}"
    assert not (ROOT / "catboost_info").exists(), "fit 把 catboost_info 写进了仓库根"


def test_explicit_train_dir_is_respected(tmp_path):
    """夹具只补缺省：显式给了 train_dir 的估计器原样保留（不改写调用方意图）。"""
    catboost = pytest.importorskip("catboost")

    given = tmp_path / "my_train_dir"
    estimator = catboost.CatBoostRegressor(iterations=1, train_dir=str(given))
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
