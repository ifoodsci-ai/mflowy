"""model.loader 的模型名（#294 独立 CR 顺藤摸到）：身份键是 ``mflowy.node``（node_key 形），点式 ``mflowy.step``
随点式退役不再写入——此前 loader 只读点式，真跑里恒回 "model"，续跑 / prune 换成 loader 后对比图的模型列全同名。"""

import numpy as np
import pandas as pd
import pytest
from mflowy.model.model import loader as loader_module


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/tracking.db")
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/tracking.db")
    return mlflow


def _logged_run(mlflow, tags: dict) -> str:
    """按生产同款落一个 name='final' 的 ModelPipeline（_pipeline.save 单源：pickle 格式）。"""
    from mflowy.model.model._model import build_pipeline
    from mflowy.model.model._random_forest import model_cls
    from mflowy.model.model.types import TASKTYPE
    from mflowy.utils.mlflow import log_model

    x = pd.DataFrame({"f1": np.arange(20, dtype=float)})
    y = pd.DataFrame({"target": x.f1 * 3 + 1.0})
    pipe = build_pipeline(TASKTYPE.REGRESSION, model_cls, None, {"n_estimators": 5, "random_state": 0, "n_jobs": 1})
    pipe.fit(x, y)
    pipe.set_names(y.columns.tolist())
    with mlflow.start_run() as run:
        mlflow.set_tags(tags)
        log_model(pipe, name="final", input_example=x.head(1), serialization_format="pickle")
    return run.info.run_id


def test_name_comes_from_the_node_key_tag(tracking):
    run_id = _logged_run(tracking, {"mflowy.node": "model__RF"})

    assert loader_module.loader(run_id=run_id).name == "RF"


def test_legacy_dotted_step_tag_still_reads(tracking):
    run_id = _logged_run(tracking, {"mflowy.step": "model.XGB"})  # 旧库：只剩点式 tag

    assert loader_module.loader(run_id=run_id).name == "XGB"


def test_no_identity_tag_falls_back_to_generic_name(tracking):
    run_id = _logged_run(tracking, {})

    assert loader_module.loader(run_id=run_id).name == "model"


def test_node_key_wins_over_stale_dotted_tag(tracking):
    run_id = _logged_run(tracking, {"mflowy.node": "model__CAT", "mflowy.step": "model.?"})

    assert loader_module.loader(run_id=run_id).name == "CAT"
