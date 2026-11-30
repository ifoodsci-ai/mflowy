"""通用模型加载 node。

产物契约：训练步在 parent run 上以 name="final" 持久化唯一 ModelPipeline
（mlflow.sklearn）；本 handler按 source_run_id 取回，惰性恢复为 ModelLoader 门面。
旧 fold 产物（v0.1.x 的 ``{flavor}_{i}`` 命名模型）已废弃——未命中即明确报错指引重训。
"""

from __future__ import annotations

from typing import Annotated

from mflowy.driver.config import split_node_key
from mflowy.driver.node import node

from ._pipeline import OOF_HALF_WIDTH_TAG
from .artifacts import ModelLoader


def _model_name(run) -> str:
    """run → 模型名（对比图的模型标签、门面身份）。

    现行身份键是 ``mflowy.node``（node_key 形，如 ``model__RF`` → "RF"）。点式 ``mflowy.step``
    （``model.RF``）随点式身份退役不再写入——此前这里只读它，真跑里恒回 "model"：续跑 / prune 把 model
    步换成 loader 后，对比图的模型列全同名（#294 独立 CR 顺藤摸到）。旧库只有点式 tag 的照旧可读。"""
    node = run.data.tags.get("mflowy.node")
    if node:
        return split_node_key(node)[1]
    return run.data.tags.get("mflowy.step", "model").removeprefix("model.") or "model"


@node(namespace="model")
def loader(
    run_id: Annotated[str, "训练 model 步骤所在 Run 的 id，e.g. <RunInfo: ..., run-id=xxx>"],
):
    """model.loader：从指定 run 恢复唯一最终模型（name='final' 的 ModelPipeline），返回 ModelLoader 门面。

    五 flavor 共用同一路径（产物格式单一：恒 sklearn Pipeline，分界是 pipeline 组成而非 flavor）；
    身份取自 run 的 ``mflowy.node`` tag（如 ``model__XGB`` → "XGB"；旧库的点式 ``mflowy.step`` 仍可读）。
    模型按需惰性加载。

    #80/#164 回归区间原料：run 带 ``mflowy.oof_half_width`` tag（run_hpo 会话链 →
    final 复制）时随门面附带（``oof_half_width``），predict 出 ``y_pred_lo/hi``；
    无 tag（DAG 训练直产物 / 分类）= None，predict 点值输出。
    """
    import json

    import mlflow

    run = mlflow.get_run(run_id)
    models = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"name = 'final' AND source_run_id = '{run_id}'",
        output_format="list",
    )
    if not models:
        step = run.data.tags.get("mflowy.node") or run.data.tags.get("mflowy.step", "?")  # 现行键优先，旧库点式兜底
        raise ValueError(
            f"run {run_id} 没有 name='final' 的模型产物（该 run 的节点为 {step}）。"
            "旧 fold 产物（{flavor}_{i} 命名模型）已随 v0.2 契约废弃——请用原 YAML 重训后再引用。"
        )
    name = _model_name(run)
    w = run.data.tags.get(OOF_HALF_WIDTH_TAG)
    return ModelLoader(name=name, _model_uri=models[0].model_uri, oof_half_width=json.loads(w) if w else None)
