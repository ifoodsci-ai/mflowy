"""RandomForest 模型实现 - @node 实体函数模式（#62 两行为派生）"""

from __future__ import annotations

import logging
from typing import Annotated

from mflowy.driver.node import node
from mflowy.model.middlewares import warn_min_samples
from mflowy.model.model._split import TrainSplit
from mflowy.model.model.study import ContinuousSpace, DiscreteSpace
from mflowy.utils.constants import RANDOM_STATE
from mflowy.utils.logging import is_verbose
from sklearn.compose import ColumnTransformer

from ._pipeline import hyperparameters_search, search_evidence, training
from .types import MetricName
from .utils import infer_metric, make_machinery

logger = logging.getLogger(__name__)


def _model_cls():
    from ._random_forest import model_cls

    return model_cls


# design_hint：机器面验证门的判据（节点的附带说明，经 get-node-info 下发）——
# 三键语义与声明义务见 model README「方法清单声明义务」节
@node(
    warn_min_samples,
    namespace="model",
    extra={"design_hint": {"cat_support": "encode", "scaling_need": False, "min_samples": 30}},
)
def RF(
    train_split: TrainSplit,
    x_preprocessors: ColumnTransformer | None = None,
    n_trials: Annotated[int, "优化试验次数"] = 100,
    inherit_study_run_id: Annotated[
        str | None,
        "增量续跑源模型步 run_id（#244 节点参数寻址）：解析其 study 工件——tag 相对路径零拷贝直驻增量"
        "（缺件回退 download）；多 model 节点各自寻址互不污染，仅 search 行为（参数含搜索空间）可用",
    ] = None,
    scoring: Annotated[MetricName | None, "评估指标，None 时按任务自动选（回归 MAE/分类 F1）"] = None,
    n_estimators: Annotated[int | DiscreteSpace[int], "树数量"] = 100,
    max_depth: Annotated[int | ContinuousSpace[int], "树最大深度"] = ContinuousSpace(3, 10, 1),
    min_samples_split: Annotated[int | ContinuousSpace[int], "分裂所需最小样本数"] = ContinuousSpace(2, 20, 1),
    min_samples_leaf: Annotated[int | ContinuousSpace[int], "叶子最小样本数"] = ContinuousSpace(5, 50, 1),
    max_features: Annotated[str | DiscreteSpace[str], "分裂时考虑的特征数 (sqrt/log2)"] = DiscreteSpace(
        [
            "sqrt",
            "log2",
        ]
    ),
    ccp_alpha: Annotated[float | ContinuousSpace[float], "最小成本复杂度剪枝参数"] = ContinuousSpace(0.0, 0.1),
    max_samples: Annotated[float | None, "bootstrap 采样比例"] = 0.8,
    random_state: Annotated[int, "随机种子"] = RANDOM_STATE,
):
    """RandomForest，bagging 系列基线模型；``oob_score=True`` 固定启用袋外评估，无独立 val/loss_curve 概念。

    两行为派生（#62，``extract_search_spaces`` 空否即判据）：参数含搜索空间 →
    **hyperparameters_search 行为**——inner CV 选参（θ*/u_inner 证据，不终训不碰
    holdout，配 hyperparameters_search 工具做候选扫描）；全 pin（空间空）→
    **training 行为**——全量拟合 + holdout 终评 + loader（modeling 工具/plan 重放的生产路径）。

    参数空间覆盖 n_estimators/max_depth/min_samples_split/min_samples_leaf/max_features/ccp_alpha/max_samples；``scoring`` 为 None 时按 task 自动推断（回归 MAE / 分类 F1）；``max_samples`` 默认 0.8 bootstrap 采样比例。
    """
    split = train_split
    metric = scoring or infer_metric(split.task)
    make_pipe, initial_params, param_space = _machinery(
        split.task,
        x_preprocessors,
        seed=random_state,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        ccp_alpha=ccp_alpha,
        max_samples=max_samples,
    )
    if inherit_study_run_id is not None and not param_space:
        raise ValueError("inherit_study_run_id 仅 search 行为（参数含搜索空间）可用——全 pin = training 行为无 study")
    if param_space:  # search 行为：只碰 inner CV，产物 = 搜索证据
        study = hyperparameters_search(
            param_space,
            scoring=metric,
            n_trials=n_trials,
            split=split,
            make_pipe=make_pipe,
            base_params=initial_params,
            seed=random_state,
            inherit_study_run_id=inherit_study_run_id,
        )
        return search_evidence(study, "RF", metric)
    return training(split, "RF", make_pipe, initial_params, scoring=scoring)  # training 行为


# 两行为共享的 estimator 机器：签名超参由节点体显式传入（缺省单一真源 = 签名）∪ 机器参数
# fixed；seed 归一 random_state
_machinery = make_machinery(_model_cls, fixed={"oob_score": True, "verbose": int(is_verbose())})
