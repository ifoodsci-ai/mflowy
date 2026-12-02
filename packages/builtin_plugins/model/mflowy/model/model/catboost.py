"""CatBoost 模型实现 - @node 实体函数模式（#62 两行为派生）"""

from __future__ import annotations

import logging
from typing import Annotated

from mflowy.driver.node import node
from mflowy.model.extras import check_model_runtime_available
from mflowy.model.middlewares import warn_min_samples
from mflowy.model.model._split import TrainSplit
from mflowy.model.model.study import ContinuousSpace, DiscreteSpace
from mflowy.utils.constants import RANDOM_STATE
from sklearn.compose import ColumnTransformer

from ._pipeline import hyperparameters_search, search_evidence, training
from .types import MetricName
from .utils import infer_metric, make_machinery

logger = logging.getLogger(__name__)


def _model_cls():
    from ._catboost import model_cls

    return model_cls


# design_hint：机器面验证门的判据（节点的附带说明，经 get-node-info 下发）——
# 三键语义与声明义务见 model README「方法清单声明义务」节
@node(
    warn_min_samples,
    namespace="model",
    available_callback=check_model_runtime_available("catboost"),
    extra={"design_hint": {"cat_support": "native", "scaling_need": False, "min_samples": 30}},
)
def CAT(
    train_split: TrainSplit,
    x_preprocessors: ColumnTransformer | None = None,
    n_trials: Annotated[int, "优化试验次数"] = 100,
    inherit_study_run_id: Annotated[
        str | None,
        "增量续跑源模型步 run_id（#244 节点参数寻址）：解析其 study 工件——tag 相对路径零拷贝直驻增量"
        "（缺件回退 download）；多 model 节点各自寻址互不污染，仅 search 行为（参数含搜索空间）可用",
    ] = None,
    scoring: Annotated[MetricName | None, "评估指标，None 时按任务自动选（回归 MAE/分类 F1）"] = None,
    depth: Annotated[int | ContinuousSpace[int], "树深度（仅 grow_policy=SymmetricTree/Depthwise）"] = ContinuousSpace(
        3, 10, 1
    ),
    grow_policy: Annotated[str, "生长策略 (SymmetricTree/Depthwise/Lossguide)"] = "SymmetricTree",
    learning_rate: Annotated[float | ContinuousSpace[float], "学习率（步长收缩）"] = ContinuousSpace(0.005, 0.3, "log"),
    iterations: Annotated[int | DiscreteSpace[int], "迭代次数（树数量）"] = 100,
    l2_leaf_reg: Annotated[float | ContinuousSpace[float], "L2 正则化系数"] = ContinuousSpace(1e-8, 10.0, "log"),
    random_strength: Annotated[float | ContinuousSpace[float], "随机性强度"] = ContinuousSpace(0.0, 10.0),
    bagging_temperature: Annotated[
        float | ContinuousSpace[float], "贝叶斯 bootstrap 温度（仅 bootstrap_type=Bayesian）"
    ] = ContinuousSpace(0.0, 10.0),
    bootstrap_type: Annotated[str, "bootstrap 类型 (Bayesian/Bernoulli/MVS)"] = "Bayesian",
    border_count: Annotated[int | DiscreteSpace[int], "数值特征分箱数"] = DiscreteSpace([32, 64, 128, 192, 254]),
    early_stopping_rounds: Annotated[int | None, "早停轮数（仅最终训练生效，trial 阶段关闭），None 关闭早停"] = 60,
    random_state: Annotated[int, "随机种子"] = RANDOM_STATE,
    verbose: Annotated[bool, "是否输出训练日志"] = False,
):
    """CatBoost，GBDT 系列基线模型；``grow_policy`` 默认 SymmetricTree，``bootstrap_type`` 默认 Bayesian 配合 ``bagging_temperature``。

    两行为派生（#62，``extract_search_spaces`` 空否即判据）：参数含搜索空间 →
    **hyperparameters_search 行为**（inner CV 选参，不终训不碰 holdout）；全 pin →
    **training 行为**（全量拟合 + holdout 终评 + loader）。

    参数空间覆盖 depth/grow_policy/learning_rate/iterations/l2_leaf_reg/border_count 等；``scoring`` 为 None 时按 task 自动推断（回归 MAE / 分类 F1）。CatBoost 用 SymmetricTree + Bayesian bootstrap 的稳健场景（对小规模数据方差小）。
    """
    split = train_split
    metric = scoring or infer_metric(split.task)
    make_pipe, initial_params, param_space = _machinery(
        split.task,
        x_preprocessors,
        seed=random_state,
        depth=depth,
        grow_policy=grow_policy,
        learning_rate=learning_rate,
        iterations=iterations,
        l2_leaf_reg=l2_leaf_reg,
        random_strength=random_strength,
        bagging_temperature=bagging_temperature,
        bootstrap_type=bootstrap_type,
        border_count=border_count,
        early_stopping_rounds=early_stopping_rounds,
        verbose=verbose,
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
        return search_evidence(study, "CAT", metric)
    return training(split, "CAT", make_pipe, initial_params, scoring=scoring)  # training 行为


# 两行为共享的 estimator 机器：签名超参由节点体显式传入（缺省单一真源 = 签名）；seed 归一 random_seed
_machinery = make_machinery(_model_cls, seed_key="random_seed")
