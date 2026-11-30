"""模型方法模块共用的工具函数。

estimator 入口与输入校验（``as_y_frame`` / ``validate_input``）、任务→指标推断（``infer_metric``）、签名即搜索空间的反射面（``extract_search_spaces`` / ``method_param_defaults``）、estimator 机器闭包（``make_machinery``）、搜索空间的 JSON 往返与归一（``space_to_json`` / ``space_from_json`` / ``normalize_space``）。训练循环本体不在本模块（``_pipeline``）。
"""

from __future__ import annotations

import logging
from collections.abc import Sized
from typing import Any

import numpy as np
import pandas as pd
from mflowy.model.model.study import ContinuousSpace, DiscreteSpace, ParameterSearchSpace

from .types import TASKTYPE, MetricName

logger = logging.getLogger(__name__)


def as_y_frame(y) -> pd.DataFrame:
    """estimator fit 入口的 y 双态归一（B2，#72）：DataFrame 原样；Series/ndarray 视
    目标列包 DataFrame（列名合成 ``target{i}``——仅进 MLP head 键，oof 外层由真
    ``y_train.columns`` 命名，合成名不外泄）。

    毒源：sklearn ``cross_val_predict`` 对分类 + proba 族方法走 ``encode=True``
    （asarray + LabelEncoder）→ estimator fit 收 2D ndarray——五个内置方法 fit 原假设
    DataFrame（``.iloc``/``.columns``/``.to_numpy``）必炸；DAG 路径 y 恒
    DataFrame 幸免。
    """
    if isinstance(y, pd.DataFrame):
        return y
    if isinstance(y, pd.Series):
        return y.to_frame()
    arr = np.asarray(y)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"y 须为 1D/2D（DataFrame/ndarray），got shape {arr.shape}")
    return pd.DataFrame(
        arr,
        columns=[f"target{i}" for i in range(arr.shape[1])],  # type: ignore[reportArgumentType]  # pandas 无 py.typed：columns 形参 Axes 联合推断不含 list[str]
    )


def validate_input(X: Sized, y: Sized) -> None:
    """验证输入数据（监督学习：X/y 恒成对）"""
    if len(X) != len(y):
        raise ValueError(f"X 和 y 长度不匹配: {len(X)} vs {len(y)}")


def infer_metric(task: TASKTYPE) -> MetricName:
    """根据任务类型推断默认评估指标"""
    if task == TASKTYPE.REGRESSION:
        return MetricName.MAE
    elif task == TASKTYPE.CLASSIFICATION:
        return MetricName.F1
    else:
        raise ValueError(f"未知任务类型: {task}")


def extract_search_spaces(
    hyper_params: dict[str, Any],
) -> tuple[dict[str, int | float | str], dict[str, ParameterSearchSpace]]:
    params = {}
    params_space = {}
    for name, p in hyper_params.items():
        if p is None:
            continue
        if isinstance(p, (ContinuousSpace, DiscreteSpace)):
            params_space[name] = p
        else:
            params[name] = p
    return params, params_space


# 方法签名用户超参面的 plumbing 排除集：参数边两件（train_split / x_preprocessors）由 plan 装配、搜索编排两件
# （n_trials / scoring）不是超参、random_state 由 seed 专用动作归一。公开常量：registry.method_face（经
# method_param_defaults）与 session 的 set_hp 守卫复用同一份词表（单源——第二份拷贝即分叉债）
MACHINERY_SKIP = frozenset({"train_split", "x_preprocessors", "n_trials", "scoring", "random_state"})


def method_param_defaults(entry) -> dict[str, Any]:
    """方法节点用户超参缺省值 = 冻结面过滤派生（#141——#62 时代活反射提取器的等价重述）：
    (``param_fields`` 带默认 ∪ ``upstreams_schema`` 可选边默认) − ``MACHINERY_SKIP``
    ——五个内置方法键集与默认值本尊实测全等（对账钉测以活签名为独立 oracle 锁定）。"""
    out = {k: d for k, (_, d) in entry.param_fields.items() if d is not ... and k not in MACHINERY_SKIP}
    out.update({e.name: e.default for e in entry.upstreams_schema if e.optional and e.name not in MACHINERY_SKIP})
    return out


def make_machinery(model_cls_of, fixed: dict | None = None, seed_key: str = "random_state", skip=()):
    """方法节点两行为派生共享的 estimator 机器（#62）。

    ``hyper`` 只由 ``fixed``（oob_score/verbose 等非签名的机器参数）与调用方的
    ``overrides`` 组成——不查注册表、不兜底签名缺省：签名超参由节点体显式传全
    （契约测试静态钉住——漏传 = 该参数静默落到 estimator 自身缺省）；``skip`` =
    不进 estimator 参数的签名参数（如 LGBM 的 early_stopping_rounds 走 fit_params），
    出现在 ``fixed`` 或 ``overrides`` 即 raise。调用面 ``(task, x_preprocessors,
    seed=None, **overrides) -> (make_pipe, base_params, param_space)``——overrides
    标量 = pin、Space = 收窄，seed 经 ``seed_key`` 归一进参数面。
    """
    fixed = dict(fixed or {})
    excluded = frozenset(skip)
    if clash := fixed.keys() & excluded:
        raise ValueError(f"fixed 含 skip 声明的参数 {sorted(clash)}——skip 的名字不进 estimator 参数面")

    def machinery(task, x_preprocessors=None, seed=None, **overrides):
        from ._model import build_pipeline

        if clash := overrides.keys() & excluded:
            raise ValueError(
                f"override 含 skip 声明的参数 {sorted(clash)}——skip 的名字不进 estimator 参数面（走各自的通道，如 fit_params）"
            )
        model_cls = model_cls_of()

        def make_pipe(**params):
            return build_pipeline(task, model_cls, x_preprocessors, params)

        hyper = {**fixed, **overrides}
        if seed is not None:
            hyper[seed_key] = seed
        initial_params, param_space = extract_search_spaces(hyper)
        return make_pipe, initial_params, param_space

    return machinery


def space_to_json(space) -> dict:
    """Space → manifest/卡 JSON 形态（光标单表 H 的空间槽位与卡 hints 共用的持久化格式）。"""
    from mflowy.model.model.study import ContinuousSpace, DiscreteSpace

    if isinstance(space, ContinuousSpace):
        return {"kind": "continuous", "lo": space.start, "hi": space.end, "step": space.step}
    if isinstance(space, DiscreteSpace):
        return {"kind": "discrete", "values": list(space)}
    raise TypeError(f"未知空间类型 {type(space).__name__}")


def space_from_json(data: dict):
    """JSON 形态 → Space 本体（session 光标单表 H 空间槽位的运行期重建）。"""
    from mflowy.model.model.study import ContinuousSpace, DiscreteSpace

    if data["kind"] == "continuous":
        return ContinuousSpace(data["lo"], data["hi"], data["step"])
    return DiscreteSpace(data["values"])


def normalize_space(param: str, declared, value):
    """用户空间声明（[lo,hi] / [lo,hi,step] / [v1,v2,…] / {lo,hi,step}）→ Space 本体。

    与签名声明的空间类型匹配（连续声明收数值界、离散声明收值清单），收窄越界
    相对声明空间校验（fail-loud 报两侧）；静态常量缺省走 pin 语义（ValueError 指路）。
    """
    from mflowy.model.model.study import ContinuousSpace, DiscreteSpace

    if isinstance(declared, ContinuousSpace):
        if isinstance(value, dict):
            spec = (value.get("lo"), value.get("hi"), value.get("step"))
        elif isinstance(value, (list, tuple)) and 2 <= len(value) <= 3:
            spec = (value[0], value[1], value[2] if len(value) == 3 else None)
        else:
            raise ValueError(f"空间声明[{param}] 须为 [lo, hi] / [lo, hi, step] / {{lo, hi, step}}，got {value!r}")
        lo, hi, step = spec
        if (
            isinstance(lo, bool)
            or isinstance(hi, bool)
            or not isinstance(lo, (int, float))
            or not isinstance(hi, (int, float))
            or not lo < hi
        ):
            raise ValueError(f"空间声明[{param}] 界须为数值且 lo < hi，got [{lo!r}, {hi!r}]")
        if lo < declared.start or hi > declared.end:
            raise ValueError(f"空间声明[{param}] 收窄 [{lo}, {hi}] 越出签名声明空间 [{declared.start}, {declared.end}]")
        return ContinuousSpace(lo, hi, step)
    if isinstance(declared, DiscreteSpace):
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(f"空间声明[{param}] 离散空间须为非空值清单（⊆ {list(declared)}），got {value!r}")
        unknown = [v for v in value if v not in declared]
        if unknown:
            raise ValueError(f"空间声明[{param}] 值 {unknown} 不在签名声明值域 {list(declared)}")
        return DiscreteSpace(list(value))
    raise ValueError(f"空间声明[{param}] 缺省是静态常量 {declared!r}——静态面走 pin，不可开空间")
