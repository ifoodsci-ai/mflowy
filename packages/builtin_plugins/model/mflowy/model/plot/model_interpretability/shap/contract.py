"""shap 副产物契约（单源，#85）：写读产三方共享——列前缀/记账列/注记三元组/分块迭代。

- **写方**：``log_shap_explanation`` 中间件经 ``explanation_to_frame`` 落
  ``shap_values.parquet`` 宽表
- **读方**：``shap__load`` 按列签名分区重建 explanation
- **生产方**：``shap__explanation`` / ``shap__load`` 经 ``attach_annotations``
  组装属性注记三元组
- 契约属性缺失 fail-loud 带指引（不再 ``'-'`` 占位静默回退——占位符落盘即断链）

本模块零 shap import（#270 瘦装面）：x_y/cv/model 族的 import 链与 ``log_shap_explanation``
中间件都会走到本模块，顶格 ``import shap`` 会把瘦装环境的整条链拖死。
``ShapExplanation`` 是 explanation 的结构契约：shap 族节点的注解必须装饰期可解析
（``@node`` 反射核用 ``typing.get_type_hints`` 求值）又不得牵入重栈——生产方、消费方
与本模块契约函数共用它（编译期类型门两侧同一对象）。
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

# 宽表列前缀（值/特征值/类别标记——逐列同质 dtype，parquet 友好）
SHAP_PREFIX = "shap__"
VALUE_PREFIX = "value__"
CAT_PREFIX = "cat__"

# 记账列（前缀列之外；load 分区后按列消费）
LEDGER_CLASS = "class"
LEDGER_SAMPLE_IDX = "sample_idx"
LEDGER_Y_NAME = "y_name"

# Explanation 属性注记三元组（numpy data 不携逐列 dtype，元数据随对象走）
ANNOTATION_KEYS = ("y_name", "categorical_features", "classes")


@runtime_checkable
class ShapExplanation(Protocol):
    """explanation 的结构契约——shap 族生产方的返回注解 / 绘图消费方 ``shap`` 边的参数注解 /
    本模块契约函数的入参注解（三方同一对象）。

    成员三件 = 契约件与绘图消费方读到的全部属性：``values``（SHAP 值，2D 单输出 /
    3D 逐类）、``data``（特征值矩阵）、``feature_names``。契约只保证成员**在场**、不收窄
    类型：shap 对三者的声明本是数组 / 列表 / None 的并集，消费点各自 ``np.asarray`` /
    ``list()`` 归一。按只读 property 声明——真 ``shap.Explanation`` 的同名成员就是只读
    property（声明成可写属性或更窄的类型，真产物在类型面上就不满足契约）；``isinstance``
    只看成员在场。注记三元组（``ANNOTATION_KEYS``）是动态属性，经 ``annotation_triple``
    fail-loud 读，不进成员面。
    """

    @property
    def values(self) -> Any: ...

    @property
    def data(self) -> Any: ...

    @property
    def feature_names(self) -> Any: ...


def annotation_triple(explanation: ShapExplanation) -> tuple[str, list[str], list[str]]:
    """fail-loud 读注记三元组 ``(y_name, categorical_features, classes)``。

    缺失带产出面指引——契约生产方是 shap 族节点（真算/重建），裸 Explanation
    直落副产物即断链（读方拿不到 y 名与类序）。
    """
    missing = [k for k in ANNOTATION_KEYS if getattr(explanation, k, None) is None]
    if missing:
        raise ValueError(
            f"explanation 缺契约属性注记 {missing}（{ANNOTATION_KEYS}）——"
            "由 shap__explanation 真算或 shap__load 重建组装；裸 shap.Explanation 请走族节点产出，勿直落副产物/直入绘图面"
        )
    # 注记三元组是动态属性（不在契约成员面）——循环键 getattr 读（缺失面由上行 fail-loud 兜住；
    # 键经变量取，防 ruff B009 重写为直接属性访问）
    values = {k: getattr(explanation, k) for k in ANNOTATION_KEYS}
    return (
        str(values["y_name"]),
        list(values["categorical_features"]),
        [str(c) for c in values["classes"]],
    )


def attach_annotations[T: ShapExplanation](
    explanation: T, y_name: str, categorical_features: list[str], classes: list[str]
) -> T:
    """注记三元组组装单源（两生产者共用——属性名与形态一处定义）。原对象入、同一对象出
    （泛型透传：返回类型随入参——调用方的静态类型不因组装注记而丢失）。"""
    # 注记三元组是动态属性面——setattr 组装与 annotation_triple 的 getattr 读对称
    # （键经变量取，防 ruff B010 重写为直接属性赋值）
    for k, v in (
        ("y_name", str(y_name)),
        ("categorical_features", list(categorical_features)),
        ("classes", list(classes)),
    ):
        setattr(explanation, k, v)
    return explanation


def iter_output_blocks(explanation: ShapExplanation) -> Iterator[tuple[str, np.ndarray]]:
    """按输出/类切 Explanation → (label, values 2D)——2D 单块、3D 逐类。

    label 经 ``annotation_triple`` fail-loud 取 ``classes`` 注记；写方（宽表分块）
    与 plot 侧（逐块出图）共用本件（#85 收敛——块序 = classes 序，重建按同一序 stack）。
    """
    values = np.asarray(explanation.values)  # 契约不收窄成员类型（数组/列表/None 并集）——asarray 收敛数组面
    _, _, classes = annotation_triple(explanation)
    if values.ndim == 3:
        for i, label in enumerate(classes):
            yield label, values[:, :, i]
    else:
        yield classes[0], values


def explanation_to_frame(explanation: ShapExplanation) -> pd.DataFrame:
    """explanation → shap_values.parquet 宽表（写方单源）。

    每行 = 一个采样；``shap__<feat>``/``value__<feat>``/``cat__<feat>`` 前缀列
    逐列同质 dtype；多分类 3D 按输出/类分块（``class`` 记账列标签，
    ``sample_idx`` 块内行位）。``shap__load`` 按列签名分区重建。
    """
    y_name, cat_feats, _classes = annotation_triple(explanation)
    data = np.asarray(explanation.data)  # 同 values：asarray 收敛数组面
    feats = list(explanation.feature_names)
    frames = []
    for label, vals in iter_output_blocks(explanation):
        rec: dict = {LEDGER_Y_NAME: y_name, LEDGER_CLASS: label, LEDGER_SAMPLE_IDX: np.arange(len(vals))}
        for j, f in enumerate(feats):
            rec[f"{SHAP_PREFIX}{f}"] = np.asarray(vals[:, j], dtype=float)
            rec[f"{VALUE_PREFIX}{f}"] = np.asarray(data[:, j])  # 逐列同质 dtype（宽面无混型列）
            rec[f"{CAT_PREFIX}{f}"] = f in cat_feats
        frames.append(pd.DataFrame(rec))
    return pd.concat(frames, ignore_index=True).infer_objects()  # 全数值 object 列回归原生 dtype
