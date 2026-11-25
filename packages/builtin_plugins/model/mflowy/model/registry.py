"""建模域族目录：discover() 的 model 词表过滤带 ``.mdp_family`` 声明者（会话 SDK 面）。

知识归属：结构相容性/正则面/会话语义元数据随各族模块居住（``.mdp_family`` 单尾巴
自声明），本模块只做聚合与组装——不持族硬清单。第三方模型
作者在节点上声明 ``.mdp_family`` 即入族目录；**未声明 = 对会话不可见**
（DAG 词表不受影响）。声明义务文档化见 model README。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import pandas as pd
from mflowy.model.model._split import build_preprocessors

logger = logging.getLogger(__name__)

# 结构因子档位（x_transformer 目录的离散投影：编码 4 × 缩放 3；passthrough = 不加该槽）
CAT_ENCODERS = ("passthrough", "ordinal", "onehot", "target")
NUM_SCALERS = ("passthrough", "standard", "robust")

# 槽位 → x_transformer 节点名（FE 动作词表与 build_ct 的单一映射源）
FE_CAT_NODES = {"ordinal": "ordinal_encoder", "onehot": "onehot_encoder", "target": "target_encoder"}
FE_NUM_NODES = {"standard": "standard_scaler", "robust": "robust_scaler"}

type Structure = tuple[str, str, str]  # (cat_encoder, num_scaler, family)


def fe_vocab() -> dict[str, str]:
    """FE 动作词表：x_transformer 节点名 → 槽位（cat/num）。π 对词表内 FE 节点 apply
    即设置/覆盖对应槽位（同槽覆盖换档，清槽走 rollback——不设移除动作）。"""
    return {node: "cat" for node in FE_CAT_NODES.values()} | {node: "num" for node in FE_NUM_NODES.values()}


# .mdp_family 准入形状（声明义务单源；文档面 = model README「族目录声明义务」节）
_MDP_FAMILY_KEYS = frozenset({"structure", "regularizers", "machinery", "fit_params"})
_STRUCTURE_KEYS = frozenset({"cat_support", "scaling_need", "min_samples"})
_ADMISSION_DUTY = (
    "声明义务（model README「族目录声明义务」节）：.mdp_family = "
    '{"structure": {"cat_support": "native"|"encode", "scaling_need": bool, "min_samples": int}, '
    '"regularizers"?: (参数名, ...)（正则面——出题规则的目标参数，无正则旋钮的族可缺省）, '
    '"machinery": make_machinery(...)（会话直调的 estimator 机器）, '
    '"fit_params"?: callable（fit kwargs 工厂——如 LGBM 的 early_stopping 覆盖面）}'
)


def _admit_family(node: str, meta: object) -> dict:
    """族目录准入校验（K8s CRD 风格，#58）：坏声明在聚合期 fail-loud 并附声明
    义务指引——不留到会话中途裸 KeyError；未知键拒绝（fail-loud 红线）。"""
    where = f"族 {node!r} 的 .mdp_family"
    if not isinstance(meta, Mapping):
        raise TypeError(f"{where} 须为 Mapping——{_ADMISSION_DUTY}")
    unknown = set(meta) - _MDP_FAMILY_KEYS
    if unknown:
        raise ValueError(f"{where} 含未知键 {sorted(unknown)}（可用：{sorted(_MDP_FAMILY_KEYS)}）——{_ADMISSION_DUTY}")
    missing = _MDP_FAMILY_KEYS - {"fit_params", "regularizers"} - set(meta)  # 两者可缺省：fit 工厂 / 无正则旋钮的族
    if missing:
        raise ValueError(f"{where} 缺键 {sorted(missing)}——{_ADMISSION_DUTY}")
    st = meta["structure"]
    if not isinstance(st, Mapping):
        raise TypeError(f"{where}['structure'] 须为 Mapping——{_ADMISSION_DUTY}")
    st_missing = _STRUCTURE_KEYS - set(st)
    if st_missing:
        raise ValueError(f"{where}['structure'] 缺键 {sorted(st_missing)}——{_ADMISSION_DUTY}")
    if not set(st) <= _STRUCTURE_KEYS:
        raise ValueError(
            f"{where}['structure'] 含未知键 {sorted(set(st) - _STRUCTURE_KEYS)}（可用：{sorted(_STRUCTURE_KEYS)}）"
        )
    if st["cat_support"] not in ("native", "encode"):
        raise ValueError(f"{where}['structure']['cat_support'] 须为 'native'|'encode'，得到 {st['cat_support']!r}")
    if not isinstance(st["scaling_need"], bool):
        raise TypeError(f"{where}['structure']['scaling_need'] 须为 bool，得到 {st['scaling_need']!r}")
    if isinstance(st["min_samples"], bool) or not isinstance(st["min_samples"], int):
        raise TypeError(f"{where}['structure']['min_samples'] 须为 int，得到 {st['min_samples']!r}")
    if not callable(meta["machinery"]):
        raise TypeError(f"{where}['machinery'] 须为 callable（make_machinery 工厂产物）——{_ADMISSION_DUTY}")
    if "regularizers" in meta:  # 正则面（可选）：参数名元组——出题规则的收窄/pin 目标
        regs = meta["regularizers"]
        if not isinstance(regs, (tuple, list)) or not all(isinstance(r, str) and r for r in regs):
            raise TypeError(f"{where}['regularizers'] 须为参数名元组 (str, ...)——{_ADMISSION_DUTY}")
    if "fit_params" in meta and not callable(meta["fit_params"]):
        raise TypeError(f"{where}['fit_params'] 须为 callable（fit kwargs 工厂，可选）")
    return dict(meta)


def family_face(family: str) -> dict:
    """族签名用户超参面（plumbing 除外；random_state 走 set_seed 专用动作）——
    词表派生面单源：session 校验面与出题规则现查共用（防第二份拷贝漂移）。#141 起
    取装饰期冻结面（family_param_defaults，经正规门面按 node_key）——零活反射。"""
    from mflowy.driver.config import node_key
    from mflowy.driver.discover import get_node
    from mflowy.model.model.utils import family_param_defaults

    return family_param_defaults(get_node(node_key("model", family)).node)


def family_space_dims(family: str) -> frozenset[str]:
    """签名**类型面**收 Space 的维（含缺省标量的并集维——如 ``float | ContinuousSpace``）：
    会话全 pin 退化形的单点空间渲染面（#218 全形态经 provider——静态缺省族如 MLP
    经此可达 search 行为）。装饰期冻结注解检视，零活反射。"""
    import types
    import typing

    from mflowy.driver.config import node_key
    from mflowy.driver.discover import get_node
    from mflowy.model.model.study import ContinuousSpace, DiscreteSpace

    spaces = (ContinuousSpace, DiscreteSpace)
    entry = get_node(node_key("model", family)).node
    out: set[str] = set()
    for name, (annotation, _default) in entry.param_fields.items():
        ann = typing.get_args(annotation)[0] if typing.get_origin(annotation) is typing.Annotated else annotation
        union = typing.get_args(ann) if typing.get_origin(ann) in (types.UnionType, typing.Union) else ()

        def _is_space(t) -> bool:  # 参数化别名（ContinuousSpace[float]）经 origin 认亲
            return t in spaces or typing.get_origin(t) in spaces

        if _is_space(ann) or any(_is_space(a) for a in union):
            out.add(name)
    return frozenset(out)


def families() -> dict[str, dict]:
    """族目录（运行期真源）：model 词表 ∩ ``.mdp_family`` 声明者（聚合期准入校验）。

    条目 = ``{"pyfunc": 节点本体, "mdp_family": 会话语义元数据}``——
    ``mdp_family`` 装 structure 相容声明、machinery（会话直调的 estimator 机器）
    与可选 fit_params，**不复制签名搜索空间**（防第二真源漂移；空间单一真源 =
    节点签名）。坏声明在聚合期 raise（``_admit_family``——带声明义务指引）；
    缺 extra 的族装载降级跳过（M6/#49）。
    """
    from mflowy.driver.discover import namespace_nodes

    fams: dict[str, dict] = {}
    for node, ep in sorted(namespace_nodes("model").items()):
        try:
            fn = ep.load()
        except ImportError as e:  # 缺 extra 优雅降级（M6/#49，同 module.py 富化降级姿势）：跳过 + warning（带条目路径），其余族照常——无 torch 环境开得了 RF 会话
            logger.warning("族 %s（%s）装载降级（import 失败：%s）——缺对应 extra？其余族照常", node, ep.value, e)
            continue
        meta = getattr(fn, "mdp_family", None)
        if meta is None:
            continue
        fams[node] = {"pyfunc": fn, "mdp_family": _admit_family(node, meta)}
    return fams


def build_ct(cat_encoder: str, num_scaler: str, spec: tuple[pd.DataFrame, pd.DataFrame, object]):
    """结构 → ColumnTransformer：FE 槽位节点经运行期词表现查装配（#58 机械单源——
    槽位→节点名映射 ``FE_CAT/NUM_NODES`` 是唯一真源，词表/DAG/装配同一解析面）。

    空槽（该 dtype 无列）自动坍缩为 passthrough；全 passthrough 返回 None
    （可选边语义，与手工流 x_preprocessors 为 None 一致）。
    """
    from mflowy.driver.config import node_key
    from mflowy.driver.discover import get_node

    # target= 统一携带（会话恒单目标）：target_encoder 的必需参数从 spec 的 y 面取；
    # 其余 FE 节点 ``**_`` 兜底静默——词表内节点签名演进不破装配面
    kw = {"target": spec[1].columns[0]}
    triples = []
    if cat_encoder in FE_CAT_NODES:
        fn = get_node(node_key("x_transformer", FE_CAT_NODES[cat_encoder])).node.fn
        triples.append(fn(x_y=spec, **kw))
    if num_scaler in FE_NUM_NODES:
        fn = get_node(node_key("x_transformer", FE_NUM_NODES[num_scaler])).node.fn
        triples.append(fn(x_y=spec, **kw))
    triples = [t for t in triples if len(t) == 3 and len(t[2]) > 0]
    return build_preprocessors(triples)


def valid_structure(s: Structure, has_cat: bool, fams: dict) -> bool:
    """结构合法性（相容性矩阵 = 各族 ``.mdp_family["structure"]`` 自声明）：无类别列时
    编码槽必须 passthrough；cat_support="encode" 的族（无原生类别支持）存在类别列
    时不吃 passthrough。"""
    cat_enc, _, fam = s
    if not has_cat and cat_enc != "passthrough":
        return False
    return not (
        has_cat and cat_enc == "passthrough" and fams[fam]["mdp_family"]["structure"]["cat_support"] == "encode"
    )
