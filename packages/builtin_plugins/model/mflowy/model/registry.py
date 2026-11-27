"""建模域方法清单：目录的 model 词表过滤带 design_hint 声明者（会话 SDK 面）。

知识归属：结构相容性声明随各方法模块居住——经装饰器附带说明自声明
（``@node(namespace="model", extra={"design_hint": {...}})``，#272），本模块只做
聚合与组装——不持方法硬清单。第三方模型作者声明 design_hint 即入方法清单；
**未声明 = 对会话不可见**（DAG 词表不受影响）。声明义务文档化见 model README。

枚举与解析全经目录唯一 adapter（#271）：清单名取 ``list_all()``、逐个经 ``get_node``
三步解析——「发现表键 = 注册表键」的硬门对清单同样生效（未装饰 / 错 namespace /
别名键 = ``DeclarationMismatch``，过不了开局准入）；清单只含**当前环境可用**的
方法，不可用者另出只读视图（``unavailable_methods``）。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

logger = logging.getLogger(__name__)

# 槽位 → x_transformer 节点名（FE 动作词表的单一映射源；装配随 plan 渲染走 DAG——会话不直调）
FE_CAT_NODES = {"ordinal": "ordinal_encoder", "onehot": "onehot_encoder", "target": "target_encoder"}
FE_NUM_NODES = {"standard": "standard_scaler", "robust": "robust_scaler"}


def fe_vocab() -> dict[str, str]:
    """FE 动作词表：x_transformer 节点名 → 槽位（cat/num）。π 对词表内 FE 节点 apply
    即设置/覆盖对应槽位（同槽覆盖换档，清槽走 rollback——不设移除动作）。"""
    return {node: "cat" for node in FE_CAT_NODES.values()} | {node: "num" for node in FE_NUM_NODES.values()}


# design_hint = 建模方法的身份键（extra 里带它 = 建模方法）与准入形状（声明义务单源；
# 文档面 = model README「方法清单声明义务」节）
_DESIGN_HINT = "design_hint"
_DESIGN_HINT_KEYS = frozenset({"cat_support", "scaling_need", "min_samples"})
_DESIGN_HINT_DUTY = (
    '声明义务（model README「方法清单声明义务」节）：@node(namespace="model", '
    'extra={"design_hint": {"cat_support": "native"|"encode", "scaling_need": bool, "min_samples": int}})'
)


def _admit_method(node: str, hint: object) -> dict:
    """design_hint 准入校验（K8s CRD 风格，#58 起；#272 改读装饰器附带说明）：坏声明在聚合期
    fail-loud 并附声明义务指引——不留到会话中途裸 KeyError；未知键拒绝（fail-loud 红线）。
    回平铺的校验后提示（普通 dict）。"""
    where = f"方法 {node!r} 的 extra[{_DESIGN_HINT!r}]"
    if not isinstance(hint, Mapping):
        raise TypeError(f"{where} 须为 Mapping——{_DESIGN_HINT_DUTY}")
    unknown = set(hint) - _DESIGN_HINT_KEYS
    if unknown:
        raise ValueError(
            f"{where} 含未知键 {sorted(unknown)}（可用：{sorted(_DESIGN_HINT_KEYS)}）——{_DESIGN_HINT_DUTY}"
        )
    missing = _DESIGN_HINT_KEYS - set(hint)
    if missing:
        raise ValueError(f"{where} 缺键 {sorted(missing)}——{_DESIGN_HINT_DUTY}")
    if hint["cat_support"] not in ("native", "encode"):
        raise ValueError(
            f"{where}['cat_support'] 须为 'native'|'encode'，得到 {hint['cat_support']!r}——{_DESIGN_HINT_DUTY}"
        )
    if not isinstance(hint["scaling_need"], bool):
        raise TypeError(f"{where}['scaling_need'] 须为 bool，得到 {hint['scaling_need']!r}——{_DESIGN_HINT_DUTY}")
    if isinstance(hint["min_samples"], bool) or not isinstance(hint["min_samples"], int):
        raise TypeError(f"{where}['min_samples'] 须为 int，得到 {hint['min_samples']!r}——{_DESIGN_HINT_DUTY}")
    return dict(hint)


def method_face(method: str) -> dict:
    """方法签名用户超参面（plumbing 除外；random_state 走 set_seed 专用动作）——
    词表派生面单源（防第二份拷贝漂移）：session（set_hp / set_hp_space 校验、计算动作
    取签名面）与协议卡候选 space_hints 校验共用。#141 起取装饰期冻结面
    （method_param_defaults，经正规门面按 node_key）——零活反射。"""
    from mflowy.driver.config import node_key
    from mflowy.driver.discover import get_node
    from mflowy.model.model.utils import method_param_defaults

    return method_param_defaults(get_node(node_key("model", method)).node)


def method_space_dims(method: str) -> frozenset[str]:
    """签名**类型面**收 Space 的维（含缺省标量的并集维——如 ``float | ContinuousSpace``）：
    会话全 pin 退化形的单点空间渲染面（#218 全形态经 provider——静态缺省方法如 MLP
    经此可达 search 行为）。装饰期冻结注解检视，零活反射。"""
    import types
    import typing

    from mflowy.driver.config import node_key
    from mflowy.driver.discover import get_node
    from mflowy.model.model.study import ContinuousSpace, DiscreteSpace

    spaces = (ContinuousSpace, DiscreteSpace)
    entry = get_node(node_key("model", method)).node
    out: set[str] = set()
    for name, (annotation, _default) in entry.param_fields.items():
        ann = typing.get_args(annotation)[0] if typing.get_origin(annotation) is typing.Annotated else annotation
        union = typing.get_args(ann) if typing.get_origin(ann) in (types.UnionType, typing.Union) else ()

        def _is_space(t) -> bool:  # 参数化别名（ContinuousSpace[float]）经 origin 认亲
            return t in spaces or typing.get_origin(t) in spaces

        if _is_space(ann) or any(_is_space(a) for a in union):
            out.add(name)
    return frozenset(out)


def _resolve_methods() -> tuple[dict[str, dict], dict[str, str]]:
    """枚举 + 解析共用核（``modeling_methods`` / ``unavailable_methods`` 是同一次枚举的
    两面）：model 词表 ∩ design_hint 声明者，按当前环境可用性二分。

    名字取 ``list_all()``、逐个经 ``get_node`` 三步解析（#271——目录唯一 adapter 是
    枚举与解析的唯一姿势）：坏声明（``DeclarationMismatch``——未装饰 / 错 namespace /
    别名键）照常上抛；读不到条目（``get_node`` 抛 ``ImportError``）跳过 + warning
    （红线 5），其余方法照常——内置方法缺依赖不走这条（模块级零重栈导入 + 可用性回调，
    #261/#270：落 unavailable 一面），读不到条目只剩第三方插件会触达；可用性回调自身
    抛出的异常（含导入类）原样上抛——方法不会无声地从两张清单同时消失（#261 裁定 2）。
    准入校验对读得到的声明一律生效——可用与否只决定落哪一面，坏声明不因暂不可用而潜伏。

    返回 ``(可用 {方法名: 校验后的 design_hint}, 不可用 {方法名: 原生原因})``。
    """
    from mflowy.driver.config import node_key
    from mflowy.driver.discover import CatalogMiss, entry, get_node, list_all, raised_by_available_callback

    available: dict[str, dict] = {}
    unavailable: dict[str, str] = {}
    for name in list_all().get("model", []):
        key = node_key("model", name)
        try:
            resolved = get_node(key)
        except CatalogMiss:
            raise  # 枚举中段目录 miss（如 TOCTOU）fail-loud 透传——miss 不是「坏节点降级」
        except ImportError as e:  # 读不到条目（import 失败）的优雅降级（红线 5，同 module.py 富化降级姿势）：跳过 + warning（带条目路径），其余方法照常
            if raised_by_available_callback(e):
                raise  # 回调自身的报错原样上抛（#261 裁定 2）——方法不会无声地从两张清单同时消失
            ep = entry(key)  # 元数据视图（零 import）：条目路径随 warning 出账
            logger.warning(
                "方法 %s（%s）装载降级（import 失败：%s）——缺对应 extra？其余方法照常", name, ep.value if ep else key, e
            )
            continue
        extra = resolved.node.extra
        if _DESIGN_HINT not in extra:  # model 词表里不带 design_hint 的节点（loader 等）不是建模方法
            continue
        admitted = _admit_method(name, extra[_DESIGN_HINT])
        if resolved.reason is None:
            available[name] = admitted
        else:
            unavailable[name] = str(resolved.reason)
    return available, unavailable


def modeling_methods() -> dict[str, dict]:
    """建模方法清单（运行期真源）：model 词表 ∩ design_hint 声明者（聚合期准入校验），
    **只含当前环境可用的方法**。

    条目 = 平铺的 design_hint（``cat_support`` / ``scaling_need`` / ``min_samples``——
    机器面验证门的判据），**不复制签名搜索空间**（防第二真源漂移；空间单一真源 =
    节点签名）。坏声明在聚合期 raise（``_admit_method``——带声明义务指引）；读不到
    条目的方法装载降级跳过（import 失败——红线 5；内置方法缺依赖不走这条，见 ``_resolve_methods``）。
    """
    return _resolve_methods()[0]


def unavailable_methods() -> dict[str, str]:
    """已声明但**当前环境不可用**的方法 → 原生原因（``str``，原样透传 ``Node.available``）。

    只读诊断视图：让「显式点名了不可用方法」的拒绝报得出真实原因（开局准入），与
    ``modeling_methods()`` 互补——同一时刻两面不交。
    """
    return _resolve_methods()[1]


def unavailable_refusal(method: str, reason: str) -> str:
    """点名不可用方法的拒绝文案单源（开局准入与 ``select_model`` 共用——#275 裁定 1：
    同一候选两处同一口径，清单范围等后缀由调用方接）。"""
    return f"候选 {method!r} 当前环境不可用：{reason}"


def method_meta(method: str) -> dict:
    """单方法读取（#271）：经 ``get_node`` 解析该方法节点，读条目附带的
    ``extra["design_hint"]`` 并过 ``_admit_method``，回平铺的校验后提示（``cat_support`` /
    ``scaling_need`` / ``min_samples``）。

    不经「可用性过滤后的清单」：开局可用、会话中途变得不可用的方法，其声明仍读得到
    （声明是静态知识，拒绝归计算动作）——不产生裸 KeyError。未声明（节点在而 ``extra``
    不带 design_hint）或目录 miss 时 fail-loud 带可用方法清单（原生 miss 留作 cause）；
    坏声明（``DeclarationMismatch`` / 准入失败）与导入失败原样上抛。
    """
    from mflowy.driver.config import node_key
    from mflowy.driver.discover import CatalogMiss, get_node

    try:
        resolved = get_node(node_key("model", method))
    except CatalogMiss as e:
        raise ValueError(f"方法 {method!r} 不在目录（可用方法清单：{sorted(modeling_methods())}）") from e
    if _DESIGN_HINT not in resolved.node.extra:
        raise ValueError(
            f"节点 model.{method} 未声明 design_hint（@node 的 extra）——对会话不可见"
            f"（声明义务见 model README「方法清单声明义务」节；可用方法清单：{sorted(modeling_methods())}）"
        )
    return _admit_method(method, resolved.node.extra[_DESIGN_HINT])


def valid_structure(fe: tuple[str, str], has_cat: bool, hint: Mapping) -> bool:
    """结构合法性（相容性矩阵 = 各方法 design_hint 自声明的 ``cat_support``）：``fe`` = 光标
    FE 槽位 ``(cat, num)``——无类别列时编码槽必须 passthrough；cat_support="encode" 的方法
    （无原生类别支持）存在类别列时不吃 passthrough。``hint`` = 该方法自己的 design_hint
    （``method_meta`` 产物）——单方法读取，不经整本清单。"""
    cat_enc = fe[0]
    if not has_cat and cat_enc != "passthrough":
        return False
    return not (has_cat and cat_enc == "passthrough" and hint["cat_support"] == "encode")
