"""节点查询

读取 discover 目录提供节点列表和参数查询。能力通过 @node 装饰器注册（#126
注册表真源）、entry points 声明，此模块仅提供查询接口。schema 取注册表
``Node.param_schema``（纯 Annotated 用户可配参数）；
参数边经 ``NodeEntry.upstream`` 独立下发，投影为类型化的 ``UpstreamMeta``
（``type`` 判别节点/边，``via`` 标注消费途经的边名；``name == via`` 的边自指
条目不进词表投影——边信息由 edges 词表承载）——词表投影与校验/注入通道分离。

投影读装饰期冻结核（#138）：节点/边 ``upstreams_schema`` 四元组 → via 展开 / 寻址
kind / default repr / expect 渲染，**查询期派生、零活反射**（投影依赖词表，装饰期
不算——import 顺序脆弱性红线）。
"""

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Literal

from .config import address_kind, node_key
from .context import UpstreamMeta
from .discover import (
    CatalogMiss,
    DeclarationMismatch,
    find_edge,
    get_node,
    list_all,
    raised_by_available_callback,
)
from .node import Node
from .reflect import ParamEdge, render_hint

logger = logging.getLogger(__name__)


@dataclass
class NodeEntry:
    """词表节点条目（name=node_key）。

    ``available``：当前环境可用性（#261）——不可用时 ``reason`` 带原样原因（str）。两种不可用：
    ``upstream=None`` = 读不到条目（import 失败 / 声明与注册不一致），与真无边的 [] 区分；
    ``upstream`` 照常 = 读得到但当前环境跑不了（bindings 是 YAML 索引，不丢）。
    """

    name: str
    upstream: list[UpstreamMeta] | None = None
    available: bool = True
    reason: str | None = None


@dataclass
class NamespaceNodesInfo:
    namespace: str
    nodes: list[NodeEntry]


def list_nodes(namespace: str | None = None) -> list[NamespaceNodesInfo]:
    """列出已注册节点，按 namespace 分组；edges 桶不对外（Q10），节点条目为结构化投影。"""
    table = {ns: nodes for ns, nodes in list_all().items() if ns != "edges"}
    if namespace is not None:
        if namespace not in table:
            raise CatalogMiss.namespace_miss(namespace, table)
        return [_ns_info(table, namespace)]
    return [_ns_info(table, ns) for ns in table]


def _ns_info(table: dict, ns: str) -> NamespaceNodesInfo:
    """节点条目结构化（参数边绑定投影）——需 import 插件内省签名。

    缺 extra 依赖或声明与注册不一致（DeclarationMismatch）的节点降级
    upstream=None：词表完整列出而非崩掉（命题4——不静默消失）。与 get_node_info
    的 fail-loud 不对称是有意的：枚举求全（坏节点不拖垮词表），内省求真（单点
    查询撞坏声明直接暴露）。

    可用性如实标注（#261）：解析点求值的原因原样进 ``reason``——读得到但当前环境
    跑不了的节点 bindings 照常、``available=False``。原因只走结构化条目这一条通道，不另记
    warning（红线 4：条目在场，没有「静默消失」要补；上面降级分支的 warning 是给丢了 bindings
    的条目的）。回调自身的缺陷（抛出任何异常，导入类也一样）原样上抛、不降级：那是插件
    bug，不冒充「节点不可用」或「读不到条目」。
    """
    nodes = []
    for node in sorted(table[ns]):
        key = node_key(ns, node)
        resolved = None
        try:
            resolved = get_node(key)
            # _upstream_metas 同在守卫区：其边探针 find_edge 的 ep.load() 同样可能撞缺 extra / 声明不一致
            metas = _upstream_metas(resolved.node)
        except CatalogMiss:
            raise  # 词表 miss 不是「坏节点降级」——枚举期目录变更 fail-loud
        except (ImportError, DeclarationMismatch) as e:
            if raised_by_available_callback(e):
                raise  # 回调自身的报错原样上抛（#261 裁定 2）——不冒充「读不到条目」的降级
            logger.warning("节点 %s.%s 富化降级（%s）", ns, node, e)
            # 节点自身的不可用原因优先（原样透传）；读不到条目时才用装载错误
            own = resolved.reason if resolved is not None else None
            nodes.append(NodeEntry(key, None, available=False, reason=str(own) if own is not None else str(e)))
            continue
        if resolved.reason is not None:
            nodes.append(NodeEntry(key, metas, available=False, reason=str(resolved.reason)))
            continue
        nodes.append(NodeEntry(key, metas))
    return NamespaceNodesInfo(ns, nodes)


@dataclass
class NodeInfo:
    key: str
    namespace: str
    node_name: str
    description: str
    # 参数边依赖结构化投影（UpstreamMeta）：直连=via None、经边消费=via 边名——
    # 逐参数保留（同名跨参数不去重）；诊断不展平在报错侧
    upstream: list[UpstreamMeta]
    # 标准 JSON Schema：properties/required/default/description/enum/$defs 全由 pydantic
    # 生成——与 @node 内嵌的 validate_call 同一套 schema 机器，文档与校验永不漂移；
    # 只含 Annotated 用户可配参数，upstream 不进 schema
    parameters_schema: dict
    # 可用性（#261）：不可用节点不出 schema——description/upstream/parameters_schema 置空，
    # 原因原样进 reason（str）；消费面（工具层）据此只回身份、available=false 与 reason
    available: bool = True
    reason: str | None = None
    # 附带说明（#272）：节点 @node(extra=...) 声明的只读映射的普通字典拷贝（JSON 类型）；
    # 不可用节点与未声明的节点为空——消费面只在非空时下发
    extra: dict = field(default_factory=dict)


def get_node_info(namespace: str, node_name: str) -> NodeInfo:
    """提取 node 的用户可配参数（JSON Schema）+ 参数边依赖（结构化 upstream）。

    对式 (namespace, node_name) 是工具面的外部契约（用户分开填两组）；
    内部组 node_key 查目录——词表边界翻译。schema 取注册表 ``Node.param_schema``
    （装饰期自签名派生，#126——派生逻辑单源居 reflect 工具包，#138）。

    当前环境不可用的节点（#261）不出 schema：只带身份、``available=False`` 与原生原因。
    import 失败 / 声明不一致照旧 fail-loud（内省求真，由工具面决定降级形状）。
    """
    resolved = get_node(node_key(namespace, node_name))
    entry = resolved.node
    key = node_key(entry.ns or "", entry.fn.__name__)  # 身份源自装饰器声明（表注册名仅目录层）
    if resolved.reason is not None:
        return NodeInfo(
            key,
            namespace,
            node_name,
            "",
            [],
            {"type": "object", "properties": {}},
            available=False,
            reason=str(resolved.reason),
        )
    fn = entry.fn
    doc = fn.__doc__
    return NodeInfo(
        key,
        namespace,
        node_name,
        (doc or "").strip().splitlines()[0] if doc and doc.strip() else "",
        _upstream_metas(entry),
        entry.param_schema,
        extra=deepcopy(dict(entry.extra)),  # 与注册表条目零共享：Node.extra 只冻结顶层，嵌套对象不能经查询结果被改到
    )


def _binding_default(e: ParamEdge) -> str | None:
    """参数默认值渲染（四元组 default 位的 repr；必选无默认为 None）——零命中省略注入时的落点值。"""
    return repr(e.default) if e.optional else None


def _upstream_metas(entry: Node) -> list[UpstreamMeta]:
    """参数边依赖投影（单一真相，YAML 索引）：直连参数 → via=None；命中边目录 →
    边函数自身参数展开为传递上游（via=边名）——``name == via`` 的边自指条目不进
    投影（边信息由 edges 词表承载）。同名跨参数各保留条目（不去重）。``type`` 按
    活目录分类：name 是已注册命名空间 → ``namespace``（组寻址，与编译期查表次序
    一致），否则 ``node``（node_key 整相）。读节点/边冻结核（#138）——零活反射。"""
    namespaces = {ns for ns in list_all() if ns and ns != "edges"}

    def _kind(name: str) -> Literal["namespace", "node"]:
        return address_kind(name, namespaces)  # 语义单源在 config（编译期 NodeTable 同源）

    def _meta(e: ParamEdge, via: str | None) -> UpstreamMeta:
        return UpstreamMeta(
            e.name, not e.optional, _kind(e.name), via, expect=render_hint(e.hint), default=_binding_default(e)
        )

    metas: list[UpstreamMeta] = []
    for e in entry.upstreams_schema:
        edge_entry = find_edge(e.name)
        if edge_entry is None:
            metas.append(_meta(e, None))
        else:
            metas += [_meta(inner, e.name) for inner in edge_entry.upstreams_schema]
    return metas
