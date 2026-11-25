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
from dataclasses import dataclass
from typing import Literal

from .config import address_kind, node_key
from .context import UpstreamMeta
from .discover import CatalogMiss, DeclarationMismatch, find_edge, get_node, list_all
from .node import Node
from .reflect import ParamEdge, render_hint

logger = logging.getLogger(__name__)


@dataclass
class NodeEntry:
    """词表节点条目（name=node_key）：upstream=None 表示不可内省（缺 extra 降级），
    与真无边的 [] 区分。"""

    name: str
    upstream: list[UpstreamMeta] | None = None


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
    """
    nodes = []
    for node in sorted(table[ns]):
        try:
            entry = get_node(node_key(ns, node)).node
            # _upstream_metas 同在守卫区：其边探针 find_edge 的 ep.load() 同样可能撞缺 extra / 声明不一致
            metas = _upstream_metas(entry)
        except CatalogMiss:
            raise  # 词表 miss 不是「坏节点降级」——枚举期目录变更 fail-loud
        except (ImportError, DeclarationMismatch) as e:
            logger.warning("节点 %s.%s 富化降级（%s）", ns, node, e)
            nodes.append(NodeEntry(node_key(ns, node), None))
            continue
        nodes.append(NodeEntry(node_key(ns, node), metas))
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


def get_node_info(namespace: str, node_name: str) -> NodeInfo:
    """提取 node 的用户可配参数（JSON Schema）+ 参数边依赖（结构化 upstream）。

    对式 (namespace, node_name) 是工具面的外部契约（用户分开填两组）；
    内部组 node_key 查目录——词表边界翻译。schema 取注册表 ``Node.param_schema``
    （装饰期自签名派生，#126——派生逻辑单源居 reflect 工具包，#138）。
    """
    entry = get_node(node_key(namespace, node_name)).node
    fn = entry.fn
    doc = fn.__doc__
    return NodeInfo(
        node_key(entry.ns or "", fn.__name__),  # 身份源自装饰器声明（表注册名仅目录层）
        namespace,
        node_name,
        (doc or "").strip().splitlines()[0] if doc and doc.strip() else "",
        _upstream_metas(entry),
        entry.param_schema,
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
