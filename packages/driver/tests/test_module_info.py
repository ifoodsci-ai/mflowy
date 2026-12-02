"""module.get_node_info / list_nodes：Annotated 参数 → JSON Schema 直出 + 参数边结构化投影。

镜像覆盖 app test_tools_info 的内核侧行为：字符串 Annotated 桥接、Field 约束直出、
注入参数排除、默认值/required 的 JSON Schema 标准表达；参数边投影为类型化的
UpstreamMeta（via 标注边途经消费；name==via 的边自指条目过滤——#59）。
"""

from types import MappingProxyType, SimpleNamespace
from typing import Annotated, cast

import pytest
from mflowy.driver.context import UpstreamMeta
from mflowy.driver.discover import CatalogMiss, Resolved
from mflowy.driver.edge import edge
from mflowy.driver.module import NodeEntry, get_node_info, list_nodes
from mflowy.driver.node import NODE_REGISTRY, Node, node
from mflowy.driver.reflect import upstream_params
from pydantic import Field


class _OneNode:
    """adapter 缝位替身：只改节点解析，其余委托原目录。"""

    def __init__(self, real, node):
        self._real, self._node = real, node

    def node(self, key):
        return self._node(key)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _entry(fn) -> Node:
    """条目替身：冻结核面同源派生（裸桩结构上不满足 Node 协议——cast 标明替身身份）。"""
    return cast("Node", SimpleNamespace(fn=fn, upstreams_schema=upstream_params(fn), extra=MappingProxyType({})))


@node()
def _annotated(
    payload,  # 裸类型：middleware 注入域，不进 schema
    label: Annotated[str, "标签"],
    ratio: Annotated[float, "采样比例"] = 0.5,
    depth: Annotated[int | None, Field(ge=0, le=10, description="深度约束")] = None,
    **_,
):
    """本地替身：覆盖三种 Annotated 形态与注入参数。"""


def test_json_schema_from_annotated_params(fake_plugins):
    fake_plugins.setdefault("load", {})["modinfo"] = _annotated
    schema = get_node_info("load", "modinfo").parameters_schema

    props = schema["properties"]
    # 旧式字符串 Annotated 桥接为 description，默认值来自签名
    assert props["ratio"]["description"] == "采样比例"
    assert props["ratio"]["default"] == 0.5
    # Field 约束直出为 JSON Schema 标准关键词（int | None union 下嵌在 anyOf 的 integer 分支）
    int_branch = next(b for b in props["depth"]["anyOf"] if b.get("type") == "integer")
    assert int_branch["minimum"] == 0
    assert int_branch["maximum"] == 10
    assert "深度约束" in props["depth"]["description"]
    # 裸类型注入参数排除
    assert "payload" not in props


def test_required_param_in_schema(fake_plugins):
    """必填参数（签名无默认值）进 required 数组，属性不带 default"""
    fake_plugins.setdefault("load", {})["modinfo"] = _annotated
    schema = get_node_info("load", "modinfo").parameters_schema
    assert schema["required"] == ["label"]
    assert "default" not in schema["properties"]["label"]


def test_docstring_first_line_as_description(fake_plugins):
    fake_plugins.setdefault("load", {})["modinfo"] = _annotated
    info = get_node_info("load", "modinfo")
    assert info.key == "_annotated"  # node_key 源自装饰器声明（表注册名仅目录层）；私有前导保留
    assert info.description.startswith("本地替身")


def test_param_edges_exposed_as_structured_bindings(fake_plugins):
    """参数边进 NodeInfo.upstream 结构化投影：直连=via None、经边消费=via 边名（内层
    恒节点层且扁平展开）——词表投影与校验/注入通道分离（Q9′，#59 扁平化）。"""

    class _B: ...

    class _D: ...

    class _Out: ...

    def _edge_fn(b: _B, d: _D) -> _B:  # 边函数替身：两个节点参数 + 返回注解（注解与实返一致）
        return b

    def _node(payload, edge, label: Annotated[str, "标签"] = "x", **_):
        """替身：直连边 + 边函数边与用户参数混排。"""

    fake_plugins.setdefault("edges", {})["edge"] = _edge_fn
    fake_plugins.setdefault("load", {})["node"] = _node

    info = get_node_info("load", "node")
    assert info.upstream == [
        UpstreamMeta(name="payload", required=True),
        UpstreamMeta(name="b", required=True, via="edge", expect="_B"),
        UpstreamMeta(name="d", required=True, via="edge", expect="_D"),
    ]  # 边自指条目（name==via）过滤——边信息由 edges 词表承载
    assert "x-mflowy-bindings" not in info.parameters_schema  # bindings 不进 schema
    assert "label" in info.parameters_schema["properties"]  # 用户可配参数不受影响


def test_same_name_keeps_per_param_entries(fake_plugins):
    """同名出现在直参与边内层：结构各保留条目——跨参数展平去重是旧投影的信息丢失。"""

    def _edge_fn(b, payload):
        return b

    def _node(payload, edge, **_):
        """替身：直连与边函数参数同名（payload）。"""

    fake_plugins.setdefault("edges", {})["edge"] = _edge_fn
    fake_plugins.setdefault("load", {})["node"] = _node

    assert get_node_info("load", "node").upstream == [
        UpstreamMeta(name="payload", required=True),
        UpstreamMeta(name="b", required=True, via="edge"),
        UpstreamMeta(name="payload", required=True, via="edge"),
    ]


def test_optional_binding_carries_default(fake_plugins):
    """可选参数边：required=False + default（repr 字符串），直连与边内层皆然。"""

    def _edge_fn(b, x_transformer=None):
        return b

    def _node(payload, edge, top_k=5, **_):
        """替身。"""

    fake_plugins.setdefault("edges", {})["edge"] = _edge_fn
    fake_plugins.setdefault("load", {})["node"] = _node

    assert get_node_info("load", "node").upstream == [
        UpstreamMeta(name="payload", required=True),
        UpstreamMeta(name="b", required=True, via="edge"),
        UpstreamMeta(name="x_transformer", required=False, via="edge", default="None"),
        UpstreamMeta(name="top_k", required=False, default="5"),
    ]


def test_projection_from_decorated_frozen_core(fake_plugins):
    """词表投影读装饰条目冻结核（#138）：节点四元组 + 边四元组查询期派生 via 展开 / default
    repr / expect 渲染（消费路径零活反射由根级静态钉测锁定）。"""

    # 注册键跨模块唯一（#140 替身缝顺序不变式）：桩名带本模块前缀
    @edge
    def _tmi_edge(b: int, x_transformer: str | None = None) -> int:
        return b

    @node()
    def _tmi_node(payload, _tmi_edge: int, top_k=5, label: Annotated[str, "标签"] = "x", **_):
        """替身：直连 + 冻结边展开 + 用户参数混排。"""

    fake_plugins.setdefault("edges", {})["_tmi_edge"] = _tmi_edge
    fake_plugins.setdefault("load", {})["frozen"] = _tmi_node
    info = get_node_info("load", "frozen")
    assert info.upstream == [
        UpstreamMeta(name="payload", required=True),
        UpstreamMeta(name="b", required=True, via="_tmi_edge", expect="int"),
        UpstreamMeta(name="x_transformer", required=False, via="_tmi_edge", expect="str | None", default="None"),
        UpstreamMeta(name="top_k", required=False, default="5"),
    ]
    assert "label" in info.parameters_schema["properties"]
    load = next(i for i in list_nodes() if i.namespace == "load")
    assert load.nodes == [NodeEntry(name="load__frozen", upstream=info.upstream)]


def test_list_nodes_filters_edges_and_structures(fake_plugins):
    """edges 桶不对外（Q10）；节点条目结构化 {name, upstream, available}——依赖可见且类型可判定。"""
    from mflowy.driver.module import list_nodes

    def _edge_fn(b):
        return b

    def _node(payload, edge, **_):
        """替身。"""

    fake_plugins.setdefault("edges", {})["edge"] = _edge_fn
    fake_plugins.setdefault("load", {})["node"] = _node

    infos = list_nodes()
    assert all(i.namespace != "edges" for i in infos)  # 边桶过滤
    load = next(i for i in infos if i.namespace == "load")
    assert load.nodes == [
        NodeEntry(
            name="load__node",
            upstream=[
                UpstreamMeta(name="payload", required=True),
                UpstreamMeta(name="b", required=True, via="edge"),
            ],
        )
    ]


def test_list_nodes_degrades_bare_name_on_missing_extra(monkeypatch):
    """读不到条目的节点降级为无绑定条目（upstream=None 与真无边的 [] 区分）——
    词表完整列出而非崩掉（命题4：不静默消失）。"""
    import mflowy.driver.module as module

    def _ok_node(payload, **_):
        """富化正常。"""

    class _HalfBroken:
        def list_all(self):
            return {"load": ["ok", "plotly_thing"]}

        def node(self, key):
            if "plotly_thing" in key:
                raise ImportError("No module named 'plotly'")
            return Resolved(_entry(_ok_node), None)  # 条目替身：冻结核面同源派生

        def find_edge(self, name):
            return None  # 无边函数——直连形态

    import mflowy.driver.discover as discover_mod

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _HalfBroken())
    load = next(i for i in module.list_nodes() if i.namespace == "load")
    assert load.nodes == [
        NodeEntry(name="load__ok", upstream=[UpstreamMeta(name="payload", required=True)]),
        NodeEntry(name="load__plotly_thing", upstream=None, available=False, reason="No module named 'plotly'"),
    ]


def test_list_nodes_degrades_on_edge_import_failure(monkeypatch):
    """边探针撞缺 extra 同样降级——节点本体可导入、其参数命中的 @edge 函数住缺依赖模块。"""
    import mflowy.driver.module as module

    def _node_w_edge(payload, **_):
        """参数名命中 edges 桶的节点。"""

    class _EdgeBroken:
        def list_all(self):
            return {"model": ["final_eval"]}

        def node(self, key):
            return Resolved(_entry(_node_w_edge), None)  # 节点本体可导入

        def find_edge(self, name):
            raise ImportError("No module named 'sklearn'")  # 边函数住缺依赖模块

    import mflowy.driver.discover as discover_mod

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _EdgeBroken())
    info = next(i for i in module.list_nodes() if i.namespace == "model")
    # 降级而非 ImportError 穿透整查询；#261：读不到条目的节点同样标 available=false，原因原生透传
    assert info.nodes == [
        NodeEntry(name="model__final_eval", upstream=None, available=False, reason="No module named 'sklearn'")
    ]


def test_list_nodes_degrades_on_declaration_mismatch(monkeypatch):
    """声明与注册不一致（DeclarationMismatch）同守卫区降级——坏声明不拖垮词表（键歧义等其它 ValueError 照常穿透）。"""
    import mflowy.driver.discover as discover_mod
    import mflowy.driver.module as module
    from mflowy.driver.discover import DeclarationMismatch

    def _ok_node(payload, **_):
        """富化正常。"""

    class _DeclBroken:
        def list_all(self):
            return {"load": ["ok", "bad_decl"]}

        def node(self, key):
            if key == "load__bad_decl":
                raise DeclarationMismatch(
                    "entry point mflowy.builtin_plugins:load.bad_decl 声明与注册不一致：加载后注册表无 node 键 'load__bad_decl'"
                )
            return Resolved(_entry(_ok_node), None)  # 条目替身：冻结核面同源派生

        def find_edge(self, name):
            return None

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _DeclBroken())
    load = next(i for i in module.list_nodes() if i.namespace == "load")
    bad, ok = load.nodes  # 降级而非击穿整表
    assert (bad.name, bad.upstream, bad.available) == ("load__bad_decl", None, False)
    assert bad.reason is not None and "声明与注册不一致" in bad.reason
    assert ok == NodeEntry(name="load__ok", upstream=[UpstreamMeta(name="payload", required=True)])


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        (ModuleNotFoundError("No module named 'spark'", name="spark"), "No module named 'spark'"),
        ("缺 spark", "缺 spark"),
    ],
)
def test_list_nodes_marks_callback_unavailable_with_bindings_kept(monkeypatch, caplog, reason, expected):
    """#261：读得到但当前环境跑不了的节点——bindings 照常（YAML 索引不丢），``available=false``
    带原样原因（str / Exception 都按 str 下发）；可用条目缺省 available=True。原因只走结构化条目
    这一条通道，不另记 warning（红线 4——条目在场，无「静默消失」可补）。"""
    import logging

    import mflowy.driver.discover as discover_mod
    import mflowy.driver.module as module

    def _ok_node(payload, **_):
        """富化正常。"""

    def _thunky(payload, **_):
        """缺重栈的节点。"""

    class _OneUnavailable:
        def list_all(self):
            return {"load": ["ok", "thunky"]}

        def node(self, key):
            if "thunky" in key:
                return Resolved(_entry(_thunky), reason)
            return Resolved(_entry(_ok_node), None)

        def find_edge(self, name):
            return None

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _OneUnavailable())
    with caplog.at_level(logging.WARNING):
        load = next(i for i in module.list_nodes() if i.namespace == "load")
    assert load.nodes == [
        NodeEntry(name="load__ok", upstream=[UpstreamMeta(name="payload", required=True)]),
        NodeEntry(
            name="load__thunky",
            upstream=[UpstreamMeta(name="payload", required=True)],
            available=False,
            reason=expected,
        ),
    ]
    assert not [r for r in caplog.records if "thunky" in r.getMessage()], [r.getMessage() for r in caplog.records]


def test_get_node_info_extra_is_deep_copy_of_registry_entry():
    """#272：查询面下发的 ``extra`` 与注册表条目零共享——``Node.extra`` 只冻结顶层，嵌套是纯 JSON 数据；
    调用方改自己手里的嵌套对象，不得改到机器面验证门读的那份（design_hint）。"""
    from typing import cast

    from mflowy.driver.discover import get_node

    def _hint(extra) -> dict:
        return cast("dict", extra["design_hint"])  # 嵌套是纯 JSON 数据（object）——测试里收窄成 dict 读写

    original = _hint(get_node("model__RF").node.extra)["cat_support"]
    info = get_node_info("model", "RF")
    assert _hint(info.extra)["cat_support"] == original
    _hint(info.extra)["cat_support"] = "MUTATED"
    assert _hint(get_node("model__RF").node.extra)["cat_support"] == original
    assert _hint(get_node_info("model", "RF").extra)["cat_support"] == original


def test_unavailable_node_keeps_own_reason_when_edge_probe_fails(monkeypatch, caplog):
    """节点自身不可用 + 其边探针撞缺依赖：原因取节点自己的（原样透传），bindings 读不到才置
    None——装载错误只进日志，不盖掉真正的原因。"""
    import logging

    import mflowy.driver.discover as discover_mod
    import mflowy.driver.module as module

    def _thunky(payload, **_):
        """缺重栈的节点。"""

    class _EdgeAlsoBroken:
        def list_all(self):
            return {"load": ["thunky"]}

        def node(self, key):
            return Resolved(_entry(_thunky), ModuleNotFoundError("No module named 'spark'", name="spark"))

        def find_edge(self, name):
            raise ImportError("No module named 'plotly'")

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _EdgeAlsoBroken())
    with caplog.at_level(logging.WARNING):
        (load,) = module.list_nodes(namespace="load")
    assert load.nodes == [
        NodeEntry(name="load__thunky", upstream=None, available=False, reason="No module named 'spark'")
    ]
    assert any("plotly" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "make_defect",
    [
        lambda: RuntimeError("回调自身缺陷"),
        lambda: ImportError("No module named 'in_callback'"),
        lambda: ModuleNotFoundError("No module named 'in_callback'", name="in_callback"),
    ],
    ids=["runtime", "import-error", "module-not-found"],
)
def test_list_nodes_callback_defect_propagates_unwrapped(monkeypatch, make_defect):
    """回调自身抛出的异常 = 插件 bug：原样上抛、不降级，不冒充「不可用」或「读不到条目」
    （#261 裁定 2——导入类异常同样上抛，不被「import 失败 → 降级条目」的分支吞掉）。
    替身只改词表，节点解析走真目录（暖命中 + 解析点求值）。"""
    import mflowy.driver.discover as discover_mod
    import mflowy.driver.module as module

    defect = make_defect()

    def _raise():
        raise defect

    @node(namespace="load", available_callback=_raise)
    def _mi_callback_defect(payload, **_):
        """回调有缺陷的节点。"""

    real = discover_mod._DEFAULT_CATALOG

    class _Defective:
        def list_all(self):
            return {"load": ["_mi_callback_defect"]}

        def node(self, key):
            return real.node(key)

        def find_edge(self, name):
            return real.find_edge(name)

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _Defective())
    with pytest.raises(type(defect)) as ei:
        module.list_nodes(namespace="load")
    assert ei.value is defect


def test_get_node_info_carries_extra_only_when_declared(fake_plugins, monkeypatch):
    """#272：可用节点的查询结果带 extra（原样内容）；没声明的为空；不可用节点不出 extra。"""
    import mflowy.driver.discover as discover_mod

    @node(namespace="load", extra={"design_hint": {"k": "v"}})
    def _tmi_extra(payload, **_):
        """带附带说明的节点。"""

    @node(namespace="load")
    def _tmi_plain(payload, **_):
        """没有附带说明的节点。"""

    fake_plugins.setdefault("load", {})["tmi_extra"] = _tmi_extra
    fake_plugins.setdefault("load", {})["tmi_plain"] = _tmi_plain
    assert get_node_info("load", "tmi_extra").extra == {"design_hint": {"k": "v"}}
    assert get_node_info("load", "tmi_plain").extra == {}

    entry = NODE_REGISTRY["load___tmi_extra"]  # 装饰落注册表的真条目
    real = discover_mod._DEFAULT_CATALOG
    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _OneNode(real, lambda key: Resolved(entry, "缺 spark")))
    unavailable = get_node_info("load", "tmi_extra")
    assert unavailable.available is False and unavailable.extra == {}


def test_list_nodes_unknown_namespace_raises_catalog_miss():
    """namespace miss → CatalogMiss（类型化）——与节点 miss 同族，可用 Available 自纠。"""
    with pytest.raises(CatalogMiss, match="Available") as ei:
        list_nodes(namespace="no_such_ns")
    assert ei.value.name == "no_such_ns"  # namespace 级 miss：name 即所缺 namespace
    assert ei.value.namespace == ""


def test_list_nodes_miss_during_enumeration_propagates(monkeypatch):
    """枚举中段目录 miss（如 TOCTOU）fail-loud 透传——miss 不是「坏节点降级」。"""
    import mflowy.driver.discover as discover_mod

    def _ok_node(payload, **_):
        """富化正常。"""

    class _MidMiss:
        def list_all(self):
            return {"load": ["ok", "ghost"]}

        def node(self, key):
            if key == "load__ghost":
                raise CatalogMiss("load", "ghost", ["ok"])  # 枚举期目录变更：表里有名、目录已 miss
            return Resolved(_entry(_ok_node), None)

        def find_edge(self, name):
            return None

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _MidMiss())
    with pytest.raises(CatalogMiss, match="ghost"):
        list_nodes(namespace="load")
