"""注册表契约：建模方法清单（经目录唯一 adapter 解析、只含当前环境可用者）与结构
合法性判定。

知识归位后的真源——auto 节点已退役（π 上移会话引擎），声明面由 registry 聚合、
建模会话（FE pin 守卫）与候选生成共同消费。#31：清单 = 目录 model 词表过滤带
design_hint 声明者（强制完整声明——未声明 = 对会话不可见）；#271：枚举与解析
经目录唯一 adapter（``get_node`` 三步门——``get_node`` 会拒的声明不再被放行）；
#272：声明载体 = 装饰器附带说明 ``@node(extra={"design_hint": {...}})``，节点函数
零属性挂载。
"""

import logging
import sys
import types
from importlib.metadata import EntryPoint
from typing import cast

import pytest
from mflowy.driver.config import split_node_key
from mflowy.driver.discover import CatalogMiss, DeclarationMismatch, Resolved, _checked
from mflowy.driver.node import NODE_REGISTRY, node
from mflowy.model import registry

_GOOD_HINT = {"cat_support": "native", "scaling_need": False, "min_samples": 30}
_TREE_REASONS = {
    "XGB": "No module named 'xgboost'",
    "LGBM": "No module named 'lightgbm'",
    "CAT": "No module named 'catboost'",
}


# ── 替身（注册键跨模块唯一——桩名带 TREG 前缀）：建模声明 = 装饰器附带说明 extra["design_hint"] ──


def _treg_plain(*args: object, **kwargs: object) -> None:
    """未装饰的裸函数：目录里有它的声明、却没经 ``@node`` 注册——旧实现 ``ep.load()`` 直取后会放行。"""


def _declared(name: str, hint: object, **node_kw) -> object:
    """动态替身：以 ``name`` 为函数名（= 注册键尾段）经 ``@node`` 声明 design_hint——
    声明在装饰期冻结，坏声明矩阵逐例各立一桩。"""

    def stand_in(payload, **_):
        """坏声明矩阵替身。"""

    stand_in.__name__ = name
    stand_in.__qualname__ = name
    return node(namespace="model", extra={"design_hint": hint}, **node_kw)(stand_in)


@node(namespace="model", extra={"design_hint": _GOOD_HINT})
def TREG_GOOD(payload, **_):
    """替身：合格声明（design_hint 三键齐备）。"""


@node(namespace="model")
def TREG_NODECL(payload, **_):
    """替身：model 词表里的节点，未声明 design_hint（如 loader）——对会话不可见。"""


@node(namespace="other", extra={"design_hint": _GOOD_HINT})
def TREG_WRONGNS(payload, **_):
    """替身：装饰在别的 namespace，声明却写成 model.TREG_WRONGNS。"""


@node(namespace="model", extra={"design_hint": _GOOD_HINT})
def TREG_REAL(payload, **_):
    """替身：声明用别名键 model.TREG_ALIAS 指向它。"""


@node(namespace="model", available_callback=lambda: "TREG 缺重栈", extra={"design_hint": _GOOD_HINT})
def TREG_UNAVAIL(payload, **_):
    """替身：当前环境恒不可用（可用性回调带 str 原因）。"""


# ── adapter 缝位：向 model 词表注入 entry point ─────────────────────────────


def _ep(monkeypatch, name: str, obj: object) -> EntryPoint:
    """指向内存假模块的 entry point（声明名 = ``model.<name>``）：``ep.load()`` 走生产
    实现（import_module + getattr），对象原样取回。"""
    module = types.ModuleType(f"_treg_fake_{name.lower()}")
    module.__dict__["obj"] = obj
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return EntryPoint(f"model.{name}", f"{module.__name__}:obj", "mflowy.builtin_plugins")


def _inject(monkeypatch, *ghosts: str, **eps: EntryPoint) -> None:
    """向 model 词表注入 entry point（patch 唯一 adapter 位）：真 adapter 外包一层，
    注入条目的解析走生产同一条加载门（``discover._checked``——``ep.load()`` 后按同一
    node_key 查注册表），其余键原样委托。``ghosts`` = 词表有名、解析即 miss 的名字。"""
    from mflowy.driver import discover

    real = discover._DEFAULT_CATALOG

    def _injected(key: str) -> EntryPoint | None:
        ns, name = split_node_key(key)
        return eps.get(name) if ns == "model" else None

    class _Injected:
        def list_all(self) -> dict[str, list[str]]:
            grouped = {ns: list(names) for ns, names in real.list_all().items()}
            grouped["model"] = sorted([*grouped.get("model", []), *eps, *ghosts])
            return grouped

        def node(self, key: str) -> Resolved:
            ns, name = split_node_key(key)
            if ns == "model" and name in ghosts:  # 枚举期目录变更（TOCTOU）：表里有名、目录已 miss
                raise CatalogMiss(ns, name, self.list_all()["model"])
            ep = _injected(key)
            if ep is not None:
                loaded = _checked(ep, key, "node", NODE_REGISTRY)
                return Resolved(loaded, loaded.available())
            return real.node(key)

        def find_edge(self, edge_name: str):
            return real.find_edge(edge_name)

        def entry(self, key: str) -> EntryPoint | None:
            return _injected(key) or real.entry(key)

    monkeypatch.setattr(discover, "_DEFAULT_CATALOG", _Injected())


# ── 清单枚举：经唯一 adapter 解析、只含当前环境可用的方法 ──────────────────


def test_modeling_methods_lists_builtin_declarations():
    """builtin 五个内置方法的 design_hint 声明齐备（``@node(extra=...)``）且逐条过准入校验。五个内置方法节点
    模块都模块级零重栈导入（#270），声明在任何环境都读得到——不再有 import 失败降级，各自按
    当前环境可用性落在可用面或不可用面。条目 = 平铺的 design_hint 三键；model 词表里不带
    design_hint 的节点对会话不可见。"""
    from mflowy.driver.discover import list_all

    methods = registry.modeling_methods()
    unavailable = registry.unavailable_methods()
    assert not set(methods) & set(unavailable)  # 两面不交
    builtin = {"XGB", "LGBM", "CAT", "RF", "MLP"}
    assert set(methods) | set(unavailable) == builtin
    for method, hint in methods.items():
        assert set(hint) == {"cat_support", "scaling_need", "min_samples"}, method
        assert hint["cat_support"] in {"native", "encode"}, method
        assert isinstance(hint["scaling_need"], bool), method
        assert type(hint["min_samples"]) is int and hint["min_samples"] >= 20, method
    # 语义锚：树系原生类别 / sklearn 系需编码 / MLP 需缩放
    assert methods["XGB"]["cat_support"] == "native"
    assert methods["RF"]["cat_support"] == "encode"
    assert methods["MLP"]["scaling_need"] is True
    # 声明即入目录：model 词表里不带 design_hint 的节点（loader 等）对会话不可见
    others = set(list_all()["model"]) - builtin
    assert others and not others & (set(methods) | set(unavailable)), sorted(others)


def test_only_available_methods_in_thin_local(thin_local):
    """瘦装 + local：XGB/LGBM/CAT 缺库不可用——不进清单，另出不可用视图带原生原因
    （原因原样透传，不包装）。"""
    methods = registry.modeling_methods()
    assert not set(_TREE_REASONS) & set(methods)
    assert {"RF"} <= set(methods)
    assert registry.unavailable_methods() == _TREE_REASONS


def test_thin_install_under_non_local_provider_lists_all(thin_local, monkeypatch):
    """非 local provider（remote / 自定义）：三个方法照常可用、全进清单——判定 provider
    优先，缺库不构成不可用（计算在容器或远端完成）。"""
    import mflowy.model.job_provider as jp
    from mflowy.model.job_provider.protocol import JobProvider

    jp.set_job_provider(cast("JobProvider", object()))  # 覆盖单例：执行模式已非 local
    methods = registry.modeling_methods()
    assert {"XGB", "LGBM", "CAT", "RF"} <= set(methods)
    assert registry.unavailable_methods() == {}


@pytest.mark.parametrize(
    ("declared", "obj", "hint"),
    [
        ("TREG_PLAIN", _treg_plain, "未装饰"),
        ("TREG_WRONGNS", TREG_WRONGNS, "other__TREG_WRONGNS"),
        ("TREG_ALIAS", TREG_REAL, "model__TREG_REAL"),
    ],
    ids=["undecorated", "wrong-namespace", "alias-key"],
)
def test_declarations_get_node_refuses_are_rejected(monkeypatch, declared, obj, hint):
    """旧实现 ``ep.load()`` 直取会放行 ``get_node`` 会拒的方法（未装饰 / 错 namespace /
    别名键）——过得了开局准入、下一步才炸；清单经 ``get_node`` 三步门后在同一处拒绝
    （``DeclarationMismatch`` fail-loud，带实际注册键候选）。"""
    _inject(monkeypatch, **{declared: _ep(monkeypatch, declared, obj)})
    with pytest.raises(DeclarationMismatch, match=declared) as rejected:
        registry.modeling_methods()
    assert hint in str(rejected.value)
    with pytest.raises(DeclarationMismatch, match=declared):  # 不可用视图与清单同一次枚举、同一道门
        registry.unavailable_methods()


def test_third_party_node_with_design_hint_enters_catalog(monkeypatch):
    """第三方节点声明了 design_hint 即进清单：条目 = 过准入校验后的平铺 design_hint。"""
    _inject(monkeypatch, TREG_GOOD=_ep(monkeypatch, "TREG_GOOD", TREG_GOOD))
    assert registry.modeling_methods()["TREG_GOOD"] == _GOOD_HINT


def test_node_without_design_hint_is_invisible_to_session(monkeypatch):
    """model 词表里的节点未声明 design_hint：两面清单都不出现（DAG 词表不受影响）；
    单方法读取同判——fail-loud 带可用方法清单。"""
    _inject(monkeypatch, TREG_NODECL=_ep(monkeypatch, "TREG_NODECL", TREG_NODECL))
    assert "TREG_NODECL" not in registry.modeling_methods()
    assert "TREG_NODECL" not in registry.unavailable_methods()
    with pytest.raises(ValueError, match="未声明"):
        registry.method_meta("TREG_NODECL")


def test_unavailable_declared_method_is_listed_with_its_reason(monkeypatch):
    """已声明但不可用的方法不进清单，原因（str 形态同样原样透传）进不可用视图。"""
    _inject(monkeypatch, TREG_UNAVAIL=_ep(monkeypatch, "TREG_UNAVAIL", TREG_UNAVAIL))
    assert "TREG_UNAVAIL" not in registry.modeling_methods()
    assert registry.unavailable_methods()["TREG_UNAVAIL"] == "TREG 缺重栈"


def test_import_failure_skips_method_with_warning(monkeypatch, caplog):
    """读不到条目的优雅降级（红线 5）：``get_node`` 抛 ``ImportError``（读不到声明）→ 该方法
    跳过 + warning（带条目路径），其余方法照常。内置方法缺依赖不走这条——模块级零重栈
    导入 + 可用性回调，落 unavailable 一面（#261/#270，见
    ``test_unavailable_declared_method_is_listed_with_its_reason``）。"""
    _inject(
        monkeypatch,
        TREG_BROKEN=EntryPoint("model.TREG_BROKEN", "no_such_module_for_registry_test:fn", "mflowy.builtin_plugins"),
    )
    with caplog.at_level(logging.WARNING):
        methods = registry.modeling_methods()
        unavailable = registry.unavailable_methods()
    assert "TREG_BROKEN" not in methods and "TREG_BROKEN" not in unavailable
    assert {"RF", "XGB"} <= set(methods)
    assert any(
        "TREG_BROKEN" in r.getMessage() and "no_such_module_for_registry_test:fn" in r.getMessage()
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


def test_callback_raised_import_error_propagates_not_skipped(monkeypatch):
    """#261 裁定 2：方法节点的可用性回调自身抛出的异常（含导入类）原样上抛——不被
    「import 失败 → 跳过 + warning」的降级分支吞掉，方法不会无声无息地从两张清单同时消失
    （点名它只会得到一句误导的「不在已声明方法清单」）。替身只把该方法放进 model 词表，解析走真目录。"""
    from mflowy.driver import discover

    boom = ModuleNotFoundError("No module named 'inside_callback'", name="inside_callback")

    def _raise():
        raise boom

    @node(namespace="model", available_callback=_raise, extra={"design_hint": _GOOD_HINT})
    def TREG_CALLBACK_BOOM(payload, **_):
        """替身：可用性回调自身抛导入类异常（插件 bug）。"""

    real = discover._DEFAULT_CATALOG

    class _WithDefective:
        def list_all(self):
            grouped = {ns: list(names) for ns, names in real.list_all().items()}
            grouped["model"] = sorted([*grouped.get("model", []), "TREG_CALLBACK_BOOM"])
            return grouped

        def node(self, key):
            return real.node(key)  # 真解析面：暖命中 + 解析点求值（回调在此抛出）

        def find_edge(self, name):
            return real.find_edge(name)

        def entry(self, key):
            return real.entry(key)

    monkeypatch.setattr(discover, "_DEFAULT_CATALOG", _WithDefective())
    with pytest.raises(ModuleNotFoundError) as ei:
        registry.modeling_methods()
    assert ei.value is boom


def test_catalog_miss_during_enumeration_propagates(monkeypatch):
    """枚举中段目录 miss（如 TOCTOU——词表有名、解析即 miss）fail-loud 透传：
    ``CatalogMiss`` 虽是 ``ImportError`` 子类，也不是「坏节点降级」。"""
    _inject(monkeypatch, "TREG_GHOST")
    with pytest.raises(CatalogMiss, match="TREG_GHOST"):
        registry.modeling_methods()


# ── 准入校验：坏 design_hint 在聚合期 fail-loud（附声明义务指引） ───────────

_BAD_HINTS = [
    ("missing-key", {"scaling_need": False, "min_samples": 30}, "缺键"),  # 缺 cat_support
    ("unknown-key", {**_GOOD_HINT, "resource_axis": {}}, "未知键"),  # 退役键回潮
    ("bad-cat-support", {**_GOOD_HINT, "cat_support": "maybe"}, "native"),  # cat_support 值域
    ("bad-scaling-need", {**_GOOD_HINT, "scaling_need": "no"}, "bool"),  # scaling_need 异型
    ("bad-min-samples", {**_GOOD_HINT, "min_samples": 1.5}, "int"),  # min_samples 异型
    ("bool-min-samples", {**_GOOD_HINT, "min_samples": True}, "int"),  # bool 不算 int
    ("null", None, "Mapping"),  # 显式 null：键在即算声明，不按「未声明」放过
    ("not-mapping", "not-a-mapping", "Mapping"),  # 异型声明
]


@pytest.mark.parametrize(("case", "hint", "expect_hint"), _BAD_HINTS, ids=[case for case, _, _ in _BAD_HINTS])
def test_bad_design_hint_fails_loud_with_duty_hint(monkeypatch, case, hint, expect_hint):
    """坏 design_hint 在聚合期 raise 并附声明义务文案（``@node(namespace="model",
    extra={"design_hint": {...}})``）——不留到会话中途裸 KeyError。"""
    name = f"TREG_BAD_{case.upper().replace('-', '_')}"
    stand_in = _declared(name, hint)
    _inject(monkeypatch, **{name: _ep(monkeypatch, name, stand_in)})

    with pytest.raises((TypeError, ValueError), match=expect_hint) as rejected:
        registry.modeling_methods()
    message = str(rejected.value)
    assert 'extra={"design_hint"' in message and "方法清单声明义务" in message, message


def test_unavailable_method_with_bad_design_hint_still_fails_loud(monkeypatch):
    """准入校验对读得到的声明一律生效——坏声明不因该方法暂不可用而潜伏（执行模式一
    切换即炸的延迟雷）。"""
    stand_in = _declared("TREG_UNAVAIL_BAD", {"cat_support": "native"}, available_callback=lambda: "TREG 缺重栈")
    _inject(monkeypatch, TREG_UNAVAIL_BAD=_ep(monkeypatch, "TREG_UNAVAIL_BAD", stand_in))

    with pytest.raises(ValueError, match="缺键"):
        registry.modeling_methods()


# ── 单方法读取（#271）：不经「可用性过滤后的清单」 ───────────────────────────


def test_method_meta_returns_admitted_declaration():
    """单方法读取：经 ``get_node`` 解析该节点，``extra["design_hint"]`` 过准入校验后回
    平铺三键（普通 dict）。"""
    assert registry.method_meta("LGBM") == {"cat_support": "native", "scaling_need": False, "min_samples": 30}
    assert registry.method_meta("MLP") == {"cat_support": "encode", "scaling_need": True, "min_samples": 100}


def test_method_meta_reads_declaration_of_unavailable_method(thin_local):
    """开局可用、会话中途不可用的方法：声明是静态知识，照读得到——不因清单只含
    当前可用的方法而 KeyError（拒绝归计算动作）。"""
    assert "XGB" not in registry.modeling_methods()
    assert registry.method_meta("XGB")["cat_support"] == "native"


def test_method_meta_fails_loud_for_undeclared_node():
    """节点在目录、未声明 design_hint（loader）= 对会话不可见：fail-loud 带可用方法清单。"""
    with pytest.raises(ValueError, match="未声明") as rejected:
        registry.method_meta("loader")
    assert str(sorted(registry.modeling_methods())) in str(rejected.value)


def test_method_meta_fails_loud_with_available_list_on_catalog_miss():
    """目录 miss（插件被卸载 / 拼错）：带可用方法清单 fail-loud，原生 miss 留作 cause。"""
    with pytest.raises(ValueError, match="可用方法清单") as rejected:
        registry.method_meta("NO_SUCH")
    assert isinstance(rejected.value.__cause__, CatalogMiss)
    assert str(sorted(registry.modeling_methods())) in str(rejected.value)


def test_method_meta_passes_through_the_resolution_gate(monkeypatch):
    """与清单同一道门：坏声明（``DeclarationMismatch``）与准入失败照常上抛。"""
    bad = _declared("TREG_BAD_MISSING", {"cat_support": "native"})
    _inject(
        monkeypatch,
        TREG_PLAIN=_ep(monkeypatch, "TREG_PLAIN", _treg_plain),
        TREG_BAD_MISSING=_ep(monkeypatch, "TREG_BAD_MISSING", bad),
    )

    with pytest.raises(DeclarationMismatch, match="TREG_PLAIN"):
        registry.method_meta("TREG_PLAIN")
    with pytest.raises(ValueError, match="缺键"):
        registry.method_meta("TREG_BAD_MISSING")


def test_valid_structure_matrix():
    """invalid 组合（encode 系方法 + passthrough 类别列）被预过滤；合法组合放行——相容性
    读该方法自己的声明（``method_meta``），不经整本清单。"""
    has_cat = True
    rf, mlp, xgb = (registry.method_meta(f) for f in ("RF", "MLP", "XGB"))
    assert not registry.valid_structure(("passthrough", "passthrough"), has_cat, rf)
    assert not registry.valid_structure(("passthrough", "passthrough"), has_cat, mlp)
    assert registry.valid_structure(("ordinal", "passthrough"), has_cat, rf)
    assert registry.valid_structure(("passthrough", "standard"), has_cat, xgb)
    # 无类别列时编码槽一律坍缩为 passthrough
    assert not registry.valid_structure(("onehot", "standard"), has_cat=False, hint=xgb)


def test_fe_vocab_nodes_resolve_in_catalog():
    """FE 词表每个档位的节点都在目录里可解析——槽位→节点名映射与 x_transformer 词表
    同一解析面，新增编码/缩放档漏注册节点即红（``CatalogMiss`` fail-loud）。"""
    from mflowy.driver.config import node_key
    from mflowy.driver.discover import get_node

    for slots in (registry.FE_CAT_NODES, registry.FE_NUM_NODES):
        for node_name in slots.values():
            resolved = get_node(node_key("x_transformer", node_name))
            assert resolved.node.ns == "x_transformer", node_name
