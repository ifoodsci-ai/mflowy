"""注册表契约：建模方法清单（经目录唯一 adapter 解析、只含当前环境可用者）与结构
合法性判定。

知识归位后的真源——auto 节点已退役（π 上移会话引擎），声明面由 registry 聚合、
建模会话（FE pin 守卫）与候选生成共同消费。#31：清单 = 目录 model 词表过滤
``.mdp_family`` 声明者（强制完整声明——未声明 = 对会话不可见）；#271：枚举与解析
经目录唯一 adapter（``get_node`` 三步门——``get_node`` 会拒的声明不再被放行）。
"""

import importlib.util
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
from mflowy.model.model.lightgbm import LGBM

_GOOD_STRUCTURE = {"cat_support": "native", "scaling_need": False, "min_samples": 30}
_GOOD_DECLARATION = {"structure": dict(_GOOD_STRUCTURE), "machinery": lambda *a: None}
_TREE_REASONS = {
    "XGB": "No module named 'xgboost'",
    "LGBM": "No module named 'lightgbm'",
    "CAT": "No module named 'catboost'",
}


def _torch_present() -> bool:
    """MLP 模块顶层牵 torch（[local] extra）：不在位即导不进——装载降级跳过（红线 5）。"""
    return importlib.util.find_spec("torch") is not None


# ── 替身（注册键跨模块唯一——桩名带 TREG 前缀）：.mdp_family 是节点函数上的手工尾巴 ──


def _treg_plain(*args: object, **kwargs: object) -> None:
    """未装饰的裸函数：旧实现 ``ep.load()`` 直取后会放行带声明的它。"""


_treg_plain.mdp_family = dict(_GOOD_DECLARATION)


@node(namespace="model")
def TREG_GOOD(payload, **_):
    """替身：合格声明（structure + machinery + fit_params）。"""


TREG_GOOD.mdp_family = {
    **_GOOD_DECLARATION,
    "fit_params": lambda **overrides: {"early_stopping_rounds": 50, **overrides},
}
_TREG_FIT_PARAMS = TREG_GOOD.mdp_family["fit_params"]


@node(namespace="model")
def TREG_BAD(payload, **_):
    """替身：声明由用例逐个注入（坏声明矩阵）。"""


@node(namespace="other")
def TREG_WRONGNS(payload, **_):
    """替身：装饰在别的 namespace，声明却写成 model.TREG_WRONGNS。"""


TREG_WRONGNS.mdp_family = dict(_GOOD_DECLARATION)


@node(namespace="model")
def TREG_REAL(payload, **_):
    """替身：声明用别名键 model.TREG_ALIAS 指向它。"""


TREG_REAL.mdp_family = dict(_GOOD_DECLARATION)


@node(namespace="model", available_callback=lambda: "TREG 缺重栈")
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
    """builtin 五族 ``.mdp_family`` 声明齐备（尾巴三并一：structure 直书 + regularizers
    并入）且逐条过准入校验；torch 不在位的环境 MLP 导不进——装载降级跳过，期望集随之
    二分。条目只含 ``mdp_family``（``pyfunc`` 自 #141 起无生产消费方）；model 词表里
    不带 ``.mdp_family`` 的节点（loader / statistics）对会话不可见。"""
    methods = registry.modeling_methods()
    expected = {"XGB", "LGBM", "CAT", "RF"} | ({"MLP"} if _torch_present() else set())
    assert set(methods) == expected
    for fam, entry in methods.items():
        assert set(entry) == {"mdp_family"}, fam
        meta = entry["mdp_family"]
        # 尾巴三并一后：structure（相容声明）+ regularizers（正则面）+ machinery
        # （会话直调的 estimator 机器）；LGBM 另有 fit_params
        assert {"structure", "machinery", "regularizers"} <= set(meta), fam
        assert set(meta) <= {"structure", "machinery", "fit_params", "regularizers"}, fam
        assert isinstance(meta["regularizers"], tuple) and all(isinstance(r, str) for r in meta["regularizers"]), fam
        st = meta["structure"]
        assert st["cat_support"] in {"native", "encode"}, fam
        assert isinstance(st["scaling_need"], bool), fam
        assert st["min_samples"] >= 20, fam
    # 语义锚：树系原生类别 / sklearn 系需编码 / MLP 需缩放
    assert methods["XGB"]["mdp_family"]["structure"]["cat_support"] == "native"
    assert methods["RF"]["mdp_family"]["structure"]["cat_support"] == "encode"
    if "MLP" in methods:  # 无 torch 环境 MLP 已降级跳过
        assert methods["MLP"]["mdp_family"]["structure"]["scaling_need"] is True


def test_only_available_methods_in_thin_local(thin_local):
    """瘦装 + local：XGB/LGBM/CAT 缺库不可用——不进清单，另出不可用视图带原生原因
    （原因原样透传，不包装）。"""
    methods = registry.modeling_methods()
    assert not set(_TREE_REASONS) & set(methods)
    assert {"RF"} <= set(methods)
    assert registry.unavailable_methods() == _TREE_REASONS


def test_thin_install_under_non_local_provider_lists_all(thin_local, monkeypatch):
    """非 local provider（remote / 自定义）：三族照常可用、全进清单——判定 provider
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
    """旧实现 ``ep.load()`` 直取会放行 ``get_node`` 会拒的族（未装饰 / 错 namespace /
    别名键）——过得了开局准入、下一步才炸；清单经 ``get_node`` 三步门后在同一处拒绝
    （``DeclarationMismatch`` fail-loud，带实际注册键候选）。"""
    _inject(monkeypatch, **{declared: _ep(monkeypatch, declared, obj)})
    with pytest.raises(DeclarationMismatch, match=declared) as rejected:
        registry.modeling_methods()
    assert hint in str(rejected.value)
    with pytest.raises(DeclarationMismatch, match=declared):  # 不可用视图与清单同一次枚举、同一道门
        registry.unavailable_methods()


def test_good_declaration_is_admitted(monkeypatch):
    """合格声明照常入清单（structure/regularizers/machinery/fit_params 全形态——
    fit_params 与 LGBM 同形：``(**overrides) -> dict`` 的 fit kwargs 工厂；regularizers
    可缺省 = 无正则旋钮的族）。"""
    _inject(monkeypatch, TREG_GOOD=_ep(monkeypatch, "TREG_GOOD", TREG_GOOD))
    methods = registry.modeling_methods()
    assert methods["TREG_GOOD"]["mdp_family"]["fit_params"] is _TREG_FIT_PARAMS


def test_unavailable_declared_method_is_listed_with_its_reason(monkeypatch):
    """已声明但不可用的方法不进清单，原因（str 形态同样原样透传）进不可用视图。"""
    monkeypatch.setattr(TREG_UNAVAIL, "mdp_family", dict(_GOOD_DECLARATION), raising=False)
    _inject(monkeypatch, TREG_UNAVAIL=_ep(monkeypatch, "TREG_UNAVAIL", TREG_UNAVAIL))
    assert "TREG_UNAVAIL" not in registry.modeling_methods()
    assert registry.unavailable_methods()["TREG_UNAVAIL"] == "TREG 缺重栈"


def test_import_failure_skips_method_with_warning(monkeypatch, caplog):
    """缺依赖优雅降级（红线 5）：``get_node`` 抛 ``ImportError``（读不到声明）→ 该方法
    跳过 + warning（带条目路径），其余方法照常——无 torch 环境开得了 RF 会话。"""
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


def test_catalog_miss_during_enumeration_propagates(monkeypatch):
    """枚举中段目录 miss（如 TOCTOU——词表有名、解析即 miss）fail-loud 透传：
    ``CatalogMiss`` 虽是 ``ImportError`` 子类，也不是「坏节点降级」。"""
    _inject(monkeypatch, "TREG_GHOST")
    with pytest.raises(CatalogMiss, match="TREG_GHOST"):
        registry.modeling_methods()


# ── #58 准入校验：坏声明在聚合期 fail-loud（附声明义务指引） ───────────────


@pytest.mark.parametrize(
    "bad_declaration,expect_hint",
    [
        ({"structure": _GOOD_STRUCTURE}, "machinery"),  # 缺 machinery
        (
            {"structure": {"cat_support": "native", "min_samples": 30}, "machinery": lambda *a: None},
            "scaling_need",
        ),  # structure 缺键
        (
            {
                "structure": {"cat_support": "maybe", "scaling_need": False, "min_samples": 30},
                "machinery": lambda *a: None,
            },
            "native",
        ),  # cat_support 值域
        (
            {"structure": _GOOD_STRUCTURE, "machinery": lambda *a: None, "resource_axis": {}},
            "未知键",
        ),  # 退役键回潮
        (
            {"structure": _GOOD_STRUCTURE, "machinery": lambda *a: None, "regularizers": "my_l2"},
            "正则面",
        ),  # regularizers 异型（串非元组）
        ("not-a-mapping", "Mapping"),  # 异型声明
    ],
    ids=[
        "missing-machinery",
        "structure-missing-key",
        "bad-cat-support",
        "unknown-key",
        "bad-regularizers",
        "not-mapping",
    ],
)
def test_bad_declaration_fails_loud_with_duty_hint(monkeypatch, bad_declaration, expect_hint):
    """坏 ``.mdp_family`` 在聚合期 raise（带声明义务指引）——不留到会话中途裸 KeyError。"""
    monkeypatch.setattr(TREG_BAD, "mdp_family", bad_declaration, raising=False)
    _inject(monkeypatch, TREG_BAD=_ep(monkeypatch, "TREG_BAD", TREG_BAD))

    with pytest.raises((TypeError, ValueError), match=expect_hint):
        registry.modeling_methods()


def test_unavailable_method_with_bad_declaration_still_fails_loud(monkeypatch):
    """准入校验对读得到的声明一律生效——坏声明不因该方法暂不可用而潜伏（执行模式一
    切换即炸的延迟雷）。"""
    monkeypatch.setattr(TREG_UNAVAIL, "mdp_family", {"structure": dict(_GOOD_STRUCTURE)}, raising=False)
    _inject(monkeypatch, TREG_UNAVAIL=_ep(monkeypatch, "TREG_UNAVAIL", TREG_UNAVAIL))

    with pytest.raises(ValueError, match="machinery"):
        registry.modeling_methods()


# ── 单方法读取（#271）：不经「可用性过滤后的清单」 ───────────────────────────


def test_family_meta_returns_admitted_declaration():
    """单方法读取：经 ``get_node`` 解析该节点，``.mdp_family`` 过准入校验后回
    （fit_params 等可调用对象同一性保持）。"""
    meta = registry.family_meta("LGBM")
    assert meta["structure"]["cat_support"] == "native"
    assert callable(meta["machinery"])
    assert meta["fit_params"] is LGBM.mdp_family["fit_params"]


def test_family_meta_reads_declaration_of_unavailable_method(thin_local):
    """开局可用、会话中途不可用的方法：声明是静态知识，照读得到——不因清单只含
    当前可用的方法而 KeyError（拒绝归计算动作）。"""
    assert "XGB" not in registry.modeling_methods()
    assert registry.family_meta("XGB")["structure"]["cat_support"] == "native"


def test_family_meta_fails_loud_for_undeclared_node():
    """节点在目录、无 ``.mdp_family``（loader）= 对会话不可见：fail-loud 带可用方法清单。"""
    with pytest.raises(ValueError, match="未声明") as rejected:
        registry.family_meta("loader")
    assert str(sorted(registry.modeling_methods())) in str(rejected.value)


def test_family_meta_fails_loud_with_available_list_on_catalog_miss():
    """目录 miss（插件被卸载 / 拼错）：带可用方法清单 fail-loud，原生 miss 留作 cause。"""
    with pytest.raises(ValueError, match="可用方法") as rejected:
        registry.family_meta("NO_SUCH")
    assert isinstance(rejected.value.__cause__, CatalogMiss)
    assert str(sorted(registry.modeling_methods())) in str(rejected.value)


def test_family_meta_passes_through_the_resolution_gate(monkeypatch):
    """与清单同一道门：坏声明（``DeclarationMismatch``）与准入失败照常上抛。"""
    monkeypatch.setattr(TREG_BAD, "mdp_family", {"structure": dict(_GOOD_STRUCTURE)}, raising=False)
    _inject(
        monkeypatch,
        TREG_PLAIN=_ep(monkeypatch, "TREG_PLAIN", _treg_plain),
        TREG_BAD=_ep(monkeypatch, "TREG_BAD", TREG_BAD),
    )

    with pytest.raises(DeclarationMismatch, match="TREG_PLAIN"):
        registry.family_meta("TREG_PLAIN")
    with pytest.raises(ValueError, match="machinery"):
        registry.family_meta("TREG_BAD")


def test_valid_structure_matrix():
    """invalid 组合（encode 系族 + passthrough 类别列）被预过滤；合法组合放行——相容性
    读该方法自己的声明（``family_meta``），不经整本清单。"""
    has_cat = True
    rf, mlp, xgb = (registry.family_meta(f) for f in ("RF", "MLP", "XGB"))
    assert not registry.valid_structure(("passthrough", "passthrough", "RF"), has_cat, rf)
    assert not registry.valid_structure(("passthrough", "passthrough", "MLP"), has_cat, mlp)
    assert registry.valid_structure(("ordinal", "passthrough", "RF"), has_cat, rf)
    assert registry.valid_structure(("passthrough", "standard", "XGB"), has_cat, xgb)
    # 无类别列时编码槽一律坍缩为 passthrough
    assert not registry.valid_structure(("onehot", "standard", "XGB"), has_cat=False, meta=xgb)


def test_build_ct_covers_every_fe_option():
    """#58 US11：FE 词表每个档位都能装配——槽位→节点名映射唯一真源（词表/DAG/
    装配同一解析面），新增编码/缩放档漏注册节点即红（CatalogMiss fail-loud）。"""
    import pandas as pd

    # x_y 物化后的 dtype 面（数值 float / 类别 category——x_transformer 列检测的前提）
    X = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0],
            "cat": pd.Series(["a", "b", "a", "b"], dtype="category"),
        }
    )
    y = pd.DataFrame({"t": [0.0, 1.0, 0.0, 1.0]})
    spec = (X, y, "regressor")

    for cat in registry.CAT_ENCODERS:
        for num in registry.NUM_SCALERS:
            ct = registry.build_ct(cat, num, spec)
            if cat == "passthrough" and num == "passthrough":
                assert ct is None  # 全空槽 = 可选边语义
            else:
                assert ct is not None, (cat, num)

    assert registry.build_ct("passthrough", "passthrough", spec) is None
