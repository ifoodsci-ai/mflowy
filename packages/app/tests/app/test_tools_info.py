"""info 工具行为测试 — file_hash / list_nodes / get_node_info 返回 JSON 消息。"""

import hashlib

import pytest
from mflowy.app.tools import file_hash, get_node_info, list_nodes


def test_file_hash_sha256_default(tmp_path):
    f = tmp_path / "data.csv"
    f.write_bytes(b"mflowy")
    assert file_hash(str(f)) == {
        "path": str(f),
        "sha256": hashlib.sha256(b"mflowy").hexdigest(),
        "size_bytes": 6,
    }


def test_file_hash_stable_fingerprint(tmp_path):
    """工具定位=变更检查：sha256 单算法，内容变则指纹变"""
    f = tmp_path / "data.bin"
    f.write_bytes(b"abc")
    h1 = file_hash(str(f))
    assert h1["sha256"] == hashlib.sha256(b"abc").hexdigest()
    f.write_bytes(b"abd")
    assert file_hash(str(f))["sha256"] != h1["sha256"]


def test_file_hash_streams_chunks(tmp_path):
    """超过分块边界（8MB）的文件走多块路径，size/哈希仍准确"""
    f = tmp_path / "big.bin"
    payload = b"\0" * (8 * 1024 * 1024 + 1)
    f.write_bytes(payload)
    result = file_hash(str(f))
    assert result["size_bytes"] == len(payload)
    assert result["sha256"] == hashlib.sha256(payload).hexdigest()


def test_file_hash_missing_file_raises():
    """错误契约：路径错误抛异常（runner 错误通道：``Error: {e}`` + 退出码 1），不返错误字符串（validate 例外——校验失败是其领域结果，返回 valid=False）"""
    import pytest

    with pytest.raises(FileNotFoundError, match="文件不存在"):
        file_hash("/no/such/file.csv")


def test_file_hash_directory_raises(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="路径不是文件"):
        file_hash(str(tmp_path))


def test_list_nodes_groups():
    data = list_nodes()
    steps = {item["namespace"] for item in data}
    assert "model" in steps and "load" in steps
    model = next(i for i in data if i["namespace"] == "model")
    # 节点条目结构化 {name=node_key, upstream}——边消费扁平展开为 via 标注（#59）
    xgb = next(e for e in model["nodes"] if e["name"] == "model__XGB")
    assert xgb["upstream"][0]["name"] == "x_y"
    assert xgb["upstream"][0]["via"] == "train_split"


def test_list_nodes_filter_by_namespace():
    data = list_nodes(namespace="model")
    assert [i["namespace"] for i in data] == ["model"]


def test_list_nodes_invalid_namespace_lists_valid_options():
    with pytest.raises(ModuleNotFoundError, match="nope"):
        list_nodes(namespace="nope")


def test_get_node_info_happy_path():
    info = get_node_info("model", "XGB")
    assert info["key"] == "model__XGB"  # node_key：装饰器声明身份（`__` 连接符）
    assert "XGBoost" in info["description"]  # doc 首行
    schema = info["parameters_schema"]
    props = schema["properties"]
    assert "n_estimators" in props and "scoring" in props
    # 注入参数（裸类型）不在用户可配 schema 中
    assert "task" not in props and "dataset_loader" not in props
    n_trials = props["n_trials"]
    assert n_trials["type"] == "integer"
    assert n_trials["default"] == 100
    assert "优化试验次数" in n_trials["description"]  # 旧式字符串 Annotated 桥接为 description
    # 搜索空间默认实例编码为结构化 JSON（dataclass→对象 / list 子类→数组）
    assert props["max_depth"]["default"] == {"start": 3, "end": 10, "step": 1}


def test_get_node_info_required_param_in_schema():
    """必填参数进 required 数组（JSON Schema 标准表达）"""
    info = get_node_info("load", "csv")
    schema = info["parameters_schema"]
    assert "source" in schema["required"]
    assert "default" not in schema["properties"]["source"]


def test_get_node_info_unknown_module():
    """词表 miss（节点名打错）透传 CatalogMiss + Available，不进「不可用」分支。"""
    from mflowy.driver.discover import CatalogMiss

    with pytest.raises(CatalogMiss, match="Available"):
        get_node_info("model", "NoSuchModule")


def test_list_nodes_annotates_builtin_requires():
    """extras 标注（#216 裁定/#217）：model 域四顶层目录全标 local——标注 = 节点不可用时
    该装的 extra，与可用性并列下发；全栈环境（[local] 在位）条目照常内省且全可用"""
    entries = list_nodes(namespace="model")
    requires = entries[0]["requires"]
    assert requires.get("XGB") == "local"  # CPU 建模栈随 [local] extra
    assert requires.get("MLP") == "local"  # torch 真合并进 [local]（不再单独标 deep）
    # 标注≠降级事实：全栈环境 bindings 照常内省，条目 available=true、不带 reason
    xgb = next(e for e in entries[0]["nodes"] if e["name"] == "model__XGB")
    assert isinstance(xgb["upstream"], list)
    # plot 顶层目录同标 local（shap/sklearn 依赖面）——逐键钉死
    plot = list_nodes(namespace="plot")
    assert plot[0].get("requires", {}).get("confusion_matrix") == "local", plot[0].get("requires")


class _CatalogStandIn:
    """adapter 缝位替身（红线 7：只打 ``_DEFAULT_CATALOG``）：只改节点解析，其余委托真目录。"""

    def __init__(self, real, node):
        self._real, self._node = real, node

    def node(self, key: str):
        return self._node(key)

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_list_nodes_entries_carry_availability():
    """#261：条目恒带 available；reason 仅不可用时在场（全栈环境全可用）。"""
    for group in list_nodes():
        for entry in group["nodes"]:
            assert entry["available"] is True
            assert "reason" not in entry


def test_list_nodes_marks_unavailable_entry(monkeypatch):
    """#261：不可用条目保留 bindings（YAML 索引不丢）、带原生原因；可用条目不带 reason。"""
    from types import SimpleNamespace
    from typing import cast

    import mflowy.driver.discover as discover_mod
    from mflowy.driver.discover import Resolved
    from mflowy.driver.node import Node
    from mflowy.driver.reflect import upstream_params

    def _ok(payload, **_):
        """可用。"""

    def _thunky(payload, **_):
        """缺重栈。"""

    class _Two:
        def list_all(self):
            return {"load": ["ok", "thunky"]}

        def node(self, key):
            fn, reason = (_thunky, "No module named 'spark'") if "thunky" in key else (_ok, None)
            return Resolved(cast("Node", SimpleNamespace(fn=fn, upstreams_schema=upstream_params(fn))), reason)

        def find_edge(self, name):
            return None

        def entry(self, key):
            return None

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _Two())
    (load,) = list_nodes(namespace="load")
    ok, thunky = load["nodes"]
    assert ok["available"] is True and "reason" not in ok
    assert ok["upstream"][0]["name"] == "payload"
    assert thunky == {**ok, "name": "load__thunky", "available": False, "reason": "No module named 'spark'"}


def test_get_node_info_exposes_extra_for_available_nodes(monkeypatch):
    """#272：可用节点把 extra 作为普通字典下发；没声明 extra 的节点不带该键；不可用节点不带。"""

    import mflowy.driver.discover as discover_mod
    from mflowy.driver.discover import Resolved
    from mflowy.driver.node import NODE_REGISTRY, node

    @node(namespace="load", extra={"design_hint": {"k": "v"}})
    def _app_extra(payload, **_):
        """带附带说明的节点。"""

    @node(namespace="load")
    def _app_plain(payload, **_):
        """没有附带说明的节点。"""

    real = discover_mod._DEFAULT_CATALOG
    missing = ModuleNotFoundError("No module named 'spark'", name="spark")
    nodes = {k: NODE_REGISTRY[k] for k in ("load___app_extra", "load___app_plain")}  # 条目，不是函数
    monkeypatch.setattr(
        discover_mod,
        "_DEFAULT_CATALOG",
        _CatalogStandIn(
            real, lambda key: Resolved(nodes[key], missing if key.endswith("_extra") and flag[0] else None)
        ),
    )
    flag = [False]
    assert get_node_info("load", "_app_extra")["extra"] == {"design_hint": {"k": "v"}}
    assert "extra" not in get_node_info("load", "_app_plain")
    flag[0] = True
    assert "extra" not in get_node_info("load", "_app_extra")


_XGB_DESIGN_HINT = {"design_hint": {"cat_support": "native", "scaling_need": False, "min_samples": 30}}


def test_get_node_info_delivers_method_design_hint_across_availability_states(monkeypatch):
    """#272：方法节点的 design_hint 经 extra 下发（真节点、真可用性回调，不经替身）——
    全栈 + local：可用节点带 extra；未声明附带说明的节点（loader）不带该键；
    瘦装 + local：不可用形状、不带 extra；执行模式非 local：缺库也可用，extra 照常下发。"""
    from typing import cast

    import mflowy.model.job_provider as jp
    from mflowy.model import extras
    from mflowy.model.job_provider.protocol import JobProvider

    monkeypatch.setenv("MFLOWY_JOB_PROVIDER", "local")
    jp.set_job_provider(None)
    full = get_node_info("model", "XGB")
    assert full["available"] is True and full["extra"] == _XGB_DESIGN_HINT
    assert "extra" not in get_node_info("model", "loader")

    real_find_spec = extras._find_spec
    monkeypatch.setattr(extras, "_find_spec", lambda name: None if name == "xgboost" else real_find_spec(name))
    try:
        thin = get_node_info("model", "XGB")  # 瘦装 + local：缺库不可用
        assert thin["available"] is False and "extra" not in thin
        assert thin["reason"] == "No module named 'xgboost'"
        jp.set_job_provider(cast("JobProvider", object()))  # 非 local：缺库不构成不可用
        remote = get_node_info("model", "XGB")
        assert remote["available"] is True and remote["extra"] == _XGB_DESIGN_HINT
    finally:
        jp.set_job_provider(None)


def test_vocabulary_queries_survive_undecidable_execution_mode(tmp_path, monkeypatch):
    """#261 × #268：settings.json 在盘但读不了 → 执行模式判不了。词表查询照常出全（查询退出码 0
    的契约面）——带可用性回调的节点 available=false、原因原生带路径；不读执行模式的节点照常可用。"""
    import mflowy.model.job_provider as jp
    from mflowy.utils.settings import settings_path

    home = tmp_path / "home"
    (home / ".mflowy").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("MFLOWY_JOB_PROVIDER", raising=False)
    settings_path().write_text("{bad json", encoding="utf-8")
    jp.set_job_provider(None)
    try:
        entries = {e["name"]: e for group in list_nodes() for e in group["nodes"]}
        info = get_node_info("model", "XGB")
    finally:
        jp.set_job_provider(None)
    assert entries["model__XGB"]["available"] is False and str(settings_path()) in entries["model__XGB"]["reason"]
    assert entries["model__RF"] == {**entries["model__RF"], "available": True} and "reason" not in entries["model__RF"]
    assert "clean__drop_duplicate" in entries  # 与执行模式无关的域照常列出
    assert info["available"] is False and str(settings_path()) in info["reason"] and "parameters_schema" not in info


def test_get_node_info_available_carries_flag_and_no_reason():
    """#261：可用节点的查询结果带 available=true，不带 reason。"""
    info = get_node_info("model", "XGB")
    assert info["available"] is True
    assert "reason" not in info
    assert "n_estimators" in info["parameters_schema"]["properties"]


def test_get_node_info_propagates_callback_raised_import_error(monkeypatch):
    """#261 裁定 2：可用性回调自身抛出的异常原样上抛——不被「import 失败 → 不可用形状」的分支
    冒充成节点不可用。

    替身 = 用公开装饰器声明的、回调有缺陷的节点，经 adapter 缝位（``_DEFAULT_CATALOG``）接入：
    节点解析全部委托真目录（暖命中 + 解析点打来源标记，与生产同路）；条目元数据对它回真 XGB
    的 entry point——带 requires 标注，正是会走该降级分支的情形（无标注的导入失败本就维持原报错）。"""
    import mflowy.driver.discover as discover_mod
    from mflowy.driver.node import node

    boom = ModuleNotFoundError("No module named 'inside_callback'", name="inside_callback")

    def _raise():
        raise boom

    @node(namespace="model", available_callback=_raise)
    def _app_callback_defect(payload, **_):
        """回调有缺陷的节点替身。"""

    real = discover_mod._DEFAULT_CATALOG

    class _DefectiveWithRequires(_CatalogStandIn):
        def entry(self, key):
            return real.entry("model__XGB") if key == "model___app_callback_defect" else real.entry(key)

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _DefectiveWithRequires(real, lambda key: real.node(key)))
    monkeypatch.setenv("MFLOWY_JOB_PROVIDER", "local")  # 不读真实 settings.json
    with pytest.raises(ModuleNotFoundError) as ei:
        get_node_info("model", "_app_callback_defect")
    assert ei.value is boom


def test_get_node_info_unavailable_hides_schema(monkeypatch):
    """#261：读得到但当前环境跑不了——只回身份、available=false 与原生原因，不出 schema。"""
    import mflowy.driver.discover as discover_mod
    from mflowy.driver.discover import Resolved

    real = discover_mod._DEFAULT_CATALOG
    entry = real.node("model__XGB").node  # 真条目（先经真目录解析，再替换缝位）
    missing = ModuleNotFoundError("No module named 'xgboost'", name="xgboost")
    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _CatalogStandIn(real, lambda key: Resolved(entry, missing)))
    assert get_node_info("model", "XGB") == {
        "key": "model__XGB",
        "namespace": "model",
        "node_name": "XGB",
        "available": False,
        "reason": "No module named 'xgboost'",
        "requires": "local",
    }


def test_get_node_info_import_failure_unavailable_native_reason(monkeypatch):
    """装了但导不进（import 失败）→ 同一不可用形状：原因原生透传，不拼装安装句；requires 照旧标注。"""
    import mflowy.driver.discover as discover_mod

    def _missing_dep(key: str):
        raise ModuleNotFoundError("No module named 'sklearn'", name="sklearn")

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _CatalogStandIn(discover_mod._DEFAULT_CATALOG, _missing_dep))
    assert get_node_info("model", "MLP") == {
        "key": "model__MLP",
        "namespace": "model",
        "node_name": "MLP",
        "available": False,
        "reason": "No module named 'sklearn'",
        "requires": "local",
    }


def test_get_node_info_unrelated_import_failure_stays_loud(monkeypatch):
    """与 extra 无关的导入失败（无 requires 标注）维持原报错——不冒充「不可用」。"""
    import mflowy.driver.discover as discover_mod

    def _broken(key: str):
        raise ImportError("插件自身坏了")

    monkeypatch.setattr(discover_mod, "_DEFAULT_CATALOG", _CatalogStandIn(discover_mod._DEFAULT_CATALOG, _broken))
    with pytest.raises(ImportError, match="插件自身坏了"):
        get_node_info("load", "csv")
