"""平铺叙事的编译期契约（#59）：YAML=有序列表，边=签名对节点表解析。

- 拓扑序强制：前向引用 fail-loud
- 双索引寻址：组名（ns）优先、node_key 兜底；多实例 collect 保序 / single 取最后
- 必选边零命中 = 编译失败；可选边零命中 = 省略注入（签名默认值生效）
- M1 撞名 / 类型不兼容 / 词表 miss 在编译期 fail-loud
- disabled = 血缘闭包剪枝；structural_rules 看 nexts（无消费者即剪）
- prevs/nexts = 数据血缘（无参数匹配的相邻节点互不依赖）
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import pytest
from mflowy.driver.builder import Builder
from mflowy.driver.node import NodeUnavailable, node
from pydantic import Field


def _yaml(tmp_path, name: str, *nodes: str) -> Path:
    p = tmp_path / "dag.yaml"
    p.write_text("\n".join([f"name: {name}", "description: 测试", "flow:", *nodes]) + "\n", encoding="utf-8")
    return p


def _node(name: str, ns: str, node: str, params: str = "") -> str:
    key = f"{ns}__{node}" if ns else node
    s = f"- {key}:\n    name: {name}"
    if params:
        s += f"\n    params:\n{params}"
    return s


# ---------- 平铺与血缘边 ----------


class TestFlatCompile:
    def test_no_param_match_no_dependency(self, fake_plugins, tmp_path):
        """相邻节点无参数匹配 → 互不依赖（叙事序只是编译序，不产生边）。"""

        @node()
        def alpha() -> int:
            return 1

        @node()
        def beta() -> int:
            return 2

        fake_plugins.setdefault("load", {})["alpha"] = alpha
        fake_plugins.setdefault("load", {})["beta"] = beta
        dag = Builder(_yaml(tmp_path, "平铺无依赖", _node("a", "load", "alpha"), _node("b", "load", "beta"))).build()
        ctxs = {c.conf.name: c for c in dag.nodes}
        assert ctxs["a"].prevs == ()
        assert ctxs["b"].prevs == ()

    def test_param_match_wires_lineage(self, fake_plugins, tmp_path):
        """参数名命中组名 → 血缘边（prevs/nexts 双向）。"""

        @node()
        def alpha() -> int:
            return 1

        @node()
        def beta(load: int) -> int:
            return load

        fake_plugins.setdefault("load", {})["alpha"] = alpha
        fake_plugins.setdefault("statistic", {})["beta"] = beta
        dag = Builder(_yaml(tmp_path, "血缘", _node("a", "load", "alpha"), _node("b", "statistic", "beta"))).build()
        ctxs = {c.conf.name: c for c in dag.nodes}
        assert ctxs["b"].prevs == (ctxs["a"],)
        assert ctxs["a"].nexts == (ctxs["b"],)

    def test_node_key_addressing(self, fake_plugins, tmp_path):
        """node_key 精确整相寻址：多实例组内点名。"""

        @node()
        def alpha() -> int:
            return 1

        @node()
        def omega() -> int:
            return 9

        @node()
        def beta(load__omega: int) -> int:
            return load__omega

        fake_plugins.setdefault("load", {})["alpha"] = alpha
        fake_plugins.setdefault("load", {})["omega"] = omega
        fake_plugins.setdefault("statistic", {})["beta"] = beta
        dag = Builder(
            _yaml(
                tmp_path,
                "整相寻址",
                _node("a", "load", "alpha"),
                _node("o", "load", "omega"),
                _node("b", "statistic", "beta"),
            )
        ).build()
        ctxs = {c.conf.name: c for c in dag.nodes}
        assert ctxs["b"].prevs == (ctxs["o"],)

    def test_forward_reference_fails_loud(self, fake_plugins, tmp_path):
        """拓扑序强制：参数引用尚未编译的后续节点 → 编译期 fail-loud。"""

        @node()
        def late() -> int:
            return 1

        @node()
        def early(load: int) -> int:
            return load

        fake_plugins.setdefault("statistic", {})["early"] = early
        fake_plugins.setdefault("load", {})["late"] = late
        with pytest.raises(ValueError, match="load"):
            Builder(_yaml(tmp_path, "前向引用", _node("e", "statistic", "early"), _node("l", "load", "late"))).build()

    def test_required_unmatched_fails_loud(self, fake_plugins, tmp_path):
        """必选参数边零命中 → 编译失败（带参数名）。"""

        @node()
        def beta(target: int) -> int:
            return target

        fake_plugins.setdefault("statistic", {})["beta"] = beta
        with pytest.raises(ValueError, match="target"):
            Builder(_yaml(tmp_path, "不可达", _node("b", "statistic", "beta"))).build()

    def test_catalog_miss_fails_loud_with_available(self, fake_plugins, tmp_path):
        """词表 miss → CatalogMiss 带 Available 候选清单。"""

        @node()
        def beta() -> int:
            return 1

        fake_plugins.setdefault("statistic", {})["beta"] = beta
        from mflowy.driver.discover import CatalogMiss

        with pytest.raises(CatalogMiss, match="beta"):
            Builder(_yaml(tmp_path, "词表miss", "- statistic__nope:\n    name: b")).build()

    def test_params_collide_with_param_edge(self, fake_plugins, tmp_path):
        """M1：YAML params 撞参数边名 → 编译期 ValueError（单源判定）。"""

        @node()
        def alpha() -> int:
            return 1

        @node()
        def beta(load: int) -> int:
            return load

        fake_plugins.setdefault("load", {})["alpha"] = alpha
        fake_plugins.setdefault("statistic", {})["beta"] = beta
        with pytest.raises(ValueError, match="撞参数边名"):
            Builder(
                _yaml(
                    tmp_path,
                    "撞名",
                    _node("a", "load", "alpha"),
                    _node("b", "statistic", "beta", "      load: 5"),
                )
            ).build()

    def test_hint_incompatible_fails_loud(self, fake_plugins, tmp_path):
        """声明期类型不兼容 → 编译期 ValueError（verify_output_hint）。"""

        @node()
        def alpha() -> str:
            return "s"

        @node()
        def beta(load: int) -> int:
            return load

        fake_plugins.setdefault("load", {})["alpha"] = alpha
        fake_plugins.setdefault("statistic", {})["beta"] = beta
        with pytest.raises(ValueError, match="类型不一致"):
            Builder(_yaml(tmp_path, "类型门", _node("a", "load", "alpha"), _node("b", "statistic", "beta"))).build()


class TestArity:
    def test_single_takes_last_instance(self, fake_plugins, tmp_path):
        """单值形态：同名多实例取最后声明（最近者胜）。"""

        @node()
        def v1() -> int:
            return 1

        @node()
        def v2() -> int:
            return 2

        @node()
        def beta(load: int) -> int:
            return load

        fake_plugins.setdefault("load", {})["v1"] = v1
        fake_plugins.setdefault("load", {})["v2"] = v2
        fake_plugins.setdefault("statistic", {})["beta"] = beta
        dag = Builder(
            _yaml(
                tmp_path,
                "单值取最后",
                _node("a", "load", "v1"),
                _node("b", "load", "v2"),
                _node("c", "statistic", "beta"),
            )
        ).build()
        ctxs = {c.conf.name: c for c in dag.nodes}
        assert ctxs["c"].prevs == (ctxs["b"],)

    def test_collect_takes_all_in_order(self, fake_plugins, tmp_path):
        """收集形态：同名多实例全收，YAML 声明序。"""

        @node()
        def v1() -> int:
            return 1

        @node()
        def v2() -> int:
            return 2

        @node()
        def beta(load: Iterator[int]) -> list[int]:
            return list(load)

        fake_plugins.setdefault("load", {})["v1"] = v1
        fake_plugins.setdefault("load", {})["v2"] = v2
        fake_plugins.setdefault("statistic", {})["beta"] = beta
        dag = Builder(
            _yaml(
                tmp_path,
                "收集保序",
                _node("a", "load", "v1"),
                _node("b", "load", "v2"),
                _node("c", "statistic", "beta"),
            )
        ).build()
        ctxs = {c.conf.name: c for c in dag.nodes}
        assert ctxs["c"].prevs == (ctxs["a"], ctxs["b"])

    def test_optional_unmatched_omitted(self, fake_plugins, tmp_path):
        """可选边零命中 → 省略注入，签名默认值原生生效（运行期验证）。"""

        @node()
        def beta(missing: int = 7) -> int:
            return missing

        fake_plugins.setdefault("statistic", {})["beta"] = beta
        from mflowy.utils.mlflow import FakeTracking, use_tracking

        with use_tracking(FakeTracking()):
            dag = Builder(_yaml(tmp_path, "可选缺省", _node("b", "statistic", "beta"))).build()
            res = dag.run()
        assert res.status == "finished"
        assert res.runs[0].value == 7


class TestPruneAtCompile:
    def test_disabled_prunes_lineage_descendants(self, fake_plugins, tmp_path):
        """disabled = 编译期血缘闭包剪枝：本体与传递后代出局，非血缘保留。"""

        @node()
        def a() -> int:
            return 1

        @node()
        def b(load: int) -> int:
            return load

        @node()
        def c(statistic: int) -> int:
            return statistic  # 消费 statistic 组末位实例（= b）→ b→c 血缘

        @node()
        def independent() -> int:
            return 42

        fake_plugins.setdefault("load", {})["a"] = a
        fake_plugins.setdefault("statistic", {})["b"] = b
        fake_plugins.setdefault("statistic", {})["c"] = c
        fake_plugins.setdefault("plot", {})["p"] = independent
        dag = Builder(
            _yaml(
                tmp_path,
                "禁用闭包",
                _node("a", "load", "a"),
                _node("b", "statistic", "b") + "\n    disabled: true",
                _node("c", "statistic", "c"),
                _node("p", "plot", "p"),
            )
        ).build()
        names = {c.conf.name for c in dag.nodes}
        # b 禁用 → 其血缘后代 c 一并出局；无血缘的 a、p 保留
        assert names == {"a", "p"}

    def test_optional_consumer_of_disabled_survives(self, fake_plugins, tmp_path, fake_tracking):
        """b(disabled) | a → d 且 d 对 b 可选：d 存活并落回签名默认值（"disabled=图中不存在"）。

        回归锚点：闭包曾无差别穿透可选依赖把 d 误杀。
        """

        @node()
        def a(**kw) -> int:
            return 1

        @node()
        def b(load: int) -> int:
            return load * 10

        @node()
        def d(load: int, statistic: int | None = 5, **_) -> int | None:
            return statistic  # 可选 statistic 组末位 = disabled 的 b

        fake_plugins.setdefault("load", {})["a"] = a
        fake_plugins.setdefault("statistic", {})["b"] = b
        fake_plugins.setdefault("model", {})["d"] = d
        dag = Builder(
            _yaml(
                tmp_path,
                "可选依赖剥除",
                _node("a", "load", "a"),
                _node("b", "statistic", "b") + "\n    disabled: true",
                _node("d", "model", "d"),
            )
        ).build()
        names = {c.conf.name for c in dag.nodes}
        assert names == {"a", "d"}  # d 不随可选上游出局
        ctxs = {c.conf.name: c for c in dag.nodes}
        assert ctxs["d"].prevs == (ctxs["a"],)  # b 从血缘接线剥除
        flow = dag.run()
        assert flow.status == "finished"
        assert flow.runs[-1].value == 5  # MISSING 省略注入 → 签名默认值

    def test_collect_partial_survives(self, fake_plugins, tmp_path, fake_tracking):
        """收集形态部分出局：幸存成员继续供数（collect 语义 = 收现存者）。"""

        @node()
        def v1(**kw) -> int:
            return 1

        @node()
        def v2(**kw) -> int:
            return 2

        @node()
        def d(load: Iterator[int], **_) -> list[int]:
            return list(load)

        fake_plugins.setdefault("load", {})["v1"] = v1
        fake_plugins.setdefault("load", {})["v2"] = v2
        fake_plugins.setdefault("evaluate", {})["d"] = d
        dag = Builder(
            _yaml(
                tmp_path,
                "collect 部分存活",
                _node("a1", "load", "v1"),
                _node("a2", "load", "v2") + "\n    disabled: true",
                _node("d", "evaluate", "d"),
            )
        ).build()
        assert [c.conf.name for c in dag.nodes] == ["a1", "d"]
        flow = dag.run()
        assert flow.runs[-1].value == [1]  # 只收幸存成员

    def test_structural_rule_prunes_consumerless(self, fake_plugins, tmp_path):
        """structural_rules 看 nexts：无消费者即剪（平铺图上的规则形态，新签名）。"""

        @node()
        def fe() -> int:
            return 1

        @node()
        def consumer(x_transformer: int) -> int:
            return x_transformer

        fake_plugins.setdefault("x_transformer", {})["fe"] = fe
        fake_plugins.setdefault("model", {})["consumer"] = consumer

        def no_consumer(ctx):
            if ctx.conf.namespace != "x_transformer":
                return ctx
            return None if not ctx.nexts else ctx

        dag = Builder(
            _yaml(tmp_path, "规则剪枝", _node("fe", "x_transformer", "fe")), structural_rules=(no_consumer,)
        ).build()
        assert [c.conf.name for c in dag.nodes] == []

        dag2 = Builder(
            _yaml(tmp_path, "有消费者不剪", _node("fe", "x_transformer", "fe"), _node("m", "model", "consumer")),
            structural_rules=(no_consumer,),
        ).build()
        # consumer 参数名命中组名 → fe 有血缘消费者 → 不剪
        assert [c.conf.name for c in dag2.nodes] == ["fe", "m"]

    def test_builder_option_still_transforms(self, fake_plugins, tmp_path):
        """BuilderOption 变换相保留（声明序逐节点）。"""

        @node()
        def a() -> int:
            return 1

        fake_plugins.setdefault("load", {})["a"] = a

        def rename(conf):
            if conf.node_name == "a":
                conf.name = "改名"
            return conf

        dag = Builder(_yaml(tmp_path, "选项", _node("a", "load", "a")), rename).build()
        assert [c.conf.name for c in dag.nodes] == ["改名"]


class TestUnavailableAtCompile:
    """#261：引用不可用节点的 DAG 在编译期被拒（禁止执行）——收集全图不可用节点一次
    fail-loud，原因原样透传；disabled 优先（停用的节点豁免可用性检查）。"""

    def test_unavailable_node_refuses_compile_with_native_reason(self, fake_plugins, tmp_path):
        missing = ModuleNotFoundError("No module named 'spark'", name="spark")

        @node()
        def plain() -> int:
            return 1

        @node(available_callback=lambda: missing)
        def needs_spark() -> int:
            return 2

        fake_plugins.setdefault("load", {})["plain"] = plain
        fake_plugins.setdefault("load", {})["needs_spark"] = needs_spark
        with pytest.raises(NodeUnavailable) as ei:
            Builder(_yaml(tmp_path, "缺依赖", _node("p", "load", "plain"), _node("s", "load", "needs_spark"))).build()
        assert ei.value.unavailable == {"load__needs_spark": missing}
        assert "load__needs_spark" in str(ei.value) and "No module named 'spark'" in str(ei.value)

    def test_all_unavailable_nodes_collected_in_one_error(self, fake_plugins, tmp_path):
        """一次列全：两个不可用节点同报（agent 一轮改完，不逐个撞）。"""

        @node(available_callback=lambda: "缺 xgb")
        def u1() -> int:
            return 1

        @node(available_callback=lambda: "缺 lgbm")
        def u2() -> int:
            return 2

        fake_plugins.setdefault("load", {})["u1"] = u1
        fake_plugins.setdefault("load", {})["u2"] = u2
        with pytest.raises(NodeUnavailable) as ei:
            Builder(_yaml(tmp_path, "两个都缺", _node("a", "load", "u1"), _node("b", "load", "u2"))).build()
        assert ei.value.unavailable == {"load__u1": "缺 xgb", "load__u2": "缺 lgbm"}
        assert list(ei.value.unavailable) == ["load__u1", "load__u2"]  # 按声明序列全

    def test_empty_string_reason_still_refuses(self, fake_plugins, tmp_path):
        """只有 None 表示可用：空串原因同样不可用（不按真值判断）。"""

        @node(available_callback=lambda: "")
        def blank() -> int:
            return 1

        fake_plugins.setdefault("load", {})["blank"] = blank
        with pytest.raises(NodeUnavailable) as ei:
            Builder(_yaml(tmp_path, "空原因", _node("b", "load", "blank"))).build()
        assert ei.value.unavailable == {"load__blank": ""}

    def test_disabled_node_is_exempt_from_availability_check(self, fake_plugins, tmp_path):
        """disabled 优先于 available_callback：停用的不可用节点照常剪枝，不拦编译。"""

        @node()
        def plain() -> int:
            return 1

        @node(available_callback=lambda: "缺 spark")
        def needs_spark() -> int:
            return 2

        fake_plugins.setdefault("load", {})["plain"] = plain
        fake_plugins.setdefault("load", {})["needs_spark"] = needs_spark
        dag = Builder(
            _yaml(
                tmp_path,
                "停用豁免",
                _node("p", "load", "plain"),
                _node("s", "load", "needs_spark") + "\n    disabled: true",
            )
        ).build()
        assert [c.conf.name for c in dag.nodes] == ["p"]


def test_vocab_miss_carries_rename_hint(tmp_path):
    """#86：编译缝 fail-loud 文案带改名去向（沿词表 miss 文案契约先例）——旧键只拒绝，文案给现行键。"""
    from mflowy.driver.discover import CatalogMiss, discover

    if "shap__explanation" not in discover():
        pytest.skip("无插件安装（driver-only 环境），内置目录断言不适用")
    with pytest.raises(CatalogMiss, match="候选：'shap__explanation'"):
        Builder(_yaml(tmp_path, "历史键迁移", "- plot__shap_explanation:\n    name: 旧键")).build()


def test_run_echo_false_zero_stdout(fake_plugins, tmp_path, capsys):
    """#55 通道纪律逃生门：``DAG.run(echo=False)`` 零 stdout——回显属入口层，非 CLI 宿主（直接 import 的进程内调用）可关；默认开（CLI 观感不变）。"""

    @node()
    def alpha() -> int:
        return 1

    fake_plugins.setdefault("load", {})["alpha"] = alpha
    from mflowy.utils.mlflow import FakeTracking, use_tracking

    with use_tracking(FakeTracking()):
        dag = Builder(_yaml(tmp_path, "echo关", _node("a", "load", "alpha"))).build()
        res = dag.run(echo=False)
    assert res.status == "finished"
    assert capsys.readouterr().out == ""  # 纯净 stdout：业务数据只走捕获窗口

    with use_tracking(FakeTracking()):
        res2 = Builder(_yaml(tmp_path, "echo开", _node("a", "load", "alpha"))).build().run()
    assert res2.status == "finished"
    assert capsys.readouterr().out != ""  # 默认回显保持


# ---------- 编译期参数 schema 校验（#131）----------


class TestCompileParamsValidation:
    """Builder 编译期消费 Node.param_schema（装饰期一次派生，多处复用）：已知键子集
    对装饰期模型 validate——与运行期 validate_call 同源（lax 一致、未知键放过）。"""

    def test_bad_type_rejected_at_compile(self, fake_plugins, tmp_path):
        """已知键类型不符 → Builder.build() 即 raise（带字段路径），不等节点执行"""
        fake_plugins.setdefault("load", {})["p"] = _typed
        with pytest.raises(ValueError, match=r"\[load__p\].*ratio："):
            Builder(_yaml(tmp_path, "编译期拒", _node("p", "load", "p", params="      ratio: not-a-number"))).build()

    def test_constraint_violated_at_compile(self, fake_plugins, tmp_path):
        """Field 约束越界（ge=0）→ 编译期即拒"""
        fake_plugins.setdefault("load", {})["p"] = _typed
        with pytest.raises(ValueError, match="编译期校验失败"):
            Builder(_yaml(tmp_path, "约束拒", _node("p", "load", "p", params="      ratio: -1"))).build()

    def test_lax_scalar_coercion_passes(self, fake_plugins, tmp_path, fake_tracking):
        """YAML 标量 str→float lax 强转：编译期放行 = 运行期防线同语义（双层面一致）"""
        fake_plugins.setdefault("load", {})["p"] = _typed
        dag = Builder(_yaml(tmp_path, "lax 过", _node("p", "load", "p", params="      ratio: '0.5'"))).build()
        assert dag.run().status == "finished"

    def test_unknown_key_passes_at_compile(self, fake_plugins, tmp_path, fake_tracking):
        """未知键放过（**_ 兜底惯例——编译期不得比运行期严）"""
        fake_plugins.setdefault("load", {})["p"] = _typed
        dag = Builder(_yaml(tmp_path, "未知键过", _node("p", "load", "p", params="      mystery: 1"))).build()
        assert dag.run().status == "finished"


@node()
def _typed(payload=None, ratio: Annotated[float, Field(ge=0, description="采样比例")] = 1.0, **_):
    """编译期校验钉测件：Annotated 带约束 + 裸参数边 payload + **_ 兜底。"""
    return ratio
