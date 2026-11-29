"""``ShapExplanation`` 结构契约（#270）：shap 族注解面的单源。

shap 族节点的注解须**装饰期可解析**（``@node`` 反射核用 ``typing.get_type_hints`` 求值），
又不能把重栈牵进瘦装的 import 链——生产方、消费方与契约函数共用 ``shap/contract`` 里的
``@runtime_checkable`` Protocol：编译期类型门两侧是同一对象，运行期门（``validate_call``
的 is-instance）只看成员在场。
"""

from types import SimpleNamespace

import numpy as np
import pytest
import shap
from mflowy.driver.discover import get_node
from mflowy.driver.reflect import verify_output_hint
from mflowy.model.plot.model_interpretability.shap.contract import ShapExplanation

_MEMBERS = ("values", "data", "feature_names")
_PRODUCERS = ("shap__explanation", "shap__load")
_CONSUMERS = ("plot__shap_summary", "plot__shap_dependence", "plot__sample_waterfall")


def _explanation(shape: tuple[int, ...]) -> shap.Explanation:
    """族内真产物形态：``shap__explanation`` / ``shap__load`` 都这样构造（2D 单输出 / 3D 逐类）。"""
    return shap.Explanation(values=np.zeros(shape), data=np.zeros(shape[:2]), feature_names=["f0", "f1", "f2"])


@pytest.mark.parametrize("shape", [(4, 3), (4, 3, 2)], ids=["2d", "3d"])
def test_real_explanation_satisfies_contract(shape):
    """真 ``shap.Explanation`` 满足契约：成员面与 shap 的属性名对得上，运行期门放行族内产物。"""
    assert isinstance(_explanation(shape), ShapExplanation)


def test_contract_members_are_exactly_three_each_required():
    """契约成员面 = 三件：只有这三件的对象即满足（结构类型，不要求是 shap 实例），缺任一件不满足。"""
    full = {name: object() for name in _MEMBERS}
    assert isinstance(SimpleNamespace(**full), ShapExplanation)
    for missing in _MEMBERS:
        duck = SimpleNamespace(**{name: value for name, value in full.items() if name != missing})
        assert not isinstance(duck, ShapExplanation), missing


@pytest.mark.parametrize("consumer", _CONSUMERS)
@pytest.mark.parametrize("producer", _PRODUCERS)
def test_producer_and_consumer_share_one_annotation(producer, consumer):
    """类型门两侧是同一对象：生产方返回注解 = 消费方 ``shap`` 边参数注解 = 契约 Protocol
    （任意生产方配任意消费方，编译期比对通过）。"""
    returns = get_node(producer).node.return_hint
    (edge, *rest) = [e.hint for e in get_node(consumer).node.upstreams_schema if e.name == "shap"]
    assert returns is ShapExplanation and edge is ShapExplanation and not rest, (producer, consumer)
    verify_output_hint(f"{consumer}.shap", edge, returns)  # 不兼容才抛


def test_third_party_concrete_annotation_is_refused_with_protocol_guidance():
    """#270 的 BREAKING 面：SHAP 链的声明类型是协议——第三方节点若仍注解具体类
    ``shap.Explanation``，接内置生产方即编译期类型不兼容；报错须指明协议这一侧。"""
    with pytest.raises(TypeError, match="不兼容") as rejected:
        verify_output_hint("third_party.shap", shap.Explanation, ShapExplanation)
    message = str(rejected.value)
    assert "ShapExplanation" in message and "协议" in message
