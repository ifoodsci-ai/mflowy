"""``ShapExplanation`` 结构契约（#270）：shap 族节点注解面的单源。

shap 族节点的注解须**装饰期可解析**（``@node`` 反射核用 ``typing.get_type_hints`` 求值），
又不能把重栈牵进瘦装的 import 链——生产方与消费方共用 ``shap/contract`` 里的
``@runtime_checkable`` Protocol：编译期类型门两侧是同一对象，运行期门（``validate_call``
的 is-instance）只看成员在场。
"""

from types import SimpleNamespace

import numpy as np
import pytest
import shap
from mflowy.model.plot.model_interpretability.shap.contract import ShapExplanation


def _explanation(shape: tuple[int, ...]) -> shap.Explanation:
    """族内真产物形态：``shap__explanation`` / ``shap__load`` 都这样构造（2D 单输出 / 3D 逐类）。"""
    return shap.Explanation(values=np.zeros(shape), data=np.zeros(shape[:2]), feature_names=["f0", "f1", "f2"])


@pytest.mark.parametrize("shape", [(4, 3), (4, 3, 2)], ids=["2d", "3d"])
def test_real_explanation_satisfies_contract(shape):
    """真 ``shap.Explanation`` 满足契约：成员面与 shap 的属性名对得上，运行期门放行族内产物。"""
    assert isinstance(_explanation(shape), ShapExplanation)


def test_every_declared_member_is_required():
    """声明成员逐个必需：缺任一成员的对象不满足契约（运行期门不空放）。"""
    members = tuple(ShapExplanation.__annotations__)
    for missing in members:
        duck = SimpleNamespace(**{name: None for name in members if name != missing})
        assert not isinstance(duck, ShapExplanation), missing
