"""``_neural_network`` 枚举再导出契约（#270）。

MLP 超参词表 ``ACTIVATION`` / ``OPTIMIZER`` 的真源是 ``model/types``（``mlp`` 节点模块
顶层 import 词表；词表住 torch 实现件则瘦装下节点模块在装饰之前就 ImportError）。
``_neural_network`` 原地再导出：pickle 按模块路径引用枚举类，#270 之前落盘的产物
（mlflow model / joblib）仍按原路径解析——再导出保住旧产物可加载。
"""

import pickle

import mflowy.model.model._neural_network as neural_network
import mflowy.model.model.types as model_types

# #270 之前枚举的居住地（旧产物的 pickle 路径锚）
_LEGACY_MODULE = "mflowy.model.model._neural_network"


def test_enums_reexported_are_the_same_objects():
    """再导出 = 同对象（非副本）：跨路径的 isinstance / 映射键 / 相等比较不分裂。"""
    assert neural_network.ACTIVATION is model_types.ACTIVATION
    assert neural_network.OPTIMIZER is model_types.OPTIMIZER


def test_legacy_pickle_resolves_enums_by_previous_module_path():
    """旧产物按原模块路径引用枚举：真 pickle 流（proto 0 的 GLOBAL 两行是明文模块路径）
    仅替换模块名即得旧产物形态，反序列化取回同一成员。"""
    for enum_cls in (model_types.ACTIVATION, model_types.OPTIMIZER):
        for member in enum_cls:
            raw = pickle.dumps(member, protocol=0)
            legacy = raw.replace(model_types.__name__.encode(), _LEGACY_MODULE.encode())
            # 替换命中：流确按真源模块路径引用（未命中 = 旧产物形态没造出来，断言空过）
            assert legacy != raw and _LEGACY_MODULE.encode() in legacy, raw
            assert pickle.loads(legacy) is member
