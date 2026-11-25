"""根 conftest 的契约钉入口：按路径显式加载根 ``conftest.py``。

契约钉用例（``tests/`` 下的 ``test_*``）要直接驱动根 conftest 的钩子与公共件。
裸名 ``import conftest`` 在多树收集下会被子树同名 conftest 影子（sys.path 按收集序
插入各测试目录——任何包测试子树新增 conftest.py 即触发，#92 取证），故一律按路径
加载；加载器只此一份。
"""

from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType


@cache
def root_conftest() -> ModuleType:
    """根 ``conftest.py`` 模块对象（路径由本文件位置推得——与被钉对象同根）。"""
    path = Path(__file__).resolve().parents[1] / "conftest.py"
    spec = spec_from_file_location("_root_conftest_for_contract_nails", path)
    assert spec is not None and spec.loader is not None  # 根 conftest.py 必可定位
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
