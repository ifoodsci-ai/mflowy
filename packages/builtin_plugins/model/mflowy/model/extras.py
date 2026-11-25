"""模块可用性标注与回调工厂：模块路径 → 所属 extra；节点如何声明当前环境可用。

model 域四个顶层目录（model / cv / x_transformer / plot）全标 ``[local]``
（#216 裁定 Q6.1：本地建模重栈 CPU 六件 + torch 两件住 model 包唯一 extra，
``[deep]`` 真合并）。**目录全标**：标注 = 节点不可用时该装的 extra（#261 起与词表
条目的 ``available``/``reason`` 并列下发）；data 全栈硬依赖零标注。纯 Python 无第三方
依赖：运行期由 app 层零成本标注目录与 get_node_info——瘦装环境能看清装哪个 extra。

``check_model_runtime_available(*modules)`` 产出节点的可用性回调（#261）：可用 = 依赖
就绪，或执行模式不是 local。
"""

import importlib.util

from mflowy.driver.node import AvailableCallback, UnavailableReason


def _find_spec(module: str):
    """依赖探测（只查可发现性、不加载库）。模块级名字是测试替身的缝位：模拟缺库只换它，
    不动 stdlib ``importlib.util.find_spec`` 的全局。"""
    return importlib.util.find_spec(module)

# [local] extra 安装提示（#218 瘦装+local provider 永久降级路径）：tools 会话
# 降级 catch 与 session 计算动作的 ModuleNotFoundError 翻译共用——纯常量零依赖，
# 瘦装环境可 import。
LOCAL_INSTALL_HINT = (
    "本地建模重栈缺依赖——安装：pip install 'mflowy-model[local]'（聚合形态 mflowy[local]）；"
    "瘦装环境的计算动作请走 remote provider（switch_job_provider）"
)

_EXTRA_OF_DIR = {
    "model": "local",
    "cv": "local",
    "x_transformer": "local",
    "plot": "local",
}


def extra_of(module_path: str) -> str | None:
    """entry point value 的模块路径（如 ``mflowy.model.model.mlp:MLP``）→ 所属 extra；最长目录前缀匹配，非本包路径返 None。"""
    parts = module_path.split(":")[0].split(".")
    try:
        rest = parts[parts.index("mflowy") + 2 :]  # 去掉 mflowy.model 前缀
    except (ValueError, IndexError):
        return None
    for n in range(len(rest), 0, -1):
        if hit := _EXTRA_OF_DIR.get("/".join(rest[:n])):
            return hit
    return None


def check_model_runtime_available(*modules: str) -> AvailableCallback:
    """节点可用性回调工厂（#261）：可用 = 依赖就绪，或执行模式不是 local。

    判定 provider 优先：非 local（remote / 自定义 provider）即可用，不去探测依赖
    （计算在容器或远端完成）。local 下逐个 ``find_spec``——只查可发现性、不加载库；
    缺哪个返回哪个的**原生** ``ModuleNotFoundError``。provider 解析失败（坏 spec）
    同样作为原因返回：节点确实不可用。原因不包装，安装哪个 extra 由词表的 ``requires``
    标注说。

    用法：``@node(namespace="model", available_callback=check_model_runtime_available("xgboost"))``
    """

    def available() -> UnavailableReason | None:
        from .job_provider import get_job_provider
        from .job_provider.local import LocalJobProvider

        try:
            if not isinstance(get_job_provider(), LocalJobProvider):
                return None
        except ValueError as e:  # 坏 spec：格式错 / 模块不可导入 / 类不存在
            return e
        for module in modules:
            try:
                found = _find_spec(module)
            except ModuleNotFoundError as e:  # 点分名的父包缺失：find_spec 直接抛原生错误
                return e
            if found is None:
                return ModuleNotFoundError(f"No module named {module!r}", name=module)
        return None

    return available
