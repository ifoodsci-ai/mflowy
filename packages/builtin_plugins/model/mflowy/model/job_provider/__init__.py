"""JobProvider 工厂 — 执行模式解析（#243：受理单源 settings.json）。

解析序（镜像 route_task_dir 惯例）::

    env MFLOWY_JOB_PROVIDER 钉住（运维/容器最高优先，#158 镜像烧 ENV 即此面）
    > ~/.mflowy/settings.json 的 job_provider 键（switch_job_provider 写入面）
    > 缺省 "local"（[local] extra 本地建模栈环境下的直调模式）

"remote" = 内置平台受理；自定义形态为 "module:Class"（Class 为实现
JobProvider 协议的类）——模块经宿主进程 sys.path（PYTHONPATH）解析，
仅经 env 预配置、不收工具入参（agent 可控 import = 任意代码执行面）。
"""

from __future__ import annotations

import importlib
import os

from .protocol import JobProvider

ENV_PROVIDER = "MFLOWY_JOB_PROVIDER"
ENV_SOURCE = f"env {ENV_PROVIDER}"  # 报错文案里「值来自 env」的说法，与 settings 来源并列

_default_provider: JobProvider | None = None


def _spec_source() -> str:
    """当前生效的执行模式来自哪里——报错文案指向真正的出处，不写死 env 名（#268）。"""
    if os.environ.get(ENV_PROVIDER):
        return ENV_SOURCE
    from mflowy.utils.settings import settings_path

    return f"settings.json 的 job_provider 键（{settings_path()}）"


def _load_provider_class(spec: str, *, source: str) -> type:
    module_path, _, class_name = spec.rpartition(":")
    if not module_path or not class_name or module_path.endswith(".py"):
        raise ValueError(
            f"{source} 的格式错误: '{spec}'。正确格式: module:Class（如 my_pkg.job_provider:MyRemoteProvider）"
        )
    try:
        mod = importlib.import_module(module_path)
    except ImportError as e:
        raise ValueError(f"{source} 指向的模块不可导入: {module_path}（检查 PYTHONPATH 是否含其包根）") from e
    try:
        return getattr(mod, class_name)
    except AttributeError as e:
        raise ValueError(f"{source}: {module_path} 中不存在类 {class_name}") from e


def resolve_provider_spec() -> str:
    """执行模式解析序单源：env 钉住 > settings.json job_provider > "local"。

    settings 值须为非空字符串；``null`` 等同未配置。其余 fail-loud——原先静默落回
    local，会把本该远程受理的任务放到本地跑（#268）。
    """
    if env := os.environ.get(ENV_PROVIDER):
        return env
    from mflowy.utils.settings import read_key, settings_path

    spec = read_key("job_provider")
    if spec is None:
        return "local"
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(
            f"settings.json 的 job_provider 值须为非空字符串（候选：local / remote / module:Class），"
            f"收到 {spec!r}：{settings_path()}——请改成合法值或删除该键"
        )
    return spec.strip()


def get_job_provider() -> JobProvider:
    """取当前生效的 JobProvider（进程级单例：首次调用时解析一次）。"""
    global _default_provider
    if _default_provider is not None:
        return _default_provider

    spec = resolve_provider_spec()

    if spec == "local":
        from .local import LocalJobProvider

        _default_provider = LocalJobProvider()
    elif spec == "remote":
        # 内置远程形态（#153：MFLOWY_JOB_PROVIDER=remote 启用——RemoteJobProvider
        # 住 model 包 mflowy.model.job_provider.remote）
        from .remote import RemoteJobProvider

        _default_provider = RemoteJobProvider()
    else:
        _default_provider = _load_provider_class(spec, source=_spec_source())()

    assert _default_provider
    return _default_provider


def set_job_provider(provider: JobProvider | None) -> None:
    """替换进程级 provider 单例。只改内存，不写 settings.json。

    两个使用方：``switch_job_provider`` 写盘之后用它刷新本进程的执行模式；测试用它注入替身。
    """
    global _default_provider
    _default_provider = provider
