"""全局配置根 ``~/.mflowy/settings.json`` —— 键值面的单源读写件。

消费方（#243）：遥测同意键 ``telemetry``（app 层）、执行模式键 ``job_provider``
（model 域解析序 env > settings > local）；``env`` 键 = 环境变量绑定配置的命名空间
（键名对齐环境变量名，如 ``MFLOWY_PLOT_FONT_GROUP``，#256——解析序 env 变量 >
settings > 缺省）。

读：零缓存、每调用现读（外部改了文件，下一次读即见新值）。文件**缺失** = 未配置
（返回空 dict / None，走各消费方的缺省）；文件**在盘但不可用**（坏 JSON / 顶层非
对象 / 非 UTF-8 / 无权限读）抛 ``CorruptSettingsError``——同目录的凭据文件一直是
这个做法；静默当作未配置，会让遥测同意回到默认开启、执行模式悄悄落回 local
（#268）。值的类型校验留在各消费方。

写：跨进程文件锁内「读整文件 → 改一键 → 整体替换」，保留无关配置键，经原子写
引擎落盘（红线 3）；坏文件上拒绝写入，否则会把原内容清空。
"""

from __future__ import annotations

import json
from pathlib import Path

from .file import write_text_atomic
from .path import mflowy_home
from .wraps import filesynchronized


class CorruptSettingsError(RuntimeError):
    """settings.json 在盘但不可用（坏 JSON / 顶层非对象 / 非 UTF-8 / 无权限读）。

    与「文件缺失 = 未配置」分开：缺失走缺省，损坏说明有人改坏过。修好或删掉
    该文件即可恢复。
    """


def settings_path() -> Path:
    """配置根路径（测试经 HOME 隔离；不做 cache——path 求值廉价且免去缓存清理面）。"""
    return mflowy_home() / "settings.json"


def read_settings() -> dict:
    """读整个配置对象：文件缺失 → 空 dict；在盘但不可用 → ``CorruptSettingsError``（带路径）。"""
    path = settings_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:  # ValueError 含 JSONDecodeError 与 UnicodeDecodeError
        raise CorruptSettingsError(f"settings.json 在盘但读不了（{exc}）：{path}——请修好或删除该文件") from exc
    if not isinstance(data, dict):
        # 只摘开头：顶层写错时可能是整份数组/长串，整个嵌进报错会把 stderr 淹掉
        dumped = json.dumps(data, ensure_ascii=False)
        shown = dumped if len(dumped) <= 120 else dumped[:120] + "…"
        raise CorruptSettingsError(f"settings.json 顶层不是对象（实际是 {shown}）：{path}——请修好或删除该文件")
    return data


def read_key(key: str):
    """取单键；缺省 None（三态语义由调用方解释：None=未配置）。"""
    return read_settings().get(key, None)


@filesynchronized(file=lambda: settings_path())  # 按名现查：测试替换 settings_path 时，锁跟着目标走
def write_key(key: str, value) -> None:
    """写单键：跨进程文件锁内「读整文件 → 改一键 → 整体替换」，保留无关配置键。

    落盘权限 0600（#268 之前跟随 umask）：里面有遥测同意与执行模式，属用户私有状态，
    与同目录的凭据文件同款。
    锁文件 ``settings.json.lock`` 与目标同目录；锁目标每次调用经 ``settings_path()``
    现求值，测试替换这个路径函数就能把目标和锁一起隔离。坏文件上抛
    ``CorruptSettingsError``、不落盘。
    """
    path = settings_path()
    data = read_settings()
    data[key] = value
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n", mode=0o600)
