"""全局配置根 ``~/.mflowy/settings.json`` —— 键值面的单源读写件。

消费方（#243）：遥测同意键 ``telemetry``（app 层）、执行模式键 ``job_provider``
（model 域解析序 env > settings > local）；``env`` 键 = 环境变量绑定配置的命名空间
（键名对齐环境变量名，如 ``MFLOWY_PLOT_FONT_GROUP``，#256——解析序 env 变量 >
settings > 缺省）。写操作保留无关键、tmp+rename 原子落盘
（红线 3）；读操作对缺文件按未配置处理（返回 None）、对**坏文件**（在盘但不可读/
坏 JSON/非对象）记 stderr warning 后同样按未配置——静默丢弃显式化（红线 1 折衷：
读失败不炸调用方，但绝不无声）。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .file import write_text_atomic
from .path import mflowy_home
from .wraps import synchronized

logger = logging.getLogger(__name__)


def settings_path() -> Path:
    """配置根路径（测试经 HOME 隔离；不做 cache——path 求值廉价且免去缓存清理面）。"""
    return mflowy_home() / "settings.json"


def read_settings() -> dict:
    """读整个配置对象；缺文件/坏 JSON/非对象 → 空 dict（坏文件记 warning，调用方按键取值）。"""
    path = settings_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("settings.json 在盘但不可读（%s）——按未配置处理：%s", exc, path)
        return {}
    if not isinstance(data, dict):
        logger.warning("settings.json 顶层不是对象——按未配置处理：%s", path)
        return {}
    return data


def read_key(key: str):
    """取单键；缺省 None（三态语义由调用方解释：None=未配置）。"""
    return read_settings().get(key, None)


@synchronized()
def write_key(key: str, value) -> None:
    """写单键：保留无关配置键，经原子写引擎落盘（唯一 tmp 名、失败清理、0600）。"""
    path = settings_path()
    data = read_settings()
    data[key] = value
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n", mode=0o600)
