"""图表环境就绪 + 主题门面（data/model 两域 plot 子树共享）。

matplotlib 后端必须在 pyplot 首次导入前设定——本模块导入即触发
（``matplotlib.use("Agg")`` + ``sns.set_theme``），不依赖"子模块是否
import 门面"的隐式次序；两域 plot 包各自 re-export 本模块完成就绪。
（迁自 mflowy.data.plot.base 与 data/plot/__init__.py 就绪块）
"""

from __future__ import annotations

import logging
import os

import matplotlib

matplotlib.use("Agg")  # 强制非交互后端，无需 display

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .settings import read_settings, settings_path

logger = logging.getLogger(__name__)

# 字体常量
# 英文 Arial 风格 + 中文思源黑体
SANS_SERIF = ["Arimo", "Noto Sans CJK SC"]
# 英文 Times 风格 + 中文思源宋体
SERIF = ["Tinos", "Noto Serif CJK SC"]
FONT_GROUPS = {"arial_heiti": SANS_SERIF, "times_songti": SERIF}
DPI = 600

# 字体组全局设置的环境变量名（settings.json env 键下同名——键名对齐环境变量名）
ENV_PLOT_FONT_GROUP = "MFLOWY_PLOT_FONT_GROUP"


def apply_font_group() -> None:
    """字体组全局设置（matplotlib rcParams）单源应用点（#256）。

    解析序：环境变量 ``MFLOWY_PLOT_FONT_GROUP`` > ``~/.mflowy/settings.json``
    的 ``env`` 键（键名对齐环境变量名）> 缺省 arial_heiti。未知值 fail-loud
    （候选清单）——font_group 原为 log_plot 私有参数、未知值静默回退属
    红线 1 违例，随本设置退役为全局配置。``env`` 键不是对象同样 fail-loud（``null``
    也算）：按未配置处理会让用户写进 settings 的设置静默失效（#268）。
    """
    raw = os.environ.get(ENV_PLOT_FONT_GROUP)
    if raw is None:
        settings = read_settings()
        if "env" in settings:  # 键缺失 = 未配置；键在则必须是对象
            env_cfg = settings["env"]
            if not isinstance(env_cfg, dict):
                raise ValueError(
                    f"settings.json 的 env 键须为对象（键名对齐环境变量名，如 {ENV_PLOT_FONT_GROUP}），"
                    f"收到 {env_cfg!r}：{settings_path()}——请改成对象或删除该键"
                )
            raw = env_cfg.get(ENV_PLOT_FONT_GROUP)
    fonts = SANS_SERIF if raw is None else FONT_GROUPS.get(raw)
    if fonts is None:
        raise ValueError(
            f"未知字体组 {raw!r}——候选 {sorted(FONT_GROUPS)}（环境变量 {ENV_PLOT_FONT_GROUP} 或 settings.json env 键）"
        )
    plt.rcParams["font.family"] = fonts


# Okabe-Ito 色盲友好调色板
OKABE_ITO_PALETTE = [
    "#E69F00",  # 橙黄
    "#56B4E9",  # 天蓝
    "#009E73",  # 蓝绿
    "#F0E442",  # 黄色
    "#0072B2",  # 深蓝
    "#D55E00",  # 橙红
    "#CC79A7",  # 粉紫
    "#000000",  # 深灰
]


def prepare_figure(fig, dpi: int = DPI) -> None:
    """图形落盘前统一微调：标题水平居中 + dpi——log_figure（run 工件树）与
    save_figure（会话直写）共用单源（#95 项6）。"""
    fig.subplots_adjust(left=0, right=1)
    fig.set_dpi(dpi)


def save_figure(fig, path, dpi: int = DPI) -> None:
    """会话侧 figure 直落本地路径（无 run 窗口的聚合面，如泰勒图）——与
    log_figure 同一微调纪律；落盘即闭图（#92 单源：直存路径无中间件 close，
    600dpi Agg 缓冲泄漏即 pyplot 图管理器进程级累积）；Saved 通知走 logger。"""
    prepare_figure(fig, dpi)
    try:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    logger.info("Saved: %s", path)


def _make_diverging_cmap(
    name: str = "mflowy_diverging",
) -> mcolors.LinearSegmentedColormap:
    """基于 RdBu_r 的提亮版发散色图，截掉两端过深的端点。"""
    base = plt.cm.RdBu_r
    colors = base(np.linspace(0.15, 0.85, 256))
    return mcolors.LinearSegmentedColormap.from_list(name, colors)


CMAP_DIVERGING = _make_diverging_cmap()

# 模型评估图 type 到颜色的映射
# Train=蓝色, Val=橙色, Test=绿色
TYPE_COLORS: dict[str, str] = {
    "Train": OKABE_ITO_PALETTE[4],  # #0072B2
    "Val": OKABE_ITO_PALETTE[0],  # #E69F00
    "Test": OKABE_ITO_PALETTE[2],  # #009E73
}

sns.set_theme(
    context="paper",
    style="white",
    palette="deep",
    font="sans-serif",
    font_scale=1.1,
    rc={
        "font.family": SANS_SERIF,
        "font.serif": SERIF,
        "font.sans-serif": SANS_SERIF,
        "axes.unicode_minus": False,
        "font.size": 12,
        "font.weight": "normal",
        "figure.titlesize": "large",
        "figure.titleweight": "bold",
        "axes.titlesize": "large",
        "axes.titleweight": "bold",
        "axes.labelsize": "large",
        "axes.labelweight": "normal",
        "ytick.labelsize": "medium",
        "xtick.labelsize": "medium",
        "xtick.bottom": True,
        "ytick.left": True,
        "xtick.labelbottom": True,
        "ytick.labelleft": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.title_fontsize": "medium",
        "legend.fontsize": "small",
        "axes.linewidth": 1.5,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "xtick.minor.width": 1.0,
        "ytick.minor.width": 1.0,
        "lines.markersize": 5,
        "figure.dpi": DPI / 2,
        "axes.formatter.useoffset": False,
        "axes.formatter.limits": (-10, 10),
        "savefig.dpi": DPI,
        "figure.figsize": (10, 6),
    },
)
