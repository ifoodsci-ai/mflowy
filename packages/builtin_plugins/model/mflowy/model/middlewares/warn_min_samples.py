"""样本量下限告警中间件（design_hint.min_samples 的机器面消费方，#291）。

训练前比对数据面行数与方法声明的建议下限：低于即 logger.warning（stderr 通道——stdout 是业务
数据）。只告警不拒：样本量够不够终究是研究判断，机器面把事实摆出来。判定依据（#294 裁定）：
LLM 自有知识对「哪个方法在多小的数据上还行」并不可靠，而失败多是静默的质量差而非报错。
"""

from __future__ import annotations

import logging

from mflowy.driver.context import Context
from mflowy.driver.node import Chain

logger = logging.getLogger(__name__)


def _n_rows(result) -> int | None:
    """上游结果 → 行数；认不出 = None（不告警——无数据面可判）。

    - 物化划分（TrainSplit）：以实际帧长之和为准，构建期的 ``spec.n_rows`` 只是帧缺席时的回退
      （cv.load 引用到更小的数据时，构建期计数是陈旧的）
    - 构建期划分（SplitSpec）：``n_rows``
    """
    train, test = getattr(result, "X_train", None), getattr(result, "X_test", None)
    if train is not None and test is not None:
        return int(len(train) + len(test))
    for holder in (result, getattr(result, "spec", None)):
        n = getattr(holder, "n_rows", None)
        if n:
            return int(n)
    return None


def warn_min_samples(ctx: Context, next: Chain):
    """方法节点的 ``design_hint.min_samples`` × ``train_split`` 上游行数：低于下限先告警，再照常执行。

    节点附带说明读 Builder 注入的 ``ctx.node.extra``（零目录查询）；``train_split`` 是经 ``@edge`` 绑定的
    参数——取上游走 ``upstreams_by_edge``（``upstream_by_param`` 对它恒空）。"""
    extra = ctx.node.extra if ctx.node is not None else None
    hint = (extra or {}).get("design_hint")
    min_samples = hint.get("min_samples") if isinstance(hint, dict) else None
    if min_samples:
        n_rows = None  # 边的上游按绑定序：cv 的 SplitSpec（或物化划分）先命中即定；x_y 的结果无行数面
        for up in ctx.upstreams_by_edge("train_split"):
            n = _n_rows(up.result)
            if n is not None:
                n_rows = n
                break
        if n_rows is not None and n_rows < min_samples:
            logger.warning(
                "样本量 %d 低于方法 %s 声明的建议下限 %d（design_hint.min_samples）——该方法的评估多半不可靠，"
                "考虑换更省数据的方法或先补数据（机器面只告警不拒）",
                n_rows,
                ctx.conf.node_key,
                min_samples,
            )
    return next(ctx)
