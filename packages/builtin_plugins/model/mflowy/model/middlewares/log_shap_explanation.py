"""shap_explanation 中间件：explanation 落 ``shap_values.parquet`` 副产物（宽表）。

#66 节点副产物契约的 shap 面：宽表组装/列前缀/记账列/注记三元组全在
``shap/contract`` 单源（#85——写读产三方共享件）；``shap__load`` 按列签名
分区重建。

本中间件运行期零 shap 调用：契约件是鸭子类型读属性（``ShapExplanation``）+
numpy/pandas 组表。缺 shap 且执行模式是 local 时 ``shap__explanation`` 由节点可用性回调在
DAG 编译期被拒（``NodeUnavailable``），本中间件不可达——没有「跳过 + warning」的降级路径
（缺注记即 fail-loud，不落占位副产物）。契约件函数内导入（#218）：x_y/cv/model
族的 import 链都过 ``middlewares/__init__``，契约件留给执行期。
"""

from mflowy.driver.context import Context
from mflowy.driver.node import Chain
from mflowy.utils import mlflow as mlflow_util


def log_shap_explanation(ctx: Context, next: Chain):
    result = next(ctx)
    if result is None:
        return result

    from mflowy.model.plot.model_interpretability.shap.contract import (
        LEDGER_SAMPLE_IDX,
        explanation_to_frame,
    )

    df = explanation_to_frame(result)  # 契约注记缺失在此 fail-loud（不再 '-' 占位落盘）
    mlflow_util.log_metrics(
        {
            "shap_samples": int(df[LEDGER_SAMPLE_IDX].nunique()),
            "shap_features": len(list(result.feature_names)),
        },
        graceful=True,  # 直调形态跳过
    )
    mlflow_util.log_table(df, "shap_values.parquet")
    return result
