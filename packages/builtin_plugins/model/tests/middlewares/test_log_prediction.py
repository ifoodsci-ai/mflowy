"""log_prediction 留痕契约：prediction.parquet 落 run + 行列计数 metrics（#254 镜像补齐）"""

from unittest.mock import patch

import pandas as pd
from mflowy.driver.config import NodeConf
from mflowy.driver.context import Context
from mflowy.model.middlewares import log_prediction


def _run_mw(result):
    captured = {}
    with (
        patch("mflowy.utils.mlflow.log_metrics", side_effect=lambda m, **kw: captured.update(metrics=m)) as m_metrics,
        patch(
            "mflowy.utils.mlflow.log_table", side_effect=lambda df, name: captured.update(table=name, df=df)
        ) as m_table,
    ):
        ret = log_prediction(Context(NodeConf(name="预测", node_key="predict"), []), lambda c, **kw: result)
    return ret, m_metrics, m_table, captured


def test_prediction_parquet_logged_with_shape_metrics():
    """next 返回 df → prediction.parquet 落 run + row/column_count 两 metrics"""
    df = pd.DataFrame({"y_pred": [1.0, 2.0, 3.0]})
    ret, m_metrics, m_table, captured = _run_mw(df)
    assert ret is df  # 结果透传（中间件不改业务数据）
    m_metrics.assert_called_once()
    m_table.assert_called_once()
    assert captured["table"] == "prediction.parquet"
    assert captured["df"] is df
    assert captured["metrics"] == {"row_count": 3, "column_count": 1}


def test_none_result_passthrough_without_logging():
    """next 返回 None（如 Skip 类路径）→ 透传 None、零落痕"""
    ret, m_metrics, m_table, captured = _run_mw(None)
    assert ret is None
    m_metrics.assert_not_called()
    m_table.assert_not_called()
