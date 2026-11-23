"""测试 x_transformer/numeric/numerical_binner.py 模块——分箱策略边界与 fail-loud 面"""

import pandas as pd
import pytest
from mflowy.model.x_transformer.numeric.numerical_binner import numerical_binner


def _fit_transform(df, numerical_cols, y=None, **kwargs) -> pd.DataFrame:
    """直调 wrapper（同族 log_transformer 测试形）：fit(X[, y]) → transform(X)"""
    _, wrapper, _ = numerical_binner(
        x_y=(df, pd.DataFrame(index=df.index), "regression"), numerical_cols=numerical_cols, **kwargs
    )
    wrapper.fit(df, y=y) if y is not None else wrapper.fit(df)
    return wrapper.transform(df)


def test_3class_default_thresholds():
    """默认阈值 [-5,5]：三段各归其箱（整数标签 0/1/2）"""
    X = pd.DataFrame({"a": [-10.0, 0.0, 10.0]})
    out = _fit_transform(X, ["a"], strategy="3class")
    assert list(out["a"]) == [0, 1, 2]


def test_4class_quantile_from_fit_data():
    """4class 分位阈值取自 fit 数据（1..8 → q=2.75/4.5/6.25），transform 落箱可预测"""
    X = pd.DataFrame({"a": [float(i) for i in range(1, 9)]})
    _, wrapper, _ = numerical_binner(
        x_y=(X, pd.DataFrame(index=X.index), "regression"), numerical_cols=["a"], strategy="4class"
    )
    wrapper.fit(X)
    probe = pd.DataFrame({"a": [1.0, 4.0, 5.0, 7.0]})
    out = wrapper.transform(probe)
    assert list(out["a"]) == [0, 1, 2, 3]


def test_2class_zero_threshold():
    """2class 阈值 0：负/正二分"""
    X = pd.DataFrame({"a": [-3.0, 3.0]})
    out = _fit_transform(X, ["a"], strategy="2class")
    assert list(out["a"]) == [0, 1]


def test_custom_thresholds():
    """custom 显式阈值 [10,20]"""
    X = pd.DataFrame({"a": [5.0, 15.0, 25.0]})
    out = _fit_transform(X, ["a"], strategy="custom", thresholds=[10, 20])
    assert list(out["a"]) == [0, 1, 2]


def test_custom_without_thresholds_fails_loud():
    """custom 缺 thresholds → ValueError（红线 1：缺配置显式拒绝）"""
    X = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(ValueError, match="自定义分箱必须提供thresholds"):
        _fit_transform(X, ["a"], strategy="custom")


def test_unknown_strategy_fails_loud():
    """未知策略 → ValueError（fail-loud，非静默回退缺省）"""
    X = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(ValueError, match="不支持的分箱策略"):
        _fit_transform(X, ["a"], strategy="5class")


def test_target_true_bins_from_y():
    """target=True：4class 分位阈值基于 y（1..4 → 1.75/2.5/3.25），X 落箱对齐目标分布"""
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([1.0, 2.0, 3.0, 4.0])
    _, wrapper, _ = numerical_binner(
        x_y=(X, pd.DataFrame(index=X.index), "regression"),
        numerical_cols=["a"],
        target=True,
        strategy="4class",
    )
    wrapper.fit(X, y=y)
    out = wrapper.transform(X)
    assert list(out["a"]) == [0, 1, 2, 3]


def test_labels_affect_fitted_not_codes():
    """自定义 labels 只改 _fitted_labels 名义面——transform 写回的是整数码（labels=range 长度）"""
    X = pd.DataFrame({"a": [-1.0, 1.0]})
    _, wrapper, _ = numerical_binner(
        x_y=(X, pd.DataFrame(index=X.index), "regression"),
        numerical_cols=["a"],
        strategy="2class",
        labels=["跌", "涨"],
    )
    wrapper.fit(X)
    out = wrapper.transform(X)
    assert list(out["a"]) == [0, 1]
    assert wrapper._fitted_labels == ["跌", "涨"]
