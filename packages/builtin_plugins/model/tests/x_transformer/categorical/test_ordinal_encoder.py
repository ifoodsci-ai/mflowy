"""测试 x_transformer/categorical/ordinal_encoder.py 模块——映射/未知类/缺失值契约"""

import numpy as np
import pandas as pd
import pytest
from mflowy.model.x_transformer.categorical.ordinal_encoder import ordinal_encoder


def _make(df, categorical_cols, **kwargs):
    """返回（已转 category 的副本, encoder, cols）——fit/transform 一致用副本，杜绝 dtype 漂移"""
    df = df.copy()
    for c in categorical_cols or []:
        df[c] = df[c].astype("category")
    return df, *ordinal_encoder(
        x_y=(df, pd.DataFrame(index=df.index), "regression"), categorical_cols=categorical_cols, **kwargs
    )


def _fit_transform(df, categorical_cols, **kwargs) -> np.ndarray:
    df, name, encoder, cols = _make(df, categorical_cols, **kwargs)
    assert name == "ordinal"
    return encoder.fit_transform(df[cols])


def test_maps_categories_to_sorted_integer_codes():
    """类别映射 = 排序后 0,1,2...（sklearn 序语义）"""
    df = pd.DataFrame({"c": ["b", "a", "c", "a"]})
    out = _fit_transform(df, ["c"])
    assert list(out.ravel()) == [1, 0, 2, 0]


def test_none_autodetects_categorical_cols():
    """categorical_cols=None 自动检测 category dtype 列（前置转 c，n 保持数值不选）"""
    df = pd.DataFrame({"c": ["x", "y"], "n": [1.0, 2.0]})
    df["c"] = df["c"].astype("category")
    _, _, _, cols = _make(df, None)
    assert cols == ["c"]


def test_unknown_category_defaults_to_minus_one():
    """transform 期未见类别 → unknown_value=-1（use_encoded_value 缺省）"""
    train = pd.DataFrame({"c": ["a", "b"]})
    train_c, name, encoder, cols = _make(train, ["c"])
    encoder.fit(train_c[cols])
    test = pd.DataFrame({"c": ["a", "zzz"]})
    out = encoder.transform(test[cols])
    assert list(out.ravel()) == [0, -1]


def test_handle_unknown_error_raises_on_unseen():
    """handle_unknown='error'：未见类别显式 raise（fail-loud 面）"""
    train = pd.DataFrame({"c": ["a", "b"]})
    train_c, name, encoder, cols = _make(train, ["c"], handle_unknown="error")
    encoder.fit(train_c[cols])
    with pytest.raises(ValueError):
        encoder.transform(pd.DataFrame({"c": ["a", "zzz"]})[cols])


def test_missing_values_encoded_as_unknown_value():
    """缺失值编码 = encoded_missing_value（配置与 unknown_value 同值 -1）"""
    df = pd.DataFrame({"c": ["a", None, "b"]})
    out = _fit_transform(df, ["c"])
    assert list(out.ravel()) == [0, -1, 1]


def test_custom_unknown_value():
    """unknown_value 可配（如 999）"""
    train = pd.DataFrame({"c": ["a", "b"]})
    train_c, name, encoder, cols = _make(train, ["c"], unknown_value=999)
    encoder.fit(train_c[cols])
    out = encoder.transform(pd.DataFrame({"c": ["zzz"]})[cols])
    assert list(out.ravel()) == [999]
