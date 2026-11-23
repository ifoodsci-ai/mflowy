"""测试 x_transformer/categorical/hash_encoder.py 模块——投影形状/确定性/非负计数"""

import numpy as np
import pandas as pd
from mflowy.model.x_transformer.categorical.hash_encoder import hash_encoder


def _fit_transform(df, categorical_cols=None, **kwargs) -> np.ndarray:
    """FeatureHasher 出 sparse——测试面统一 dense 化断言"""
    df = df.copy()
    for c in categorical_cols or []:
        df[c] = df[c].astype("category")
    name, pipeline, cols = hash_encoder(
        x_y=(df, pd.DataFrame(index=df.index), "regression"), categorical_cols=categorical_cols, **kwargs
    )
    assert name == "hash"
    return np.asarray(pipeline.fit_transform(df[cols]).todense())


def test_output_shape_rows_by_buckets():
    """输出 = (行数, n_buckets)——「列名=值」经哈希投影到固定维"""
    df = pd.DataFrame({"uid": [f"u{i}" for i in range(5)]})
    out = _fit_transform(df, ["uid"])
    assert out.shape == (5, 8)  # n_buckets 缺省 8


def test_n_buckets_respected():
    """n_buckets 可配（维度收缩）"""
    df = pd.DataFrame({"uid": ["a", "b", "c"]})
    out = _fit_transform(df, ["uid"], n_buckets=4)
    assert out.shape == (3, 4)


def test_deterministic_and_non_negative():
    """alternate_sign=False + 计数值 1 → 输出非负、逐位确定（同输入同输出）"""
    df = pd.DataFrame({"uid": ["a", "b", "a"], "kind": ["x", "y", "x"]})
    out1 = _fit_transform(df, ["uid", "kind"])
    out2 = _fit_transform(df, ["uid", "kind"])  # 无 fit 状态——两次独立调用必一致
    assert np.array_equal(out1, out2)
    assert (out1 >= 0).all()
    # 每行恰好两个特征（uid + kind）落在桶里
    assert out1.sum(axis=1).tolist() == [2.0, 2.0, 2.0]


def test_none_autodetects_categorical_cols():
    """categorical_cols=None 自动检测 category dtype 列"""
    df = pd.DataFrame({"c": ["x", "y"], "n": [1.0, 2.0]})
    df["c"] = df["c"].astype("category")
    _, _, cols = hash_encoder(x_y=(df, pd.DataFrame(index=df.index), "regression"), categorical_cols=None)
    assert cols == ["c"]


def test_stateless_same_result_for_new_values():
    """无 fit 字典：新值照常投影（在线/流式场景契约）"""
    train = pd.DataFrame({"uid": ["a", "b"]})
    train["uid"] = train["uid"].astype("category")
    name, pipeline, cols = hash_encoder(
        x_y=(train, pd.DataFrame(index=train.index), "regression"), categorical_cols=["uid"]
    )
    pipeline.fit(train[cols])
    out_new = np.asarray(pipeline.transform(pd.DataFrame({"uid": ["brand_new"]})[cols]).todense())
    assert out_new.shape == (1, 8)
    assert out_new.sum() == 1.0  # 未见值也落一桶（无 fit 字典）
