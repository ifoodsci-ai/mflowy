"""MLP 尾批 batch=1 训练契约：训练态 BatchNorm 需要批统计，尾批 1 条必须被 drop_last 吸收。

复现锚点：样本数 % batch_size == 1（如 diabetes 353 % 16 == 1）时，DataLoader
尾批恰好 1 条样本，训练态 ``BatchNorm1d`` 无法估计批统计量而 raise——
``Expected more than 1 value per channel when training``。
"""

import numpy as np
import pandas as pd
import pytest

try:
    import torch
except (ImportError, OSError) as e:
    pytest.skip(f"PyTorch not available: {e}", allow_module_level=True)

from mflowy.model.model._mlp import MLPEstimator
from mflowy.model.model.types import TASKTYPE


@pytest.fixture(autouse=True)
def _task_dir_bound_to_tmp(tmp_path):
    """把任务锚钉到 tmp：真实训练把 lightning 日志落到任务锚下，未绑定时落工作目录（#268）——
    从仓库根跑这个文件，仓库根下就会长出 lightning_logs/。显式测「未绑定」的用例自己置空
    ContextVar，不受这个夹具影响。"""
    from mflowy.utils.path import pin_task_dir, reset_task_dir

    token = pin_task_dir(str(tmp_path))
    yield tmp_path
    reset_task_dir(token)


def _tail_one_data(n: int = 33):
    """n % batch_size == 1 的回归数据（33 % 16 = 1）——尾批恰好 1 条。"""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        rng.normal(size=(n, 4)), columns=pd.Index([f"f{i}" for i in range(4)])
    )  # 显式 Index：stub 重载怪癖
    y = pd.DataFrame({"target": rng.normal(size=n)})
    return X, y


def test_fit_survives_tail_batch_of_one():
    """33 样本 % batch_size 16 → 尾批 1 条：训练态 BN 不再炸，fit/predict 走通。"""
    X, y = _tail_one_data()
    est = MLPEstimator(task=TASKTYPE.REGRESSION, hidden_dims=[8], batch_size=16, max_epochs=1)

    est.fit(X, y)  # 修复前：Expected more than 1 value per channel
    assert est.predict(X).shape == (33, 1)


def test_build_loader_drop_last_contract():
    """drop_last 契约：尾批被吸收（33//16=2）；样本 ≤ batch_size 时守卫不 drop。"""
    from mflowy.model.model._neural_network import build_loader

    X, y = _tail_one_data()
    dtypes = {"target": torch.float32}
    loader = build_loader(X, y, dtypes, batch_size=16, shuffle=True, drop_last=True)
    assert len(loader) == 2  # 尾批 1 条被吸收

    small = build_loader(X.iloc[:8], y.iloc[:8], dtypes, batch_size=16, shuffle=True, drop_last=True)
    assert len(small) == 1  # 全量不足一批：守卫生效，唯一批保留


def test_lightning_root_follows_task_anchor(tmp_path, monkeypatch):
    """M10 落盘锚跟随任务锚：task_dir 已设 → 锚其下；未设 → 工作目录（#268：业务
    输出路径的兜底不再落 ~/.mflowy）。

    未设态经 ContextVar 显式置空模拟——套件内其他用例可能遗留 task_dir 绑定
    （resolve_data_ref 设计上 set 不 reset），真实未设态不可依赖。"""
    from mflowy.model.model import _mlp
    from mflowy.utils.path import _TaskDir, reset_task_dir, set_task_dir

    token = set_task_dir(tmp_path / "input.csv")
    try:
        assert _mlp._lightning_root() == tmp_path / "lightning_logs"
    finally:
        reset_task_dir(token)

    monkeypatch.chdir(tmp_path)
    token = _TaskDir.set(None)
    try:
        assert _mlp._lightning_root() == tmp_path.resolve() / "lightning_logs"
    finally:
        _TaskDir.reset(token)
