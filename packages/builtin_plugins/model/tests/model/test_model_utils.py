"""测试 model/utils.py 模块（监督学习契约：X/y 恒成对；make_machinery 契约）"""

import ast
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mflowy.model.model.study import ContinuousSpace
from mflowy.model.model.types import TASKTYPE
from mflowy.model.model.utils import as_y_frame, make_machinery, validate_input


class TestValidateInput:
    """validate_input 只检查长度，不检查类型"""

    def test_valid_dataframe_pair(self):
        X = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        y = pd.DataFrame({"t": [0, 1, 0]})
        validate_input(X, y)  # 不抛

    def test_valid_series_y(self):
        X = pd.DataFrame({"a": [1, 2, 3]})
        y = pd.Series([0, 1, 0])
        validate_input(X, y)  # 不抛

    def test_length_mismatch(self):
        X = pd.DataFrame({"a": [1, 2, 3]})
        y = pd.Series([0, 1])  # 长度不匹配

        with pytest.raises(ValueError, match="长度不匹配"):
            validate_input(X, y)

    def test_type_not_checked(self):
        """类型不检查（只检查长度）——类型约束在 Pipeline/estimator 层"""
        X = [1, 2, 3]
        y = [0, 1, 0]
        validate_input(X, y)  # 不抛

    def test_empty_pair(self):
        validate_input(pd.DataFrame(), pd.DataFrame())

    def test_single_row(self):
        validate_input(pd.DataFrame({"a": [1]}), pd.DataFrame({"t": [0]}))


class TestAsYFrame:
    """as_y_frame 双态归一（B2，#72）：sklearn cross_val_predict(proba) 的 encode=True
    路径传标签编码 ndarray——五个内置方法 fit 原假设 DataFrame 必炸的统一转换位。"""

    def test_dataframe_identity(self):
        y = pd.DataFrame({"target": [0, 1, 2]})
        assert as_y_frame(y) is y  # DataFrame 原样（零拷贝）

    def test_series_wraps_single_column(self):
        out = as_y_frame(pd.Series([0, 1, 0], name="t"))
        assert isinstance(out, pd.DataFrame) and out.columns.tolist() == ["t"]

    def test_1d_ndarray_wraps(self):
        out = as_y_frame(np.array([0, 1, 2]))
        assert out.shape == (3, 1) and out.columns.tolist() == ["target0"]

    def test_2d_ndarray_label_encoded_form(self):
        """sklearn encode=True 实际形态：2D (n,1) 标签编码 ndarray。"""
        out = as_y_frame(np.array([[0], [1], [2]]))
        assert out.shape == (3, 1) and out.columns.tolist() == ["target0"]

    def test_3d_rejected_fail_loud(self):
        with pytest.raises(ValueError, match="1D/2D"):
            as_y_frame(np.zeros((2, 2, 2)))


# ---------- make_machinery（#272：闭包不查注册表，签名超参由节点体显式传全） ----------

_METHODS = [("xgboost", "XGB"), ("lightgbm", "LGBM"), ("catboost", "CAT"), ("random_forest", "RF"), ("mlp", "MLP")]
# 不进 estimator 参数面的签名 Annotated 参数：搜索编排三件（节点体自行消费）
_PIPELINE_PARAMS = frozenset({"n_trials", "scoring", "inherit_study_run_id"})


def _method_ast(mod_name: str) -> ast.Module:
    path = Path(importlib.import_module(f"mflowy.model.model.{mod_name}").__file__ or "")
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _call_kwargs(scope: ast.AST, callee: str) -> dict[str, ast.expr]:
    """``scope`` 内对 ``callee(...)`` 的唯一调用的关键字参数（名 → 值节点）。"""
    calls = [
        n for n in ast.walk(scope) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == callee
    ]
    assert len(calls) == 1, f"应恰有一次 {callee}(...) 调用，实得 {len(calls)}"
    return {kw.arg: kw.value for kw in calls[0].keywords if kw.arg}


def _annotated_params(fn: ast.FunctionDef) -> set[str]:
    args = (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
    return {
        a.arg
        for a in args
        if isinstance(a.annotation, ast.Subscript)
        and isinstance(a.annotation.value, ast.Name)
        and a.annotation.value.id == "Annotated"
    }


class TestMakeMachinery:
    """``make_machinery``（#272）：hyper 只由 ``fixed`` 与调用方的 ``overrides`` 组成——
    注册表不再兜底签名缺省，节点体漏传一个用户可配参数 = 该参数静默落到 estimator 自身缺省。"""

    @pytest.mark.parametrize(("mod_name", "fn_name"), _METHODS)
    def test_node_body_passes_every_annotated_hyperparam(self, mod_name, fn_name):
        """静态契约：节点体传给 machinery 闭包的关键字参数 = 签名 Annotated 超参
        − 管道参数 − 该方法 ``skip``（random_state 经 ``seed=`` 归一）。"""
        tree = _method_ast(mod_name)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        skip_kw = _call_kwargs(tree, "make_machinery").get("skip")
        skip = frozenset(ast.literal_eval(skip_kw)) if skip_kw is not None else frozenset()
        kwargs = _call_kwargs(fn, "_machinery")
        seed = kwargs.pop("seed")
        assert isinstance(seed, ast.Name) and seed.id == "random_state", "seed 须由 random_state 归一进参数面"
        expected = _annotated_params(fn) - _PIPELINE_PARAMS - skip - {"random_state"}  # random_state 已由上行核对
        assert kwargs.keys() - expected == set(), f"{fn_name} 节点体传了签名外的超参 {sorted(kwargs.keys() - expected)}"
        assert expected - kwargs.keys() == set(), f"{fn_name} 节点体漏传超参 {sorted(expected - kwargs.keys())}"

    @pytest.mark.parametrize(("mod_name", "fn_name"), _METHODS)
    def test_method_module_import_does_not_query_registry(self, monkeypatch, mod_name, fn_name):
        """方法节点模块导入期不查注册表（``make_machinery`` 不按 node_key 取条目）：节点解析
        一律视为违规，reload 重跑装饰器仍成功并重新登记同一键。"""
        from mflowy.driver import discover
        from mflowy.driver.node import NODE_REGISTRY

        class _NoNodeQuery:
            """adapter 缝位替身：只把节点解析换成断言失败，其余委托真目录。"""

            def node(self, key: str):
                raise AssertionError(f"方法节点模块导入期查了注册表：{key}")

            def __getattr__(self, name):
                return getattr(real, name)

        importlib.import_module(f"mflowy.model.model.{mod_name}")  # priming：首次导入先于替身
        real = discover._DEFAULT_CATALOG
        monkeypatch.setattr(discover, "_DEFAULT_CATALOG", _NoNodeQuery())
        mod = importlib.reload(importlib.import_module(f"mflowy.model.model.{mod_name}"))
        assert NODE_REGISTRY[f"model__{fn_name}"].fn is getattr(mod, fn_name)

    def test_hyper_is_fixed_plus_overrides_with_seed_normalized(self):
        """hyper = fixed ∪ overrides（标量 pin / Space 收窄），seed 经 seed_key 归一；
        estimator 机器以这份 hyper 实例化成功。"""
        from mflowy.model.model._random_forest import model_cls

        machinery = make_machinery(lambda: model_cls, fixed={"oob_score": True})
        make_pipe, base, space = machinery(
            TASKTYPE.REGRESSION, None, seed=7, n_estimators=25, max_depth=ContinuousSpace(3, 5, 1)
        )
        assert base == {"oob_score": True, "n_estimators": 25, "random_state": 7}
        (max_depth,) = space.values()  # 恰一维（标量 pin 不进空间）
        assert isinstance(max_depth, ContinuousSpace) and max_depth.end == 5
        est = make_pipe(**base).named_steps["model"]
        assert est.oob_score is True and est.n_estimators == 25 and est.random_state == 7

    def test_skipped_param_passed_as_override_fails_loud(self):
        """``skip`` = 不进 estimator 参数的签名参数（走各自通道，如 LGBM 的 fit_params）——
        作为 override 传入即 raise，不静默过滤后继续。"""
        machinery = make_machinery(lambda: None, skip=("early_stopping_rounds",))
        with pytest.raises(ValueError, match="early_stopping_rounds"):
            machinery(TASKTYPE.REGRESSION, None, early_stopping_rounds=5)

    def test_fixed_colliding_with_skip_fails_loud(self):
        """fixed 与 skip 撞名在构造期即拒（同一条不变量：skip 的名字不进 estimator 参数面）。"""
        with pytest.raises(ValueError, match="early_stopping_rounds"):
            make_machinery(lambda: None, fixed={"early_stopping_rounds": 5}, skip=("early_stopping_rounds",))
