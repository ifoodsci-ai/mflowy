"""基准任务生成器契约（#74 决议）：examples/<task>/<task>.py 的 load() 可独立导入，
schema 与缺失/相关结构复刻钉住——示例 YAML 与 e2e 测试数据面的单一来源。
"""

import pytest
from _load_root_conftest import root_conftest

_GEN = root_conftest().load_example_generator  # 生成器加载器单源住根 conftest（CLI 测试公共件共用）


def test_titanic_generator_schema():
    """891 行 × 11 特征列（含 Survived 共 12）；类别列缺失模式复刻 + 确定性。"""
    mod = _GEN("titanic")
    df = mod.load()
    assert df.shape == (891, 12)
    features = set(df.columns) - {"Survived"}
    assert len(features) == 11 and "PassengerId" in features
    assert df["Age"].isna().mean() > 0.1  # ~20% 缺失
    assert df["Cabin"].isna().mean() > 0.7  # ~77% 缺失
    assert df["Embarked"].isna().sum() == 2
    assert df["Survived"].isin([0, 1]).all()
    # 相关结构（妇女儿童优先）：女性生存率显著高于男性
    rate = df.groupby("Sex")["Survived"].mean()
    assert rate["female"] > rate["male"] + 0.2
    # 确定性：两次生成逐行一致
    assert mod.load().equals(df)


def test_digits_generator_schema():
    mod = _GEN("digits")
    df = mod.load()
    assert df.shape == (1797, 65)  # 64 像素特征 + target
    assert df["target"].between(0, 9).all()


def test_bearing_rul_generator_schema():
    """工业基准·预测性维护：退化结构 + 载荷-寿命幂律 + 确定性；表干净无缺失。"""
    import numpy as np

    mod = _GEN("bearing_rul")
    df = mod.load()
    cols = {
        "unit_id",
        "rpm",
        "radial_load",
        "rms",
        "peak",
        "kurtosis",
        "crest_factor",
        "temperature",
        "band_energy",
        "RUL",
    }
    assert set(df.columns) == cols
    assert 8000 <= len(df) <= 16000  # 36 机组 × 150–560 循环
    assert not df.isna().any().any()  # 干净表（脏表角色由 soft_sensor 承担）
    assert df["RUL"].ge(1).all()
    assert df["unit_id"].nunique() == 36
    # 退化结构：寿命首 10% vs 末 10%（RUL 比例掩码，逐单元精确）
    life = df.groupby("unit_id")["RUL"].transform("max")
    first10, last10 = df[df["RUL"] > 0.9 * life], df[df["RUL"] < 0.1 * life]
    assert last10["rms"].mean() > first10["rms"].mean() + 1.0
    assert last10["kurtosis"].mean() > first10["kurtosis"].mean() + 2.0
    # 载荷-寿命幂律：载荷越高寿命越短（单元级强负相关）
    life = df.groupby("unit_id").size()
    load = df.groupby("unit_id")["radial_load"].first()
    assert np.corrcoef(load, life)[0, 1] < -0.5
    # 确定性：两次生成逐行一致
    assert mod.load().equals(df)


def test_steel_defect_generator_schema():
    """工业基准·质检：缺陷率 ~8% 不平衡 + 表面统计主导的可分结构 + 确定性。"""
    mod = _GEN("steel_defect")
    df = mod.load()
    assert df.shape == (3200, 13)
    assert df["defective"].isin([0, 1]).all()
    rate = df["defective"].mean()
    assert 0.05 < rate < 0.12, f"缺陷率 {rate:.3f} 越出工业不平衡量级"
    assert not df.drop(columns=["steel_grade", "shift"]).isna().any().any()
    # 可分结构：粗糙度最高四分位的缺陷率显著高于最低四分位
    q = df["edge_roughness"].quantile([0.25, 0.75])
    hi = df[df["edge_roughness"] >= q[0.75]]["defective"].mean()
    lo = df[df["edge_roughness"] <= q[0.25]]["defective"].mean()
    assert hi > lo + 0.10, f"表面统计主导的可分结构缺失: hi={hi:.3f} lo={lo:.3f}"
    # 确定性
    assert mod.load().equals(df)


def test_soft_sensor_generator_schema():
    """工业基准·软测量：传感器故障缺失比例钉住 + 温窗/老化结构 + 确定性。"""
    import numpy as np

    mod = _GEN("soft_sensor")
    df = mod.load()
    assert df.shape == (2600, 12)
    assert not df["purity"].isna().any()  # 化验值恒有观测
    assert df["purity"].between(85.0, 99.5).all()
    assert 0.06 < df["T3"].isna().mean() < 0.10  # ~8%
    assert 0.02 < df["pressure"].isna().mean() < 0.06  # ~4%
    assert 0.005 < df["feed_temp"].isna().mean() < 0.04  # ~2%
    assert df[["T1", "T2", "T4", "T5"]].notna().all().all()
    # 结构：催化剂老化 → 纯度下降（负相关）；床温五点强共线（|corr| > 0.9）
    corr = np.corrcoef(df["catalyst_age"], df["purity"])[0, 1]
    assert corr < -0.3, f"老化效应缺失: corr={corr:.3f}"
    temp_corr = np.corrcoef(df["T1"], df["T4"])[0, 1]
    assert temp_corr > 0.9, f"床温共线结构缺失: corr={temp_corr:.3f}"
    # 确定性
    assert mod.load().equals(df)


def _plain(row) -> list:
    """行值 → 可比列表：数值取 Python float（repr 往返精确），缺失记 None。"""
    return [None if isinstance(v, float) and v != v else (v if isinstance(v, str) else float(v)) for v in row.tolist()]


def test_soft_sensor_generator_rows_stay_bit_identical():
    """逐位不变钉（#264）：真值公式抽出 ``purity_truth`` 不得改变 ``load()`` 的 RNG 调用顺序与数值
    ——首行、末行与两条中段行逐值精确相等（含传感器缺失位），三列缺失的行号前 20 个与总数钉住。"""
    import numpy as np

    df = _GEN("soft_sensor").load()

    assert _plain(df.iloc[0]) == [
        "S00001", 92.8218517135909, 116.73398559296369, 287.52155475895756, 381.91974043704033,
        386.4533042934429, 390.40392115811295, 395.5889398079333, 398.9270794494452, None,
        23.766089308686894, "A",
    ]  # fmt: skip
    assert _plain(df.iloc[1]) == [
        "S00002", 93.31108140542918, 128.0533656068862, 313.9492918017534, 389.38521227981323,
        393.22086271623505, 396.03109489752063, 397.5044661011658, 406.26575569300513, 3.146699655552682,
        138.5693704350482, "A",
    ]  # fmt: skip
    assert _plain(df.iloc[1350]) == [
        "S01351", 92.84961920692021, 116.5024548280558, 332.53783797816305, 395.7918303871064,
        399.9110495179553, None, 408.17580845226087, 412.7945427697864, 3.3002034059395906,
        160.02579673122315, "B",
    ]  # fmt: skip
    assert _plain(df.iloc[2599]) == [
        "S02600", 89.78133525808875, 126.27700785145859, 326.8098680591443, 379.4396428470526,
        385.7885039284437, None, 392.9143314697209, 394.1020025693351, 3.2731468442802187,
        101.02094539767634, "A",
    ]  # fmt: skip
    for column, total in (("T3", 221), ("pressure", 100), ("feed_temp", 56)):
        missing = np.flatnonzero(df[column].isna().to_numpy())
        assert len(missing) == total
        assert (
            missing[:20].tolist()
            == {
                "T3": [22, 30, 36, 41, 44, 46, 52, 54, 58, 82, 90, 94, 98, 110, 117, 147, 148, 166, 197, 218],
                "pressure": [
                    0,
                    23,
                    60,
                    65,
                    123,
                    125,
                    219,
                    224,
                    246,
                    248,
                    254,
                    272,
                    291,
                    294,
                    318,
                    328,
                    341,
                    342,
                    344,
                    368,
                ],
                "feed_temp": [
                    124,
                    128,
                    160,
                    168,
                    177,
                    187,
                    198,
                    247,
                    253,
                    318,
                    362,
                    487,
                    499,
                    506,
                    538,
                    539,
                    552,
                    595,
                    626,
                    650,
                ],
            }[column]
        )


def test_soft_sensor_purity_truth_is_the_generator_formula():
    """纯度真值闭式（#264 自 ``load()`` 抽出）：最优床温窗口二次项 + 催化剂老化线性项 + 压力 /
    牌号 / 进料效应 + 测量噪声，夹在 [85, 99.5]；标量进标量出、数组进数组出。"""
    import numpy as np

    truth = _GEN("soft_sensor").purity_truth

    def at(**kw):
        kw = {
            "base": 400.0,
            "catalyst_age": 100.0,
            "pressure": 3.2,
            "product_grade": "A",
            "feed_flow": 120.0,
            "noise": 0.0,
            **kw,
        }
        return truth(**kw)

    # 闭式各项的贡献（期望值按十进制手算，浮点结合序不同——近似比较）
    assert float(at()) == pytest.approx(95.2)  # 92.5 + 4.4×1 − 0.017×100
    assert float(at(catalyst_age=5.0)) == pytest.approx(95.2 + 0.017 * 95)
    assert float(at(pressure=3.6, feed_flow=140.0)) == pytest.approx(95.2 + 1.1 * 0.4 + 0.010 * 20)
    assert float(at(product_grade="B")) == pytest.approx(95.2 - 0.45)
    assert float(at(base=411.0)) == pytest.approx(95.2 - 4.4)  # 偏离最优窗口 11℃：二次项归零
    # 夹界精确
    assert float(at(base=430.0)) == 85.0
    assert float(at(noise=10.0)) == 99.5
    assert np.allclose(
        truth(
            base=[400.0, 430.0],
            catalyst_age=[100.0, 100.0],
            pressure=[3.2, 3.2],
            product_grade=["A", "B"],
            feed_flow=[120.0, 120.0],
        ),
        [95.2, 85.0],
    )


@pytest.mark.parametrize("task", ["iris", "diabetes"])
def test_existing_generators_loadable(task):
    mod = _GEN(task)
    df = mod.load()
    assert not df.empty and "target" in df.columns
