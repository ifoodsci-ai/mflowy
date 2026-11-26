"""utils.plot 图形落盘纪律：save_figure（会话侧直写）与 log_figure 共用 prepare_figure 单源。"""

import json
import logging
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pytest
from mflowy.utils.plot import (
    DPI,
    ENV_PLOT_FONT_GROUP,
    SANS_SERIF,
    SERIF,
    apply_font_group,
    save_figure,
)


def _fig_stub(recorder: dict):
    """鸭子类型 figure：记录微调与落盘调用（不真画图——纪律是断言面，渲染不是）。"""
    from types import SimpleNamespace

    return SimpleNamespace(
        subplots_adjust=lambda **k: recorder.setdefault("adjust", k),
        set_dpi=lambda d: recorder.setdefault("set_dpi", d),
        savefig=lambda path, **k: recorder.update(savefig_path=path, savefig_kwargs=k),
    )


class TestSaveFigure:
    def test_discipline_and_notification(self, tmp_path, caplog, monkeypatch):
        """居中微调 + DPI + bbox tight + 落盘即闭图（#92）+ Saved 通知走 logger。"""
        from mflowy.utils import plot as plot_mod

        recorder, closed = {}, []
        monkeypatch.setattr(plot_mod.plt, "close", lambda f: closed.append(f))
        out = tmp_path / "f.png"
        with caplog.at_level(logging.INFO):
            save_figure(_fig_stub(recorder), out)
        assert recorder["adjust"] == {"left": 0, "right": 1}  # 标题水平居中（与 log_figure 同源）
        assert recorder["set_dpi"] == DPI
        assert recorder["savefig_path"] == out
        assert recorder["savefig_kwargs"] == {"dpi": DPI, "bbox_inches": "tight"}
        assert len(closed) == 1
        assert any(r.message.startswith("Saved:") for r in caplog.records)

    def test_close_still_runs_when_savefig_raises(self, tmp_path, monkeypatch):
        """savefig 抛错仍闭图（#224 P3：finally 分支零覆盖）——异常透传 + 图不泄漏"""
        from mflowy.utils import plot as plot_mod

        closed = []
        monkeypatch.setattr(plot_mod.plt, "close", lambda f: closed.append(f))
        boom = SimpleNamespace(
            subplots_adjust=lambda **k: None,
            set_dpi=lambda d: None,
            savefig=lambda path, **k: (_ for _ in ()).throw(RuntimeError("disk full")),
        )
        with pytest.raises(RuntimeError, match="disk full"):
            save_figure(boom, tmp_path / "f.png")
        assert closed == [boom]  # 异常路径图照样闭（#92 泄漏防线对错误路径同样成立）


class TestApplyFontGroup:
    """字体组全局设置单源（#256）：env > settings.env > 缺省；未知值 fail-loud。"""

    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path, monkeypatch):
        """HOME 与 env 变量隔离（settings 经 HOME 定位；rcPointer 断言前清污染）。"""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv(ENV_PLOT_FONT_GROUP, raising=False)

    def test_default_when_unconfigured(self):
        apply_font_group()
        assert plt.rcParams["font.family"] == SANS_SERIF

    def test_env_var_wins(self, monkeypatch):
        monkeypatch.setenv(ENV_PLOT_FONT_GROUP, "times_songti")
        apply_font_group()
        assert plt.rcParams["font.family"] == SERIF

    def test_settings_env_key_respected(self, tmp_path):
        (tmp_path / ".mflowy").mkdir()
        (tmp_path / ".mflowy" / "settings.json").write_text(
            json.dumps({"env": {ENV_PLOT_FONT_GROUP: "times_songti"}}), encoding="utf-8"
        )
        apply_font_group()
        assert plt.rcParams["font.family"] == SERIF

    def test_env_var_overrides_settings(self, tmp_path, monkeypatch):
        (tmp_path / ".mflowy").mkdir()
        (tmp_path / ".mflowy" / "settings.json").write_text(
            json.dumps({"env": {ENV_PLOT_FONT_GROUP: "times_songti"}}), encoding="utf-8"
        )
        monkeypatch.setenv(ENV_PLOT_FONT_GROUP, "arial_heiti")
        apply_font_group()
        assert plt.rcParams["font.family"] == SANS_SERIF

    def test_unknown_value_fail_loud(self, monkeypatch):
        monkeypatch.setenv(ENV_PLOT_FONT_GROUP, "times")  # 旧静默回退路径（写错值）
        with pytest.raises(ValueError, match=r"候选.*arial_heiti"):
            apply_font_group()

    @pytest.mark.parametrize("bad", [42, "arial_heiti", ["arial_heiti"]])
    def test_non_dict_env_key_fails_loud(self, tmp_path, bad):
        """env 键不是对象：按未配置处理会让用户写进 settings 的字体设置静默失效——fail-loud（#268）。

        报错带文件路径：与另两处值校验（telemetry / job_provider）同一形状，指向真正的出处。"""
        (tmp_path / ".mflowy").mkdir()
        (tmp_path / ".mflowy" / "settings.json").write_text(json.dumps({"env": bad}), encoding="utf-8")
        with pytest.raises(ValueError, match=r"env.*对象") as excinfo:
            apply_font_group()
        assert str(tmp_path / ".mflowy" / "settings.json") in str(excinfo.value)

    def test_null_env_key_fails_loud(self, tmp_path):
        """env 键显式为 null 不是对象：fail-loud（裁定只对 job_provider 说了「null 等同未配置」）。"""
        (tmp_path / ".mflowy").mkdir()
        (tmp_path / ".mflowy" / "settings.json").write_text(json.dumps({"env": None}), encoding="utf-8")
        with pytest.raises(ValueError, match=r"env.*对象"):
            apply_font_group()
