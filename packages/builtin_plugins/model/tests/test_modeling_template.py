"""modeling 模板契约（#289 裁定：机器面不数步数，多模型对比图由调用方显式开）。

模板末尾的 ``{% if multi_model %}`` 门控包着 7 个多模型对比图节点。此前的判据 ``count_model_steps`` 读的是
已退役的 ``namespace`` 配置键——对一切合法输入恒 0，门控自 2026-10-17 起从未触发；缺省描述却承诺
「多模型时叠加对比图」。裁定：调用方本来就要传 ``modeling_steps``，自己知道里面有几个 model 步——
``multi_model`` 是 ``modeling`` 工具（与 ``validate_modeling_steps`` 预览）的显式参数，参数描述负责指导
（含「续跑 / prune 时命中的步会变 loader、对比图分不清模型」的提醒）；机器面不做计数，
``count_model_steps`` 退役且不得复活。多模型对比另有会话面（``draw_taylor_diagram`` +
``modeling_report_skeleton``）。
"""

import yaml
from mflowy.model.templates import MODELING_TEMPLATE
from mflowy.model.tools import validate_modeling_steps
from mflowy.utils.jinja import get_yaml_template_env

_TWO_MODEL_STEPS = """\
- load__file:
    name: 导入
    params:
      file_path: {csv}

- x_y:
    name: 划分目标
    params:
      target: y

- cv__split:
    name: 划分

- model__RF:
    name: 模型甲

- model__XGB:
    name: 模型乙
"""
_USER_KEYS = ["load__file", "x_y", "cv__split", "model__RF", "model__XGB"]
_PLOT_KEYS = [
    "plot__prediction_scatter",
    "plot__confusion_matrix",
    "plot__taylor_diagram",
    "plot__bland_altman",
    "plot__roc_curve",
    "plot__pr_curve",
    "plot__calibration_curve",
]


def _render(**env) -> dict:
    """与 Builder 同一渲染路径（yaml 模板环境单源，StrictUndefined——``multi_model`` 须显式给，缺省同工具
    缺省 False）；渲染后即解析，不编译（节点可用性不在本测面）。"""
    template = get_yaml_template_env(MODELING_TEMPLATE).from_string(
        source=MODELING_TEMPLATE.read_text(encoding="utf-8")
    )
    return yaml.safe_load(template.render(**{"multi_model": False, **env}))


def _flow_keys(document: dict) -> list[str]:
    return [next(iter(step)) for step in document["flow"]]


def test_template_renders_exactly_the_user_steps_by_default():
    """两个 model 步的片段、不开 multi_model：flow 恰为用户的 5 步——机器面不替调用方追加任何节点。"""
    document = _render(name="n", description="d", modeling_steps=_TWO_MODEL_STEPS.format(csv="/data/never.csv"))
    assert _flow_keys(document) == _USER_KEYS


def test_multi_model_appends_the_seven_comparison_plots():
    """multi_model=true：7 个对比图节点接在用户步骤之后（顺序固定），用户步骤原样在前。"""
    document = _render(
        name="n", description="d", modeling_steps=_TWO_MODEL_STEPS.format(csv="/data/never.csv"), multi_model=True
    )
    assert _flow_keys(document) == [*_USER_KEYS, *_PLOT_KEYS]


def test_multi_model_false_renders_like_default():
    """显式 false 与不传逐字相同。"""
    base = _render(name="n", description="d", modeling_steps=_TWO_MODEL_STEPS.format(csv="/data/never.csv"))
    assert (
        _render(
            name="n", description="d", modeling_steps=_TWO_MODEL_STEPS.format(csv="/data/never.csv"), multi_model=False
        )
        == base
    )


def test_default_description_makes_no_comparison_plot_promise():
    """缺省描述只陈述现行链路，不写「多模型时叠加对比图」（对比图是调用方显式开的，不是模板的缺省承诺）。"""
    description = _render(name="n", modeling_steps=_TWO_MODEL_STEPS.format(csv="/data/never.csv"))["description"]
    assert "叠加对比图" not in description
    assert "model" in description  # 链路叙述仍在


def test_count_model_steps_retired():
    """机器面不做计数：不留一个恒 0 或会判错的判据给后人复用（裁定：调用方按自己的 modeling_steps 判断）。"""
    import mflowy.model.templates as templates

    assert not hasattr(templates, "count_model_steps")


def test_single_model_flow_unchanged():
    """单模型片段照旧：flow 恰为用户步骤。"""
    single = _TWO_MODEL_STEPS.replace("- model__XGB:\n    name: 模型乙\n", "")
    document = _render(name="n", description="d", modeling_steps=single.format(csv="/data/never.csv"))
    assert _flow_keys(document) == _USER_KEYS[:-1]


def test_validate_preview_shows_comparison_plots_only_when_asked(tmp_path):
    """validate_modeling_steps 与 modeling 同参同模板：预览图里对比图节点随 multi_model 出现 / 消失。"""
    csv = tmp_path / "tiny.csv"
    csv.write_text("y\n1\n2\n3\n4\n", encoding="utf-8")  # compile 期只解析引用，不读盘
    steps = _TWO_MODEL_STEPS.format(csv=csv)

    off = validate_modeling_steps(steps)
    on = validate_modeling_steps(steps, multi_model=True)

    assert off["valid"] is True and on["valid"] is True
    assert "plot__taylor_diagram" not in off["graph"]
    assert "plot__taylor_diagram" in on["graph"]
