"""建模域模板常量 + 步骤片段门（tools 与 job_provider 共用）。

modeling 模板包装用户步骤；末尾的 7 个多模型对比图节点由调用方显式开（``multi_model``——
``modeling`` 工具 / ``validate_modeling_steps`` 预览的参数，参数描述负责指导）。机器面不数步数
（#289 裁定）：此前的判据 ``count_model_steps`` 读已退役的配置键、恒 0、从未触发，已退役且不得复活——
调用方本来就要传 ``modeling_steps``，自己知道里面有几个 model 步。
"""

from __future__ import annotations

from pathlib import Path

import yaml

TEMPLATES_DIR = Path(__file__).parent / "templates"
MODELING_TEMPLATE = TEMPLATES_DIR / "modeling.yaml.j2"
HYPERPARAMETERS_SEARCH_TEMPLATE = TEMPLATES_DIR / "hyperparameters_search.yaml.j2"
EXPLANATION_TEMPLATE = TEMPLATES_DIR / "explanation.yaml.j2"
PREDICT_TEMPLATE = TEMPLATES_DIR / "predict.yaml.j2"


def parse_steps_fragment(steps_text: str) -> list:
    """步骤片段门（单一谓词，#83）：yaml 明文 → 顶层步骤列表。

    形状不符（空明文 / 顶层 mapping 完整文档 / 非列表）raise ValueError 带
    修复指引（name/description/flow 外壳由建模模板自动包装）。预检面
    （validate_modeling_steps）与提交侧（LocalJobProvider._require_steps）共享
    本谓词——包装差异（``valid=False`` 结构化返回 vs raise fail-loud）留在各自面。
    """
    if not steps_text or not steps_text.strip():
        raise ValueError("modeling_steps 明文为空——须为顶层步骤列表片段（- name: 开头）")
    parsed = yaml.safe_load(steps_text)
    if isinstance(parsed, dict):
        raise ValueError(
            "modeling_steps 须为顶层步骤列表片段（- name: 开头的 YAML list）——"
            "name/description/flow 外壳由建模模板自动包装，请剔除顶层外壳键"
        )
    if not isinstance(parsed, list):
        raise ValueError("modeling_steps 须为顶层步骤列表片段（- name: 开头的 YAML list）")
    return parsed
