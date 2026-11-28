"""示例 YAML 反漂移门（#73 决议，B3 根治机制）：examples/ 下的示例 YAML 与 e2e 步骤片段
全量过 validate_modeling_steps——编译即校验（词表 miss/拓扑序/参数边类型门全 fail-loud）。

B3 根因：BREAKING 改词表后示例面无机器反馈——示例从此作为契约被套件钉住
（照示例复现 = 必须可用）。修复前本用例以存量漂移自证红（见 #73 验收标准 1）。

e2e 步骤片段（``examples/<task>/e2e/*.yaml``，CLI 测试参数单源件）同受此门：``e2e_mock``
层的 provider / 会话替身从不编译片段，不受此门则词表漂移要到 ``make e2e``（人肉门）才暴露。
"""

import pathlib

import pytest

ROOT = pathlib.Path(__file__).parent.parent
EXAMPLES = ROOT / "examples"
YAMLS = sorted(EXAMPLES.glob("*/*.yaml"))
FRAGMENTS = sorted(EXAMPLES.glob("*/e2e/*.yaml"))


@pytest.fixture(scope="module")
def validate():
    from mflowy.model.tools import validate_modeling_steps

    return validate_modeling_steps


@pytest.mark.parametrize("yaml_path", YAMLS, ids=lambda p: p.parent.name)
def test_example_yaml_passes_validate(yaml_path, validate):
    """每个示例 YAML 都是合法 modeling_steps 片段（当前词表下可编译）。"""
    report = validate(yaml_path.read_text(encoding="utf-8"))
    assert report.get("valid"), f"{yaml_path.relative_to(ROOT)}: {report.get('error')}"


@pytest.mark.parametrize("fragment", FRAGMENTS, ids=lambda p: f"{p.parents[1].name}/e2e/{p.name}")
def test_e2e_step_fragment_passes_validate(fragment, validate, e2e_steps):
    """e2e 单源件里的建模步骤片段可编译：``{examples_dir}`` 寻址占位符经根 conftest 的
    ``e2e_steps`` 替换后再过（与真跑用例同一读法）。"""
    report = validate(e2e_steps(fragment.parents[1].name, fragment.stem))
    assert report.get("valid"), f"{fragment.relative_to(ROOT)}: {report.get('error')}"


def test_examples_discovered():
    """守门本身有效：至少 8 个示例 YAML 在遍历面内（防 glob 失效静默空转）。"""
    assert len(YAMLS) >= 8, f"示例 YAML 遍历数异常: {len(YAMLS)}"


def test_e2e_step_fragments_discovered():
    """守门本身有效：e2e 步骤片段在遍历面内（防 glob 失效静默空转）。"""
    assert len(FRAGMENTS) >= 1, f"e2e 步骤片段遍历数异常: {len(FRAGMENTS)}"
