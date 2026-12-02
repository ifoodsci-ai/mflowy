"""节点键单源（红线 2，#291）：寻址名 ``组名__节点名`` 的构造 / 逆拆 / 归组判定只住 ``driver/config.py``
（``node_key`` / ``split_node_key`` / ``in_namespace``）——packages/ 非测试代码不得手拼 ``__`` 分隔符。

手拼的代价：分隔符约定改一处漏一片（组名与节点名两侧皆可含 ``_``，连接处无歧义靠的就是只有一处定义）。
#291 实测清账前的存量：model 域 8 处、data 域 3 处、driver 1 处、字面前缀匹配 3 处。"""

import pathlib
import re

ROOT = pathlib.Path(__file__).parent.parent
SOURCE_ROOTS = [
    *sorted((ROOT / "packages").glob("*/mflowy")),
    *sorted((ROOT / "packages/builtin_plugins").glob("*/mflowy")),
]
SINGLE_SOURCE = (ROOT / "packages/driver/mflowy/driver/config.py").relative_to(ROOT).as_posix()

# 手拼形态 → 正则（逐行匹配）
PATTERNS = {
    "f-string 拼键（字面组名）": re.compile(r"""f["'][a-z_]+__\{"""),
    "f-string 拼键（变量组名）": re.compile(r"""f["']\{[a-z_]+\}__\{"""),
    "f-string 内拼键": re.compile(r"""['"][a-z_]+__\{"""),
    "字面前缀匹配": re.compile(r"""startswith\(\s*["'][a-z_]+__["']"""),
    "SQL 前缀通配": re.compile(r"""LIKE\s+'[a-z_]+__%'"""),
    "手写逆拆": re.compile(r"""\.(?:r?partition|split)\(\s*["']__["']"""),
    "分隔符串拼接": re.compile(r"""\+?\=\s*["']__["']\s*\+|\+\s*["']__["']\s*\+"""),
}

# 不是节点键的 ``__``：按代码片段豁免并写明是什么（片段不再出现即须删豁免——见 test_exemptions_still_apply）
NOT_NODE_KEYS = {
    'col.removeprefix("y_proba_").split("__", 1)': "列名 y_proba_<target>__<class> 的拆分——概率表的列命名分隔符，不是寻址名",
}


def _source_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for root in SOURCE_ROOTS:
        files += sorted(py for py in root.rglob("*.py") if py.relative_to(ROOT).as_posix() != SINGLE_SOURCE)
    assert files, "源码根缺失——扫描面为空即门失效"
    return files


def test_no_hand_built_node_keys_outside_the_single_source():
    offenders: list[str] = []
    for py in _source_files():
        rel = py.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if any(snippet in line for snippet in NOT_NODE_KEYS):
                continue
            for name, pattern in PATTERNS.items():
                if pattern.search(line):
                    offenders.append(f"{rel}:{lineno} [{name}] {line.strip()[:90]}")
    assert not offenders, (
        "手拼节点键（红线 2：寻址名只经 driver/config.py 的 node_key / split_node_key / in_namespace）——"
        + "; ".join(offenders)
    )


def test_exemptions_still_apply():
    """豁免面不膨胀：每条豁免片段须仍在源码里（已改走单源即删豁免），且须写明理由。"""
    corpus = "\n".join(py.read_text(encoding="utf-8") for py in _source_files())
    stale = [snippet for snippet, why in NOT_NODE_KEYS.items() if snippet not in corpus or not why]
    assert not stale, f"豁免片段已不在源码里（或没写理由）——删除该条豁免：{stale}"


def test_in_namespace_is_the_inverse_of_node_key():
    """``in_namespace`` = ``split_node_key`` 的谓词形（归组判定不手写前缀）。"""
    from mflowy.driver.config import in_namespace, node_key, split_node_key

    assert in_namespace(node_key("model", "XGB"), "model")
    assert not in_namespace(node_key("model", "XGB"), "x_transformer")
    assert in_namespace("predict", "")  # 非归组裸名的 namespace 就是空串
    assert not in_namespace("predict", "model")
    assert not in_namespace("", "model")
    # 节点名含 ``__`` 是病理（寻址按 rpartition 取末段，discover 对键歧义另有防线）——不在往返面
    for ns, name in (
        ("model", "random_forest"),
        ("", "bare"),
        ("clean", "drop_cols"),
        ("x_transformer", "onehot_encoder"),
    ):
        assert split_node_key(node_key(ns, name)) == (ns, name)
