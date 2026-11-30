"""错误回显前缀单源（#288）：``Error:`` 前缀只由 runner 回显加，异常文案自身不带。

``runner._print_error`` 统一打 ``Error: {e}``；异常文案若自带 ``Error: `` / ``错误: `` 前缀，CLI 就是
``Error: Error: …`` / ``Error: 错误: …``。文案只描述事实——本测静态扫 ``packages/`` 非测试代码里
``raise X("…")`` 的首个文案实参（含 f-string / 拼接串的首段字面量）。"""

import ast
import pathlib

ROOT = pathlib.Path(__file__).parent.parent
_PREFIXES = ("Error:", "Error：", "错误:", "错误：")


def _leading_literals(node: ast.AST) -> list[str]:
    """raise 调用的文案实参里「开头那段」字面量：str 常量 / f-string 与隐式拼接的首个 Constant 片。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        head = node.values[0] if node.values else None
        if isinstance(head, ast.Constant) and isinstance(head.value, str):
            return [head.value]
    return []


def test_raised_messages_carry_no_echo_prefix():
    offenders: list[str] = []
    for py in sorted((ROOT / "packages").rglob("*.py")):
        if "tests" in py.relative_to(ROOT / "packages").parts:
            continue
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call):
                continue
            for arg in (node.exc.args, [kw.value for kw in node.exc.keywords]):
                for value in arg:
                    for text in _leading_literals(value):
                        if text.startswith(_PREFIXES):
                            offenders.append(f"{py.relative_to(ROOT)}:{node.lineno} {text[:40]!r}")
    assert not offenders, (
        "异常文案自带回显前缀（CLI 会显示 Error: Error: …）——去掉文案里的前缀，前缀归 runner 单源: "
        + "; ".join(offenders)
    )
