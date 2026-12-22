"""Sansqrit source translator and runner.

The Python implementation intentionally uses a Python-like subset with braces so
scientists can write compact scripts while keeping the runtime easy to inspect.
The translator is not a security sandbox. Run only trusted Sansqrit programs.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .errors import SansqritSyntaxError
from .runtime import make_globals

_LAMBDA_RE = re.compile(r"fn\s*\(([^)]*)\)\s*=>\s*([^,\)\]\}\n]+(?:\([^\n]*\))?)")


def _replace_words_outside_strings(line: str) -> str:
    # Lightweight replacements for DSL literals.
    out = []
    i = 0
    in_str: str | None = None
    while i < len(line):
        ch = line[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < len(line):
                i += 1; out.append(line[i])
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in {'"', "'"}:
            in_str = ch
            out.append(ch); i += 1; continue
        if line.startswith("true", i) and (i == 0 or not line[i-1].isalnum()) and (i+4 == len(line) or not line[i+4].isalnum()):
            out.append("True"); i += 4; continue
        if line.startswith("false", i) and (i == 0 or not line[i-1].isalnum()) and (i+5 == len(line) or not line[i+5].isalnum()):
            out.append("False"); i += 5; continue
        if line.startswith("null", i) and (i == 0 or not line[i-1].isalnum()) and (i+4 == len(line) or not line[i+4].isalnum()):
            out.append("None"); i += 4; continue
        out.append(ch); i += 1
    return "".join(out)


def _strip_comment(line: str) -> str:
    in_str: str | None = None
    for i, ch in enumerate(line):
        if in_str:
            if ch == "\\":
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in {'"', "'"}:
                in_str = ch
            elif ch == "#":
                return line[:i]
    return line


def _convert_lambda(expr: str) -> str:
    # Repeatedly convert fn(x) => x*x to lambda x: x*x in expressions.
    prev = None
    while prev != expr:
        prev = expr
        expr = re.sub(r"fn\s*\(([^)]*)\)\s*=>\s*([^,\)\]\}\n]+)", r"lambda \1: \2", expr)
    return expr


def _convert_pipeline(expr: str) -> str:
    if "|>" not in expr:
        return expr
    parts = [p.strip() for p in expr.split("|>")]
    value = parts[0]
    for stage in parts[1:]:
        value = f"__pipe__({value}, {stage})"
    return value


def _convert_expr(expr: str) -> str:
    expr = _replace_words_outside_strings(expr)
    expr = _convert_lambda(expr)
    expr = _convert_pipeline(expr)
    return expr


def translate(source: str, *, filename: str = "<sansqrit>") -> str:
    """Translate Sansqrit DSL source to Python source."""
    py_lines: list[str] = [f"# Translated from {filename}"]
    indent = 0
    pending_dedent_for_else = False

    for raw_no, raw in enumerate(source.splitlines(), start=1):
        line = _strip_comment(raw).strip()
        if not line:
            continue
        while line.startswith("}"):
            indent = max(0, indent - 1)
            line = line[1:].strip()
        if not line:
            continue
        opens = line.endswith("{")
        if opens:
            line = line[:-1].rstrip()
        # Leading DSL forms.
        if line.startswith("let "):
            line = line[4:].strip()
        elif line.startswith("const "):
            line = line[6:].strip()
        elif line.startswith("fn "):
            m = re.match(r"fn\s+([A-Za-z_]\w*)\s*\((.*)\)(?:\s*->\s*[^\s{]+)?\s*$", line)
            if not m:
                raise SansqritSyntaxError(f"{filename}:{raw_no}: invalid function declaration")
            line = f"def {m.group(1)}({m.group(2)}):"
            opens = False
        elif line.startswith("simulate"):
            m = re.match(r"simulate(?:\((.*)\))?$", line)
            if not m:
                raise SansqritSyntaxError(f"{filename}:{raw_no}: invalid simulate block")
            args = _convert_expr(m.group(1) or "")
            line = f"with simulate({args}) as __engine__:"
            opens = False
        elif line.startswith("shard "):
            m = re.match(r"shard\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\.\.\s*(\d+)\s*\]$", line)
            if not m:
                raise SansqritSyntaxError(f"{filename}:{raw_no}: invalid shard declaration; use shard name [start..end]")
            line = f'{m.group(1)} = shard("{m.group(1)}", {m.group(2)}, {m.group(3)})'
            opens = False
        elif line.startswith("apply "):
            m = re.match(r"apply\s+([A-Za-z_]\w*)\s+on\s+(.+)$", line)
            if not m:
                raise SansqritSyntaxError(f"{filename}:{raw_no}: invalid apply statement; use apply H on block")
            gate = m.group(1)
            rest = m.group(2).strip()
            rest = re.sub(r"\s+bridge_mode\s*=\s*[A-Za-z_]\w*", "", rest).strip()
            if re.match(r"^[A-Za-z_]\w*$", rest):
                line = f'apply_block("{gate}", {rest})'
            else:
                line = f'{gate}({rest})'
            opens = False
        elif line.startswith("else if "):
            line = "elif " + line[8:].strip() + ":"
            opens = False
        elif line == "else":
            line = "else:"
            opens = False
        elif line.startswith(("if ", "for ", "while ")):
            line = _convert_expr(line) + ":"
            opens = False
        else:
            # Keep Python's def/class/try compatibility if users write it.
            line = _convert_expr(line)
            if opens:
                line = line + ":"
                opens = False
        # Convert assignment RHS and return expressions for pipelines/lambdas.
        if not line.lstrip().startswith(("if ", "for ", "while ", "elif ", "with ", "def ", "else:")):
            if line.startswith("return "):
                line = "return " + _convert_expr(line[7:].strip())
            elif "=" in line and not any(op in line for op in ["==", "!=", "<=", ">="]):
                left, right = line.split("=", 1)
                line = left.rstrip() + " = " + _convert_expr(right.strip())
        if line.endswith(":") and line.startswith(("elif ", "else:")):
            # A previous leading '}' already dedented us for else/elif.
            pass
        py_lines.append("    " * indent + line)
        if line.endswith(":"):
            indent += 1
    return "\n".join(py_lines) + "\n"


def run_code(source: str, *, filename: str = "<sansqrit>", env: dict[str, Any] | None = None) -> dict[str, Any]:
    env = make_globals() if env is None else env
    py = translate(source, filename=filename)
    guard_translated(py, filename)
    env["__translated_python__"] = py
    exec(compile(py, filename, "exec"), env, env)
    return env


_ALLOWED_DUNDERS = {"__engine__", "__pipe__"}
_BLOCKED_NAMES = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "globals", "locals",
                  "vars", "breakpoint", "input", "exit", "quit", "help", "memoryview", "__builtins__"}
# Public attribute names that lead from ordinary values to interpreter frames, native memory or files. ``format`` is here
# because a format string can read any attribute of its arguments, underscore names included.
_BLOCKED_ATTRIBUTES = {"gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "cr_origin", "ag_frame", "ag_code", "ag_await",
                       "f_back", "f_builtins", "f_code", "f_globals", "f_locals", "tb_frame", "tb_next", "with_traceback",
                       "format", "format_map", "tofile", "dump", "ctypes", "modules"}


def guard_translated(py: str, filename: str = "<sansqrit>") -> None:
    """Refuse translated programs that reach outside the Sansqrit language (2.0.0a2 security fix).

    The 0.3 translator turns .sq source into Python. Before 2.0.0a2 a line such as
    ``__import__('os').system(...)`` ran on the host. Programs may not import modules, use names or attributes that
    start with an underscore (other than the translator's own ``__engine__`` and ``__pipe__``), or touch the
    built-ins that open files or evaluate code. File access goes through the workspace-confined helpers instead.
    This is a language guard, not a process sandbox. Run untrusted programs with ``isolation_a22.run_isolated``, and in a
    container if they come from the internet.
    """
    import ast
    from .errors import SecurityError
    try:
        tree = ast.parse(py, filename=filename)
    except SyntaxError:
        return  # compile() reports the syntax error with the usual message
    for node in ast.walk(tree):
        bad = None
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bad = "import statements"
        elif isinstance(node, ast.Name) and ((node.id.startswith("_") and node.id not in _ALLOWED_DUNDERS)
                                             or node.id in _BLOCKED_NAMES):
            bad = f"the name {node.id!r}"
        elif isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in _BLOCKED_ATTRIBUTES):
            bad = f"the attribute {node.attr!r}"
        elif isinstance(node, ast.MatchClass) and any(a.startswith("_") or a in _BLOCKED_ATTRIBUTES for a in node.kwd_attrs):
            bad = "attribute patterns on internal names"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bad = "global/nonlocal statements"
        if bad:
            line = getattr(node, "lineno", "?")
            raise SecurityError(f"{filename}: line {line} of the translated program uses {bad}, which .sq programs "
                                f"may not use", code="SQ-703",
                                remediation="Use Sansqrit built-ins; read and write files with read_file/write_file, "
                                            "and build text with f-strings or str().")


def run_file(path: str | Path, *, env: dict[str, Any] | None = None) -> dict[str, Any]:
    p = Path(path)
    return run_code(p.read_text(encoding="utf-8"), filename=str(p), env=env)
