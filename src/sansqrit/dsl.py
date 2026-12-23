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

_STRING = re.compile(r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')""")
_TOKENS = {mark: re.compile(_STRING.pattern + r"|[()\[\]{}]|" + re.escape(mark)) for mark in ("#", ",", ";", "=", "|>")}  # strings, brackets, mark
_WORDS = {"true": "True", "false": "False", "null": "None"}
_BLOCK_HEAD = re.compile(r"(simulate|if|for|while|else)\b|fn\s+[A-Za-z_]\w*\s*\(")


def _strip_comment(line: str) -> str:
    if "#" in line:
        for m in _TOKENS["#"].finditer(line):
            if m.group() == "#":
                return line[:m.start()]
    return line


def _top_level(text: str, mark: str):
    """Positions of ``mark`` outside strings and brackets."""
    depth = 0
    if mark in text:
        for m in _TOKENS[mark].finditer(text):
            found = m.group()
            if found in "([{":
                depth += 1
            elif found in ")]}":
                depth -= 1
            elif depth == 0 and found == mark:
                yield m.start()


def _split_top(text: str, mark: str) -> list[str]:
    out, start = [], 0
    for at in _top_level(text, mark):
        out.append(text[start:at])
        start = at + len(mark)
    return out + [text[start:]]


def _convert_pipeline(text: str) -> str:
    """Rewrite ``a |> f |> g`` at every bracket level. The pipe binds more loosely than any other operator."""
    if "|>" not in text:
        return text
    pieces = _split_top(text, ",")
    if len(pieces) > 1:
        return ",".join(_convert_pipeline(p) for p in pieces)
    lead = re.match(r"\s*(?:[A-Za-z_]\w*\s*=(?!=)\s*)?(?:lambda\b[^:]*:)?\s*", text).group()  # keyword argument or lambda head
    parts = _split_top(text[len(lead):], "|>")
    for k, part in enumerate(parts):  # brackets inside each part
        done, depth, start = [], 0, 0
        for at, ch in _brackets(part):
            if ch in "([{":
                depth += 1
                if depth == 1:
                    done.append(part[start:at + 1])
                    start = at + 1
            else:
                depth -= 1
                if depth == 0:
                    done.append(_convert_pipeline(part[start:at]))
                    start = at
        parts[k] = "".join(done) + part[start:]
    value = parts[0]
    for stage in parts[1:]:
        value = f"__pipe__({value.strip()}, {stage.strip()})"
    return lead + value


def _brackets(text: str):
    for m in _TOKENS["#"].finditer(text):
        if m.group() in {"(", ")", "[", "]", "{", "}"}:
            yield m.start(), m.group()


def _convert_expr(expr: str) -> str:
    """Convert literals, ``fn(x) => ...`` and pipelines. The contents of strings are never touched."""
    strings: list[str] = []

    def hide(m):
        strings.append(m.group())
        return f'"{len(strings) - 1}"'
    text = _STRING.sub(hide, expr)
    text = re.sub(r"\b(true|false|null)\b", lambda m: _WORDS[m.group()], text)
    text = re.sub(r"\bfn\s*\(([^)]*)\)\s*=>\s*", r"lambda \1: ", text)
    text = _convert_pipeline(text)
    return re.sub(r'"(\d+)"', lambda m: strings[int(m.group(1))], text)


def _assignment(line: str) -> tuple[str, str] | None:
    """Split ``left = right`` or ``left += right`` at the first top-level assignment; None for other statements."""
    for at in _top_level(line, "="):
        if line[at - 1:at] not in {"=", "!", "<", ">", ":"} and line[at + 1:at + 2] not in {"=", ">"}:
            cut = at
            while cut and line[cut - 1] in "+-*/%&|^":
                cut -= 1
            return line[:cut].rstrip() + " " + line[cut:at + 1], line[at + 1:].strip()
    return None


def _pieces(line: str) -> list[str]:
    """Break a one-line block such as ``if a { H(0); X(1) } else { Z(0) }`` into lines; return other lines unchanged."""
    if not line.endswith("}"):
        return [line]
    lead = re.match(r"(?:\}\s*)*", line).group()
    rest = line[len(lead):]
    if not rest.endswith("}") or not _BLOCK_HEAD.match(rest):
        return [line]
    out, start, groups, opened = [lead.strip()] if lead else [], 0, [], None
    for at, ch in _brackets(rest):  # top-level brace groups
        if ch == "{" and opened is None:
            opened, depth = at, 0
        if opened is not None:
            depth += (ch == "{") - (ch == "}")
            if depth == 0 and ch == "}":
                groups.append((opened, at))
                opened = None
    if opened is not None:
        return [line]
    blocks = [(a, e) for a, e in groups if not rest[e + 1:].strip() or re.match(r"\s*(else\b|\})", rest[e + 1:])]
    if not blocks or rest[blocks[-1][1] + 1:].strip():
        return [line]
    for a, e in blocks:
        out.append(rest[start:a].strip() + " {")
        for statement in _split_top(rest[a + 1:e], ";"):
            if statement.strip():
                out += _pieces(statement.strip())
        out.append("}")
        start = e + 1
    return out


def translate(source: str, *, filename: str = "<sansqrit>", line_map: list[int] | None = None) -> str:
    """Translate Sansqrit DSL source to Python source. ``line_map`` receives the source line of every line of the result."""
    py_lines: list[str] = [f"# Translated from {filename}"]
    origin = [1]
    indent = 0

    lines = ((raw_no, piece) for raw_no, raw in enumerate(source.splitlines(), start=1) for piece in _pieces(_strip_comment(raw).strip()))
    for raw_no, line in lines:
        if not line:
            continue
        while line.startswith("}"):
            if py_lines[-1].endswith(":") and py_lines[-1].startswith("    " * max(0, indent - 1)) and indent:
                py_lines.append("    " * indent + "pass")  # an empty block
                origin.append(raw_no)
            indent = max(0, indent - 1)
            line = line[1:].strip()
        if not line:
            continue
        opens = line.endswith("{")
        if opens:
            line = line[:-1].rstrip()
        # Leading DSL forms.
        if line.startswith(("let ", "const ")):
            line = line.split(None, 1)[1]
        if line.startswith("fn "):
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
            line = "elif " + _convert_expr(line[8:].strip()) + ":"
            opens = False
        elif line == "else":
            line = "else:"
            opens = False
        elif line.startswith(("if ", "for ", "while ")):
            word, rest = line.split(None, 1)
            loop = re.match(r"(.+?)\s+in\s+(.+)$", rest) if word == "for" else None
            line = f"{word} {loop.group(1)} in {_convert_expr(loop.group(2))}:" if loop else f"{word} {_convert_expr(rest)}:"
            opens = False
        elif opens:
            # Keep Python's def/class/try compatibility if users write it.
            line = _convert_expr(line) + ":"
            opens = False
        elif line.startswith("return "):
            line = "return " + _convert_expr(line[7:].strip())
        elif converted := _assignment(line):
            line = f"{converted[0]} {_convert_expr(converted[1])}"
        else:
            line = _convert_expr(line)
        if line.endswith(":") and line.startswith(("elif ", "else:")):
            # A previous leading '}' already dedented us for else/elif.
            pass
        py_lines.append("    " * indent + line)
        origin.append(raw_no)
        if line.endswith(":"):
            indent += 1
    if line_map is not None:
        line_map[:] = origin
    return "\n".join(py_lines) + "\n"


def source_lines(tree, line_map: list[int]):
    """Give every node of a translated program the line it has in the ``.sq`` text, so that messages point there."""
    import ast
    at = lambda n: line_map[min(n, len(line_map)) - 1]
    for node in ast.walk(tree):
        if getattr(node, "lineno", None):
            node.lineno = at(node.lineno)
            if getattr(node, "end_lineno", None):
                node.end_lineno = at(node.end_lineno)
    return tree


def run_code(source: str, *, filename: str = "<sansqrit>", env: dict[str, Any] | None = None) -> dict[str, Any]:
    env = make_globals() if env is None else env
    import ast
    lines: list[int] = []
    py = translate(source, filename=filename, line_map=lines)
    guard_translated(py, filename)
    env["__translated_python__"] = py
    try:
        tree = ast.parse(py, filename=filename)
    except SyntaxError as exc:
        if exc.lineno:
            exc.lineno = exc.end_lineno = lines[min(exc.lineno, len(lines)) - 1]
        raise
    exec(compile(source_lines(tree, lines), filename, "exec"), env, env)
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
