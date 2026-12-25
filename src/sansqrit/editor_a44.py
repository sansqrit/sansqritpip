"""Editor support for ``.sq`` files: problems with their places, and go to definition (V2-184).

    check_source(text)                       # [{"line", "start", "end", "code", "message", "severity"}], counted from 0
    find_definition(text, line, character)   # {"line", "start", "end"} or None
    python -m sansqrit.editor_a44 check file.sq
    python -m sansqrit.editor_a44 install-extension <VS Code extensions folder>/sansqrit.sansqrit-sq-0.1.0

The program is read, never run. Reported are: text that cannot be translated, language-guard violations, qubit indexes
outside their register or simulation, the same qubit twice in one gate, a wrong number of arguments, and names (angles and
other parameters) that have no value. An index is checked when it follows from whole numbers, constants and ``range`` loops;
others are left to the run. A clean result therefore does not mean that the program will run without error.
"""
from __future__ import annotations

import ast
import builtins
import inspect
import itertools
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from .dsl import _STRING, guard_translated, translate
from .errors import ResourceLimitExceeded, SecurityError, ValidationError
from .runtime import make_globals

__all__ = ["check_source", "find_definition", "install_extension"]

_MAX_CHARACTERS = 1_000_000
_GATES = ("I X Y Z H S Sdg T Tdg SX SXdg Rx Ry Rz Phase U1 U2 U3 CNOT CX CZ CY CH CSX SWAP iSWAP SqrtSWAP fSWAP DCX CRx CRy CRz "
          "CP CU RXX RYY RZZ RZX ECR MS Toffoli CCX Fredkin CSWAP CCZ MCX MCZ C3X C4X").split()
_ANGLE_NAMES = {"theta", "phi", "lam"}


def _signatures() -> dict[str, tuple[int | None, int]]:
    """gate name -> (number of qubits or None for any, number of angles), read from the functions the language calls."""
    env, out = make_globals(), {}
    for name in _GATES:
        parameters = list(inspect.signature(env[name]).parameters.values())
        if any(p.kind == p.VAR_POSITIONAL for p in parameters):
            out[name] = (None, 0)
        else:
            angles = sum(p.name in _ANGLE_NAMES for p in parameters)
            out[name] = (len(parameters) - angles, angles)
    return out


def _known_names() -> set[str]:
    return set(make_globals()) | set(dir(builtins)) | {"__engine__", "__pipe__"}


def _code_part(line: str) -> str:
    """The line with strings blanked and the comment removed; columns stay the same."""
    blank = _STRING.sub(lambda m: '"' + " " * (len(m.group()) - 2) + '"', line)
    return blank.split("#", 1)[0]


def _column(lines: list[str], line: int, name: str) -> tuple[int, int]:
    text = lines[line] if 0 <= line < len(lines) else ""
    found = re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", _code_part(text)) if name else None
    if found:
        return found.start(), found.end()
    start = len(text) - len(text.lstrip())
    return start, max(len(text.rstrip()), start + 1)


def _problem(lines, line: int, code: str, message: str, name: str = "", severity: str = "error") -> dict[str, Any]:
    line = min(max(line, 0), max(len(lines) - 1, 0))
    start, end = _column(lines, line, name)
    return {"line": line, "start": start, "end": end, "code": code, "message": message, "severity": severity}


def _parse(source: str):
    """The translated program as a syntax tree whose line numbers are those of the source (counted from 1)."""
    line_map: list[int] = []
    python = translate(source, filename="source.sq", line_map=line_map)
    try:
        tree = ast.parse(python)
    except SyntaxError as e:
        line = line_map[min((e.lineno or 1), len(line_map)) - 1]
        raise SyntaxError(e.msg, ("source.sq", line, 1, "")) from None
    for node in ast.walk(tree):
        if getattr(node, "lineno", None):
            node.lineno = line_map[min(node.lineno, len(line_map)) - 1]
    return tree, python


def _braces(lines: list[str]) -> tuple[int, str] | None:
    stack: list[tuple[str, int]] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for number, line in enumerate(lines):
        for ch in _code_part(line):
            if ch in "([{":
                stack.append((ch, number))
            elif ch in pairs:
                if not stack or stack.pop()[0] != pairs[ch]:
                    return number, f"this '{ch}' closes nothing"
    return (stack[-1][1], f"this '{stack[-1][0]}' is never closed") if stack else None


# ---------------------------------------------------------------- wires
_UNKNOWN = object()


def _values(node: ast.AST, env: dict[str, list[int]]) -> list[int] | None:
    """All values an index expression can take, or None when that does not follow from the text."""
    if isinstance(node, ast.Constant):
        return [node.value] if type(node.value) is int else None
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _values(node.operand, env)
        return None if inner is None else [-v for v in inner]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        names = sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name)})
        if any(env.get(n) is None for n in names):
            return None
        size = 1
        for n in names:
            size *= len(env[n])
        if size > 10_000:
            return None
        out = []
        for choice in itertools.product(*(env[n] for n in names)):
            point = dict(zip(names, choice))

            def value(x):
                if isinstance(x, ast.Constant) and type(x.value) is int:
                    return x.value
                if isinstance(x, ast.Name):
                    return point[x.id]
                if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
                    return -value(x.operand)
                if isinstance(x, ast.BinOp) and isinstance(x.op, (ast.Add, ast.Sub, ast.Mult)):
                    a, b = value(x.left), value(x.right)
                    return a + b if isinstance(x.op, ast.Add) else a - b if isinstance(x.op, ast.Sub) else a * b
                raise ValueError

            try:
                v = value(node)
            except ValueError:
                return None
            if abs(v) > 10**12:
                return None
            out.append(v)
        return sorted(set(out))
    return None


class _Wires(ast.NodeVisitor):
    def __init__(self, lines, problems):
        self.lines, self.problems = lines, problems
        self.signatures = _signatures()
        self.numbers: dict[str, list[int]] = {}
        self.registers: dict[str, int] = {}
        self.width: int | None = None
        self.sure = True  # False inside if, while and functions: an index there may never be used

    def report(self, node, code, message, name=""):
        self.problems.append(_problem(self.lines, node.lineno - 1, code, message, name, "error" if self.sure else "warning"))

    def _constant(self, node) -> int | None:
        values = _values(node, self.numbers)
        return values[0] if values and len(values) == 1 else None

    def _forget(self, names):
        for n in names:
            self.numbers.pop(n, None)
            self.registers.pop(n, None)

    def _body_assigns(self, body) -> set[str]:
        return {n.id for s in body for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

    def visit_Assign(self, node):
        self.generic_visit(node)
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        self._forget({n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)})
        value = node.value
        if len(targets) == 1 and isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "quantum_register" and value.args:
            size = self._constant(value.args[0])
            if size is not None:
                if size <= 0:
                    self.report(value, "wire", f"a register needs at least one qubit, not {size}", "quantum_register")
                else:
                    self.registers[targets[0]] = size
                    if self.width is not None and size > self.width:
                        self.report(value, "wire", f"the register has {size} qubits, the simulation only {self.width}", "quantum_register")
        elif targets:
            got = _values(value, self.numbers)
            if got is not None:
                for t in targets:
                    self.numbers[t] = got

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        self._forget({n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)})

    def visit_With(self, node):
        width = self.width
        call = node.items[0].context_expr
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "simulate":
            first = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg in ("n_qubits", "qubits")), None)
            self.width = None if first is None else self._constant(first)
        for s in node.body:
            self.visit(s)
        self.width = width

    def visit_For(self, node):
        self.visit(node.iter)
        assigned = self._body_assigns(node.body) | {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
        self._forget(assigned)
        values = None
        it = node.iter
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and 1 <= len(it.args) <= 3:
            bounds = [self._constant(a) for a in it.args]
            if None not in bounds and not (len(bounds) == 3 and bounds[2] == 0):
                r = range(*bounds)
                values = list(r) if len(r) <= 10_000 else None
        sure = self.sure
        if values == []:
            return  # the body never runs
        if isinstance(node.target, ast.Name) and values is not None:
            self.numbers[node.target.id] = values
        else:
            self.sure = False
        for s in node.body:
            self.visit(s)
        self.sure = sure
        self._forget(assigned)

    def _branch(self, node):
        sure, self.sure = self.sure, False
        assigned = self._body_assigns(node.body) | self._body_assigns(node.orelse)
        for part in (node.body, node.orelse):
            self._forget(assigned)
            for s in part:
                self.visit(s)
        self._forget(assigned)
        self.sure = sure

    def visit_If(self, node):
        self.visit(node.test)
        self._branch(node)

    def visit_While(self, node):
        self._forget(self._body_assigns(node.body))
        self._branch(node)

    def visit_FunctionDef(self, node):
        saved = self.numbers, self.registers, self.width, self.sure
        self.numbers, self.registers, self.width, self.sure = {}, {}, None, False
        for s in node.body:
            self.visit(s)
        self.numbers, self.registers, self.width, self.sure = saved

    def visit_Subscript(self, node):
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id in self.registers and not isinstance(node.slice, ast.Slice):
            size = self.registers[node.value.id]
            values = _values(node.slice, self.numbers)
            bad = [v for v in values or [] if not 0 <= v < size]
            if bad:
                self.report(node, "wire", f"qubit {node.value.id}[{bad[0]}] is outside the register of {size} qubits (0 to {size - 1})", node.value.id)

    def visit_Call(self, node):
        self.generic_visit(node)
        if not isinstance(node.func, ast.Name) or node.func.id not in self.signatures:
            return
        name = node.func.id
        wires, angles = self.signatures[name]
        if any(isinstance(a, ast.Starred) for a in node.args) or node.keywords:
            return
        if wires is not None and len(node.args) != wires + angles:
            self.report(node, "arguments", f"{name} takes {wires} qubit(s) and {angles} angle(s), {len(node.args)} values were given", name)
            return
        seen: dict[Any, ast.AST] = {}
        for argument in node.args[:wires]:
            key: Any = None
            if isinstance(argument, ast.Subscript) and isinstance(argument.value, ast.Name) and argument.value.id in self.registers:
                index = self._constant(argument.slice)
                key = None if index is None else (argument.value.id, index)
                if key is None and not any(isinstance(n, ast.Name) for n in ast.walk(argument.slice)):
                    key = ast.dump(argument)
            else:
                index = self._constant(argument)
                if index is not None and argument is not None and not isinstance(argument, ast.Name):
                    key = index
                values = _values(argument, self.numbers)
                bad = [v for v in values or [] if v < 0 or (self.width is not None and v >= self.width)]
                if bad:
                    limit = f"the simulation of {self.width} qubits" if self.width is not None else "any register"
                    self.report(node, "wire", f"qubit {bad[0]} is outside {limit}", name)
            if key is not None:
                if key in seen:
                    self.report(node, "wire", f"{name} uses the same qubit twice", name)
                seen[key] = argument


# ---------------------------------------------------------------- names
def _stores(node) -> list[tuple[str, int]]:
    """Every name the statements under ``node`` define, with the line, without going into nested functions."""
    out: list[tuple[str, int]] = []
    stack = list(ast.iter_child_nodes(node))
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.append((n.name, n.lineno))
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.append((n.id, n.lineno))
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.append((n.name, n.lineno))
        stack.extend(ast.iter_child_nodes(n))
    return out


def _names(tree, lines, problems) -> None:
    known = _known_names()

    def scope(node, visible: set[str], outer_first: dict[str, int], top: bool):
        first: dict[str, int] = {}
        for name, line in _stores(node):
            first[name] = min(line, first.get(name, line))
        here = visible | set(first)
        loops = [(n.lineno, max(x.lineno for x in ast.walk(n) if hasattr(x, "lineno"))) for n in ast.walk(node) if isinstance(n, (ast.For, ast.While))]

        def walk(n, extra: set[str]):
            if isinstance(n, (ast.FunctionDef, ast.Lambda)):
                a = n.args
                inner = {x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs, *([a.vararg] if a.vararg else []), *([a.kwarg] if a.kwarg else []))}
                for d in (*a.defaults, *[x for x in a.kw_defaults if x is not None]):
                    walk(d, extra)
                if isinstance(n, ast.Lambda):
                    walk(n.body, extra | inner)
                else:
                    scope(n, here | inner | extra, {}, False)
                return
            if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                extra = extra | {x.id for g in n.generators for x in ast.walk(g.target) if isinstance(x, ast.Name)}
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in extra:
                if n.id not in here and n.id not in known:
                    problems.append(_problem(lines, n.lineno - 1, "unbound", f"'{n.id}' has no value: it is not defined anywhere in this file", n.id))
                elif top and n.id in first and n.id not in known and n.lineno < first[n.id] and not any(a <= n.lineno <= b for a, b in loops):
                    problems.append(_problem(lines, n.lineno - 1, "unbound", f"'{n.id}' is used before it gets a value in line {first[n.id]}", n.id))
            for child in ast.iter_child_nodes(n):
                walk(child, extra)

        for child in (node.body if isinstance(getattr(node, "body", None), list) else []):
            walk(child, set())

    scope(tree, set(), {}, True)


def check_source(source: str) -> list[dict[str, Any]]:
    if not isinstance(source, str):
        raise ValidationError("the source is text")
    if len(source) > _MAX_CHARACTERS:
        raise ResourceLimitExceeded(f"files of at most {_MAX_CHARACTERS} characters are checked")
    lines = source.split("\n")
    lines = [x.rstrip("\r") for x in lines]
    unbalanced = _braces(lines)
    if unbalanced:
        return [_problem(lines, unbalanced[0], "syntax", unbalanced[1])]
    try:
        tree, python = _parse(source)
    except SyntaxError as e:
        return [_problem(lines, (e.lineno or 1) - 1, "syntax", e.msg)]
    except RecursionError:
        return [_problem(lines, 0, "syntax", "the program is nested too deeply")]
    except Exception as e:  # the translator's own errors carry "file:line: text"
        found = re.search(r"source\.sq:(\d+): (.*)", str(e))
        if not found:
            raise
        return [_problem(lines, int(found[1]) - 1, "syntax", found[2])]
    problems: list[dict[str, Any]] = []
    try:
        guard_translated(python, "source.sq")
    except SecurityError as e:
        found = re.search(r"line (\d+) of the translated program uses (.*?), which", str(e))
        line_map: list[int] = []
        translate(source, filename="source.sq", line_map=line_map)
        line = line_map[min(int(found[1]), len(line_map)) - 1] - 1 if found else 0
        problems.append(_problem(lines, line, "guard", f"not allowed in .sq programs: {found[2] if found else e}"))
    try:
        _Wires(lines, problems).visit(tree)
        _names(tree, lines, problems)
    except RecursionError:
        problems.append(_problem(lines, 0, "syntax", "the program is nested too deeply"))
    unique = {(p["line"], p["start"], p["message"]): p for p in problems}
    return sorted(unique.values(), key=lambda p: (p["line"], p["start"], p["message"]))


def find_definition(source: str, line: int, character: int) -> dict[str, int] | None:
    """Where the name at this place gets its value: the function, variable, parameter or loop variable of the file."""
    lines = [x.rstrip("\r") for x in source.split("\n")]
    if len(source) > _MAX_CHARACTERS or not 0 <= line < len(lines):
        return None
    name = next((m.group() for m in re.finditer(r"[^\W\d]\w*", _code_part(lines[line])) if m.start() <= character <= m.end()), None)
    if name is None:
        return None
    try:
        tree, _ = _parse(source)
    except Exception:  # a file that cannot be translated has no definitions yet
        return None

    def place(number: int) -> dict[str, int]:
        start, end = _column(lines, number - 1, name)
        return {"line": number - 1, "start": start, "end": end}

    enclosing = []
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            last = max(x.lineno for x in ast.walk(n) if getattr(x, "lineno", None))
            if n.lineno <= line + 1 <= last:
                enclosing.append(n)
    for function in sorted(enclosing, key=lambda f: -f.lineno):  # innermost first
        parameters = {a.arg for a in (*function.args.args, *function.args.kwonlyargs)}
        local = sorted(x for x in _stores(function) if x[0] == name)
        if name in parameters:
            return place(function.lineno)
        if local:
            before = [x for x in local if x[1] <= line + 1]
            return place((before or local)[-1 if before else 0][1])
    found = sorted(number for stored, number in _stores(tree) if stored == name)
    if not found:
        return None
    before = [n for n in found if n <= line + 1]
    return place(before[-1] if before else found[0])


# ---------------------------------------------------------------- the editor process
def install_extension(destination) -> list[str]:
    """Copy the VS Code extension that ships with the package into ``destination`` (a new folder)."""
    source = Path(__file__).with_name("vscode")
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValidationError(f"{destination} is not empty")
    shutil.copytree(source, destination, dirs_exist_ok=True)
    return sorted(p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file())


def serve(stream_in, stream_out) -> None:
    """One JSON request per line: {"id", "method": "check" | "definition", "source", "line", "character"}."""
    for raw in stream_in:
        request: Any = None
        try:
            request = json.loads(raw)
            if request["method"] == "check":
                result: Any = check_source(request["source"])
            elif request["method"] == "definition":
                result = find_definition(request["source"], int(request["line"]), int(request["character"]))
            else:
                raise ValidationError("the methods are check and definition")
            answer = {"id": request["id"], "result": result}
        except Exception as e:  # one bad request must not stop the editor process
            answer = {"id": request.get("id") if isinstance(request, dict) else None, "error": f"{type(e).__name__}: {e}"}
        stream_out.write(json.dumps(answer) + "\n")
        stream_out.flush()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["serve"]:
        for stream in (sys.stdin, sys.stdout):
            stream.reconfigure(encoding="utf-8")
        out, sys.stdout = sys.stdout, sys.stderr  # nothing else may write into the protocol
        serve(sys.stdin, out)
        return 0
    if len(argv) == 2 and argv[0] == "check":
        problems = check_source(Path(argv[1]).read_text(encoding="utf-8-sig"))
        for p in problems:
            print(f"{argv[1]}:{p['line'] + 1}:{p['start'] + 1}: {p['severity']}: {p['message']}")
        return 1 if any(p["severity"] == "error" for p in problems) else 0
    if len(argv) == 2 and argv[0] == "install-extension":
        print("\n".join(install_extension(argv[1])))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
