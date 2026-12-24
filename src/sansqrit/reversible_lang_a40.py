"""A small reversible programming language in the style of Janus: programs run backwards, and become circuits.

    p = ReversibleProgram('''
        var n:4, a:8, b:8
        procedure main
            repeat 5
                a += b
                a <=> b
            end
        end
    ''')
    p.run(a=0, b=1)                     # {"n": 0, "a": 5, "b": 8}
    p.run(a=5, b=8, backwards=True)     # {"n": 0, "a": 0, "b": 1}
    p.inverse().to_text()               # the program that takes it back
    c = p.compile()                     # gates X, CNOT, Toffoli; helper wires end as 0

Statements

    x += e    x -= e    x ^= e    x <=> y          e must not contain x
    if e then ... else ... fi d                    d must be true exactly after the first branch
    from d do ... loop ... until e                 d must be true only at the start
    repeat 5 ... end                               a fixed number of times
    call name    uncall name                       a procedure, and the same backwards
    local t:4 = e ... delocal t = d                a new variable; at the end it must be d

Numbers are unsigned. Expressions are worked out with as many bits as the widest variable has, and an assignment keeps the bits of
its target. ``ReversibleProgram(text, width=16)`` asks for more bits in expressions. Operators: ``* + - << >> & ^ | = != < <= > >= && || ! ~`` and ``x.3`` for a bit. A broken promise (``fi``, ``until``,
``delocal``) is an error in ``run``. A circuit cannot raise errors: there a helper wire is usually left as 1, and the result is of
no use. ``check`` counts such inputs.

``from`` loops and recursion run here but have no circuit, because their length depends on the data.
Reference for the language: https://topps.diku.dk/pirc/janus-playground/
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from itertools import product
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR
from .reversible_a24 import Logic, compile_logic

MAX_WIDTH = 64
MAX_NESTING = 40  # brackets, signs and blocks inside each other
MAX_TERMS = 200  # operations in one chain of a formula
_TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z_]\w*)|(<=>|\+=|-=|\^=|<<|>>|<=|>=|!=|&&|\|\||[-+*&|^=<>!~().:,;]))")
_LEVELS = (("||",), ("&&",), ("=", "!=", "<", "<=", ">", ">="), ("|",), ("^",), ("&",), ("<<", ">>"), ("+", "-"), ("*",))
_WORDS = {"var", "procedure", "end", "if", "then", "else", "fi", "from", "do", "loop", "until", "repeat", "call", "uncall", "local", "delocal"}


class BrokenPromiseError(ValidationError):
    """A condition after ``fi``, ``from``, ``until`` or ``delocal`` did not hold, so the step could not be undone."""


# ------------------------------------------------------------------- expressions: ("num", n) ("var", x) ("bit", x, k) (op, a, b) ("!", a) ("~", a)
def _apply(op: str, a: Any, b: Any, full: int) -> Any:
    """One operator on integers or on arrays of them."""
    if op == "+":
        return a + b & full
    if op == "-":
        return a - b & full
    if op == "*":
        return a * b & full
    if op == "&":
        return a & b
    if op == "|":
        return a | b
    if op == "^":
        return a ^ b
    if op in ("&&", "||"):
        return (a != 0) * 1 & (b != 0) * 1 if op == "&&" else (a != 0) * 1 | (b != 0) * 1
    return {"=": lambda: a == b, "!=": lambda: a != b, "<": lambda: a < b, "<=": lambda: a <= b, ">": lambda: a > b, ">=": lambda: a >= b}[op]() * 1


def value(e: tuple, state: Mapping[str, Any], width: int) -> Any:
    """The number that an expression has. Python integers have no largest size, so nothing is lost before the last bits are cut."""
    full = (1 << width) - 1
    kind = e[0]
    if kind == "num":
        return e[1] & full
    if kind == "var":
        return state[e[1]]
    if kind == "bit":
        return state[e[1]] >> e[2] & 1
    if kind == "!":
        return (value(e[1], state, width) == 0) * 1
    if kind == "~":
        return value(e[1], state, width) ^ full
    if kind in ("<<", ">>"):
        a = value(e[1], state, width)
        return (a << e[2][1] & full if kind == "<<" else a >> e[2][1]) if e[2][1] < width else a * 0
    return _apply(kind, value(e[1], state, width), value(e[2], state, width), full)


def names(e: tuple) -> set[str]:
    if e[0] in ("var", "bit"):
        return {e[1]}
    return set().union(*(names(x) for x in e[1:] if isinstance(x, tuple)))


def show(e: tuple, level: int = 0) -> str:
    kind = e[0]
    if kind == "num":
        return str(e[1])
    if kind == "var":
        return e[1]
    if kind == "bit":
        return f"{e[1]}.{e[2]}"
    if kind in "!~":
        return kind + show(e[1], 99)
    mine = next(k for k, ops in enumerate(_LEVELS) if kind in ops)
    text = f"{show(e[1], mine)} {kind} {show(e[2], mine + 1)}"
    return f"({text})" if mine < level else text


def _check_size(tree: tuple) -> None:
    """Refuse formulas so deep that following them would exhaust Python's stack."""
    todo = [(tree, 1)]
    while todo:
        e, depth = todo.pop()
        if depth > MAX_TERMS:
            raise ResourceLimitExceeded(f"a formula may chain at most {MAX_TERMS} operations")
        todo.extend((x, depth + 1) for x in e[1:] if isinstance(x, tuple))


class _Parser:
    def __init__(self, text: str):
        self.nesting = 0
        self.items: list[tuple[str, int]] = []
        for number, line in enumerate(text.splitlines(), 1):
            line, at = line.split("#")[0].rstrip(), 0
            while at < len(line):
                m = _TOKEN.match(line, at)
                if not m:
                    raise ValidationError(f"line {number}: cannot read {line[at:at + 10].strip()!r}")
                if len(m[1] or m[2] or m[3]) > 100:
                    raise ValidationError(f"line {number}: a name or number may have at most 100 characters")
                self.items.append((m[1] or m[2] or m[3], number))
                at = m.end()
        self.k = 0

    def see(self) -> str:
        return self.items[self.k][0] if self.k < len(self.items) else ""

    def fail(self, why: str) -> ValidationError:
        line = self.items[min(self.k, len(self.items) - 1)][1] if self.items else 1
        return ValidationError(f"line {line}: {why}")

    def take(self, want: str | None = None) -> str:
        t = self.see()
        if not t or want is not None and t != want:
            raise self.fail(f"expected {want or 'more'}, found {t or 'the end'}")
        self.k += 1
        return t

    def name(self) -> str:
        t = self.take()
        if not re.fullmatch(r"[A-Za-z_]\w*", t) or t in _WORDS:
            self.k -= 1
            raise self.fail(f"expected a name, found {t}")
        return t

    def number(self, low: int, high: int) -> int:
        t = self.take()
        if not t.isdigit() or not low <= int(t) <= high:
            self.k -= 1
            raise self.fail(f"expected a number from {low} to {high}, found {t}")
        return int(t)

    def enter(self) -> None:
        self.nesting += 1
        if self.nesting > MAX_NESTING:
            raise ResourceLimitExceeded(f"brackets, signs and blocks may be nested at most {MAX_NESTING} deep")

    def expression(self, level: int = 0) -> tuple:
        if level == len(_LEVELS):
            return self.atom()
        left = self.expression(level + 1)
        while self.see() in _LEVELS[level]:
            op = self.take()
            left = (op, left, ("num", self.number(0, 1 << 16)) if op in ("<<", ">>") else self.expression(level + 1))
        if level == 0:
            _check_size(left)
        return left

    def atom(self) -> tuple:
        self.enter()
        try:
            return self._atom()
        finally:
            self.nesting -= 1

    def _atom(self) -> tuple:
        t = self.see()
        if t.isdigit():
            return ("num", int(self.take()))
        if t in ("!", "~"):
            return (self.take(), self.atom())
        if t == "(":
            self.take()
            e = self.expression()
            self.take(")")
            return e
        x = self.name()
        if self.see() == ".":
            self.take()
            return ("bit", x, self.number(0, MAX_WIDTH - 1))
        return ("var", x)

    def variable(self) -> tuple[str, int]:
        x = self.name()
        self.take(":")
        return x, self.number(1, MAX_WIDTH)

    def block(self, *ends: str) -> tuple:
        self.enter()
        try:
            return self._block(*ends)
        finally:
            self.nesting -= 1

    def _block(self, *ends: str) -> tuple:
        out = []
        while self.see() not in ends:
            line, t = self.items[self.k][1] if self.k < len(self.items) else 0, self.take()
            if t == ";":
                continue
            if t == "if":
                test = self.expression()
                self.take("then")
                yes, no = self.block("else", "fi"), ()
                if self.take() == "else":
                    no = self.block("fi")
                    self.take("fi")
                s = ("if", test, yes, no, self.expression())
            elif t == "from":
                first = self.expression()
                a = b = ()
                if self.see() == "do":
                    self.take()
                    a = self.block("loop", "until")
                if self.see() == "loop":
                    self.take()
                    b = self.block("until")
                self.take("until")
                s = ("from", first, a, b, self.expression())
            elif t == "repeat":
                times = self.number(0, 1 << 20)
                s = ("repeat", times, self.block("end"))
                self.take("end")
            elif t in ("call", "uncall"):
                s = (t, self.name())
            elif t == "local":
                x, w = self.variable()
                self.take("=")
                e = self.expression()
                body = self.block("delocal")
                self.take("delocal")
                y = self.name()
                if y != x:
                    raise self.fail(f"local {x} ends with delocal {y}")
                self.take("=")
                s = ("local", x, w, e, body, self.expression())
            else:
                self.k -= 1
                x = self.name()
                op = self.take()
                if op == "<=>":
                    s = ("swap", x, self.name())
                elif op in ("+=", "-=", "^="):
                    s = ("set", op, x, self.expression())
                else:
                    self.k -= 1
                    raise self.fail(f"expected +=, -=, ^= or <=>, found {op}")
            out.append((*s, line))
        return tuple(out)


# ------------------------------------------------------------------- backwards
def _invert(block: tuple) -> tuple:
    out = []
    for s in reversed(block):
        kind, line = s[0], s[-1]
        if kind == "set":
            s = ("set", {"+=": "-=", "-=": "+=", "^=": "^="}[s[1]], s[2], s[3], line)
        elif kind == "if":
            s = ("if", s[4], _invert(s[2]), _invert(s[3]), s[1], line)
        elif kind == "from":
            s = ("from", s[4], _invert(s[2]), _invert(s[3]), s[1], line)
        elif kind == "repeat":
            s = ("repeat", s[1], _invert(s[2]), line)
        elif kind in ("call", "uncall"):
            s = ("uncall" if kind == "call" else "call", s[1], line)
        elif kind == "local":
            s = ("local", s[1], s[2], s[5], _invert(s[4]), s[3], line)
        out.append(s)
    return tuple(out)


@dataclass(frozen=True)
class CompiledReversible:
    """``wires`` names the qubits of each variable, bit 0 first. ``helpers`` start and end as 0."""

    circuit: CircuitIR
    wires: dict[str, tuple[int, ...]]
    helpers: tuple[int, ...]
    report: dict[str, Any]


class ReversibleProgram:
    """A parsed program. ``main`` is where it starts; without that name, the last procedure."""

    def __init__(self, text: str, *, width: int | None = None):
        p = _Parser(text)
        self._width = width
        self.widths: dict[str, int] = {}
        self.procedures: dict[str, tuple] = {}
        while p.see() == "var":
            p.take()
            while True:
                x, w = p.variable()
                if x in self.widths:
                    raise p.fail(f"{x} exists twice")
                self.widths[x] = w
                if p.see() != ",":
                    break
                p.take()
        if not self.widths:
            raise p.fail("a program starts with its variables: var a:8, b:8")
        while p.see():
            p.take("procedure")
            x = p.name()
            if x in self.procedures:
                raise p.fail(f"the procedure {x} exists twice")
            self.procedures[x] = p.block("end")
            p.take("end")
        if not self.procedures:
            raise p.fail("the program has no procedure")
        self.start = "main" if "main" in self.procedures else list(self.procedures)[-1]
        for name in self.procedures:
            self._check(self.procedures[name], self.widths)
        if width is not None and (type(width) is not int or not width == self.width <= MAX_WIDTH):
            raise ValidationError(f"width must be from {self.width}, the widest variable, to {MAX_WIDTH}")

    def _check(self, block: tuple, known: Mapping[str, int]) -> None:
        def fine(e: tuple, line: int, without: Iterable[str] = ()) -> None:
            def walk(e):
                if e[0] in ("var", "bit"):
                    if e[1] not in known:
                        raise ValidationError(f"line {line}: unknown variable {e[1]}")
                    if e[0] == "bit" and e[2] >= known[e[1]]:
                        raise ValidationError(f"line {line}: {e[1]} has only {known[e[1]]} bits")
                for x in e[1:]:
                    if isinstance(x, tuple):
                        walk(x)
            walk(e)
            both = names(e) & set(without)
            if both:
                raise ValidationError(f"line {line}: {both.pop()} is changed by an expression that contains it, which could not be undone")
        for s in block:
            kind, line = s[0], s[-1]
            if kind in ("set", "swap") and any(x not in known for x in s[2:3] if kind == "set") or kind == "swap" and any(x not in known for x in s[1:3]):
                raise ValidationError(f"line {line}: unknown variable")
            if kind == "set":
                fine(s[3], line, (s[2],))
            elif kind == "swap":
                if known[s[1]] != known[s[2]]:
                    raise ValidationError(f"line {line}: only variables with the same number of bits can be exchanged")
            elif kind in ("if", "from"):
                fine(s[1], line)
                fine(s[4], line)
                self._check(s[2], known)
                self._check(s[3], known)
            elif kind == "repeat":
                self._check(s[2], known)
            elif kind in ("call", "uncall"):
                if s[1] not in self.procedures:
                    raise ValidationError(f"line {line}: there is no procedure {s[1]}")
            elif kind == "local":
                if s[1] in known:
                    raise ValidationError(f"line {line}: {s[1]} exists already")
                fine(s[3], line)
                fine(s[5], line)
                self._check(s[4], {**known, s[1]: s[2]})

    @property
    def width(self) -> int:
        """The number of bits with which expressions are worked out."""
        def locals_(block):
            for s in block:
                if s[0] == "local":
                    yield s[2]
                for x in s:
                    if isinstance(x, tuple) and x and isinstance(x[0], tuple):
                        yield from locals_(x)
        return max([self._width or 1, *self.widths.values(), *(w for b in self.procedures.values() for w in locals_(b))])

    def inverse(self) -> "ReversibleProgram":
        """The program that undoes this one."""
        out = object.__new__(ReversibleProgram)
        out.widths, out.start, out._width = dict(self.widths), self.start, self._width
        out.procedures = {k: _invert(b) for k, b in self.procedures.items()}
        # inside a procedure that was turned around, call and uncall already changed places; the called ones were turned as well
        out.procedures = {k: _swap_calls(b) for k, b in out.procedures.items()}
        return out

    # ------------------------------------------------------------- running
    def run(self, values: Mapping[str, int] | None = None, *, backwards: bool = False, max_steps: int = 1_000_000, **more: int) -> dict[str, int]:
        """The variables at the end. Those without a value start as 0."""
        given = {**(values or {}), **more}
        for x, v in given.items():
            if x not in self.widths:
                raise ValidationError(f"unknown variable {x}")
            if type(v) is not int or not 0 <= v < 1 << self.widths[x]:
                raise ValidationError(f"{x} takes whole numbers from 0 to {(1 << self.widths[x]) - 1}")
        state = {x: given.get(x, 0) for x in self.widths}
        widths, width, steps = dict(self.widths), self.width, 0

        def promise(ok: bool, line: int, what: str) -> None:
            if not ok:
                raise BrokenPromiseError(f"line {line}: {what}", details={k: int(v) for k, v in state.items()})

        def execute(block: tuple, depth: int) -> None:
            nonlocal steps
            if depth > 500:
                raise ResourceLimitExceeded("more than 500 calls inside each other")
            for s in block:
                steps += 1
                if steps > max_steps:
                    raise ResourceLimitExceeded(f"more than {max_steps} steps")
                kind, line = s[0], s[-1]
                if kind == "set":
                    v, x = value(s[3], state, width), s[2]
                    new = state[x] + v if s[1] == "+=" else state[x] - v if s[1] == "-=" else state[x] ^ v
                    state[x] = new & (1 << widths[x]) - 1
                elif kind == "swap":
                    state[s[1]], state[s[2]] = state[s[2]], state[s[1]]
                elif kind == "if":
                    yes = value(s[1], state, width) != 0
                    execute(s[2] if yes else s[3], depth)
                    promise((value(s[4], state, width) != 0) == yes, line, f"after the {'first' if yes else 'second'} branch, fi {show(s[4])} must be {'true' if yes else 'false'}")
                elif kind == "from":
                    promise(value(s[1], state, width) != 0, line, f"from {show(s[1])} must be true at the start")
                    execute(s[2], depth)
                    while value(s[4], state, width) == 0:
                        steps += 1
                        if steps > max_steps:
                            raise ResourceLimitExceeded(f"more than {max_steps} steps")
                        execute(s[3], depth)
                        promise(value(s[1], state, width) == 0, line, f"from {show(s[1])} must be false after the first pass")
                        execute(s[2], depth)
                elif kind == "repeat":
                    for _ in range(s[1]):
                        execute(s[2], depth)
                elif kind in ("call", "uncall"):
                    body = self.procedures[s[1]]
                    execute(body if kind == "call" else _invert(body), depth + 1)
                else:
                    _, x, w, first, body, last, _ = s
                    widths[x], state[x] = w, value(first, state, width) & (1 << w) - 1
                    execute(body, depth)
                    v = state[x]
                    del state[x]
                    want = value(last, {**state, x: v}, width) & (1 << w) - 1
                    promise(v == want, line, f"{x} is {v} at its end, and not {want}")
                    del widths[x]
        body = self.procedures[self.start]
        execute(_invert(body) if backwards else body, 0)
        return {x: state[x] for x in self.widths}

    # ------------------------------------------------------------- circuits
    def compile(self, *, strategy: str = "bennett", max_gates: int = 1_000_000) -> CompiledReversible:
        """The same steps as gates. ``strategy`` belongs to ``compile_logic``, which makes the circuits of the expressions."""
        begin, width = time.perf_counter(), self.width
        gates: list[tuple[str, tuple[int, ...]]] = []
        wires: dict[str, tuple[int, ...]] = {}
        free: list[int] = []
        top = 0

        def new(n: int) -> tuple[int, ...]:
            nonlocal top
            out = []
            for _ in range(n):
                if free:
                    out.append(free.pop())
                else:
                    out.append(top)
                    top += 1
            return tuple(out)

        def gate(controls: Iterable[int], target: int) -> None:
            c = tuple(controls)
            gates.append((("X", "CNOT", "Toffoli", "MCX")[min(len(c), 3)], (*c, target)))
            if len(gates) > max_gates:
                raise ResourceLimitExceeded(f"the circuit has more than {max_gates} gates")

        def xor(e: tuple, target: Sequence[int], on: int | None) -> None:
            """target ^= e, if ``on`` is 1."""
            used = sorted(names(e))
            columns = [(x, k) for x in used for k in range(len(wires[x]))]
            plan = _plan(e, {x: len(wires[x]) for x in used}, width, len(target), strategy)
            constant, circuit, slots, helpers = plan
            for k, w in enumerate(target):
                if constant >> k & 1:
                    gate(() if on is None else (on,), w)
            if circuit is None:
                return
            place = {j: wires[x][k] for j, (x, k) in enumerate(columns)}
            out = {}
            for w, k in slots.items():
                place[w] = target[k]
                out[w] = k
            extra = new(len(helpers))
            place.update(zip(helpers, extra))
            for i in circuit:
                *c, t = i.qubits
                more = [on] if t in out and on is not None else []
                gate([*more, *(place[q] for q in c)], place[t])
            free.extend(reversed(extra))

        def add(a: Sequence[int], b: Sequence[int], back: bool) -> None:
            """b += a or b -= a for registers of the same size (https://arxiv.org/abs/quant-ph/0410184)."""
            n = len(a)
            if n == 1:
                gate((a[0],), b[0])
                return
            (c,) = new(1)
            here, prev = len(gates), c
            for i in range(n - 1):
                gate((a[i],), b[i])
                gate((a[i],), prev)
                gate((prev, b[i]), a[i])
                prev = a[i]
            gate((a[-1],), b[-1])
            gate((prev,), b[-1])
            for i in reversed(range(n - 1)):
                prev = a[i - 1] if i else c
                gate((prev, b[i]), a[i])
                gate((a[i],), prev)
                gate((prev,), b[i])
            if back:
                gates[here:] = gates[here:][::-1]
            free.append(c)

        def emit(block: tuple, on: int | None, stack: tuple[str, ...]) -> None:
            for s in block:
                kind, line = s[0], s[-1]
                if kind == "set":
                    x = wires[s[2]]
                    if s[1] == "^=":
                        xor(s[3], x, on)
                        continue
                    if on is None and s[3][0] == "var" and len(wires[s[3][1]]) >= len(x):
                        add(wires[s[3][1]][:len(x)], x, s[1] == "-=")
                        continue
                    t = new(len(x))
                    xor(s[3], t, on)  # 0 if the branch is not taken
                    add(t, x, s[1] == "-=")
                    xor(s[3], t, on)
                    free.extend(reversed(t))
                elif kind == "swap":
                    for a, b in zip(wires[s[1]], wires[s[2]]):
                        gates.append(("SWAP", (a, b)) if on is None else ("Fredkin", (on, a, b)))
                elif kind == "if":
                    (f,) = new(1)
                    xor(("!=", s[1], ("num", 0)), (f,), on)
                    emit(s[2], f, stack)
                    if s[3]:
                        if on is None:
                            gate((), f)
                            emit(s[3], f, stack)
                            gate((), f)
                        else:
                            (g,) = new(1)
                            for _ in range(2):
                                gate((), f)
                                gate((on, f), g)
                                gate((), f)
                                if _ == 0:
                                    emit(s[3], g, stack)
                            free.append(g)
                    xor(("!=", s[4], ("num", 0)), (f,), on)
                    free.append(f)
                elif kind == "from":
                    raise FeatureNotAvailableError(f"line {line}: a loop whose length depends on the data has no circuit here", remediation="Use repeat with a fixed number, and an if inside it.")
                elif kind == "repeat":
                    for _ in range(s[1]):
                        emit(s[2], on, stack)
                elif kind in ("call", "uncall"):
                    if s[1] in stack:
                        raise FeatureNotAvailableError(f"line {line}: {s[1]} calls itself; recursion has no circuit here")
                    body = self.procedures[s[1]]
                    emit(body if kind == "call" else _invert(body), on, (*stack, s[1]))
                else:
                    _, x, w, first, body, last, _ = s
                    t = new(w)
                    xor(first, t, on)
                    wires[x] = t
                    emit(body, on, stack)
                    if x in names(last):
                        raise FeatureNotAvailableError(f"line {line}: delocal {x} with an expression that contains {x} has no circuit here")
                    del wires[x]
                    xor(last, t, on)
                    free.extend(reversed(t))
        for x, w in self.widths.items():
            wires[x] = new(w)
        ours = dict(wires)
        emit(self.procedures[self.start], None, (self.start,))
        c = CircuitIR(top)
        for name, q in gates:
            c.append(name, q)
        ops = c.count_ops()
        inside = {q for w in ours.values() for q in w}
        return CompiledReversible(c, ours, tuple(q for q in range(top) if q not in inside), {
            "qubits": top, "helpers": top - len(inside), "gates": len(c), "toffoli": ops.get("Toffoli", 0) + ops.get("Fredkin", 0), "larger": ops.get("MCX", 0), "depth": c.depth(), "seconds": time.perf_counter() - begin})

    def check(self, compiled: CompiledReversible, *, samples: int = 500, seed: int = 0) -> dict[str, Any]:
        """Run program and circuit on all inputs if there are at most ``samples``, otherwise on random ones.

        Inputs for which the program breaks a promise are counted in ``broken`` and not compared; ``noticed`` counts those of them
        that leave a helper wire as 1.
        """
        total = sum(self.widths.values())
        every = 1 << total <= samples
        rng = np.random.default_rng(seed)
        rows = []
        if every:
            rows = [dict(zip(self.widths, v)) for v in product(*(range(1 << w) for w in self.widths.values()))]
        else:
            for _ in range(samples):
                rows.append({x: int(rng.integers(0, 1 << w, dtype=np.uint64)) if w < 64 else int(rng.integers(0, 1 << 63)) for x, w in self.widths.items()})
        bits = [np.zeros(len(rows), bool) for _ in range(compiled.circuit.n_qubits)]
        for x, q in compiled.wires.items():
            for k, w in enumerate(q):
                bits[w] = np.array([r[x] >> k & 1 for r in rows], bool)
        out, _ = run_bits(compiled.circuit, bits)
        dirty = np.logical_or.reduce([out[w] for w in compiled.helpers]) if compiled.helpers else np.zeros(len(rows), bool)
        wrong, broken, noticed = [], 0, 0
        for j, r in enumerate(rows):
            try:
                want = self.run(r)
            except BrokenPromiseError:
                broken += 1
                noticed += int(dirty[j])
                continue
            got = {x: sum(int(out[w][j]) << k for k, w in enumerate(q)) for x, q in compiled.wires.items()}
            if got != want or dirty[j]:
                wrong.append({"input": r, "program": want, "circuit": got, "helpers clean": not dirty[j]})
        return {"correct": not wrong, "every_input": every, "cases": len(rows), "broken": broken, "noticed": noticed, "wrong": wrong[:3]}

    # ------------------------------------------------------------- text
    def to_text(self) -> str:
        lines = ["var " + ", ".join(f"{x}:{w}" for x, w in self.widths.items())]

        def walk(block: tuple, pad: str) -> None:
            for s in block:
                kind = s[0]
                if kind == "set":
                    lines.append(f"{pad}{s[2]} {s[1]} {show(s[3])}")
                elif kind == "swap":
                    lines.append(f"{pad}{s[1]} <=> {s[2]}")
                elif kind in ("call", "uncall"):
                    lines.append(f"{pad}{kind} {s[1]}")
                elif kind == "repeat":
                    lines.append(f"{pad}repeat {s[1]}")
                    walk(s[2], pad + "    ")
                    lines.append(pad + "end")
                elif kind == "if":
                    lines.append(f"{pad}if {show(s[1])} then")
                    walk(s[2], pad + "    ")
                    if s[3]:
                        lines.append(pad + "else")
                        walk(s[3], pad + "    ")
                    lines.append(f"{pad}fi {show(s[4])}")
                elif kind == "from":
                    lines.append(f"{pad}from {show(s[1])} do")
                    walk(s[2], pad + "    ")
                    lines.append(pad + "loop")
                    walk(s[3], pad + "    ")
                    lines.append(f"{pad}until {show(s[4])}")
                else:
                    lines.append(f"{pad}local {s[1]}:{s[2]} = {show(s[3])}")
                    walk(s[4], pad + "    ")
                    lines.append(f"{pad}delocal {s[1]} = {show(s[5])}")
        for x in sorted(self.procedures, key=lambda x: x == self.start):  # the first one last, so that it is found again
            lines += ["", f"procedure {x}"]
            walk(self.procedures[x], "    ")
            lines.append("end")
        return "\n".join(lines) + "\n"


def _swap_calls(block: tuple) -> tuple:
    out = []
    for s in block:
        if s[0] in ("call", "uncall"):
            s = ("uncall" if s[0] == "call" else "call", *s[1:])
        else:
            s = tuple(_swap_calls(x) if isinstance(x, tuple) and x and isinstance(x[0], tuple) and isinstance(x[0][-1], int) and x[0][0] in _KINDS else x for x in s)
        out.append(s)
    return tuple(out)


_KINDS = {"set", "swap", "if", "from", "repeat", "call", "uncall", "local"}


# ------------------------------------------------------------------- expressions as networks
class _Net:
    """Bits are False, True or a value of a Logic; constants never reach the Logic."""

    def __init__(self, inputs: int):
        self.f = Logic(inputs)

    def not_(self, a):
        return not a if isinstance(a, bool) else self._undo(a)

    def _undo(self, a):
        k = a - self.f.n_inputs
        if k >= 0 and self.f.nodes[k][0] == "not":
            return self.f.nodes[k][1][0]
        return self.f.not_(a)

    def and_(self, a, b):
        if a is False or b is False:
            return False
        if a is True or b is True:
            return b if a is True else a
        return a if a == b else False if self._undo(a) == b else self.f.and_(a, b)

    def xor(self, a, b):
        if isinstance(a, bool):
            a, b = b, a
        if isinstance(b, bool):
            return self.not_(a) if b else a
        return False if a == b else True if self._undo(a) == b else self.f.xor(a, b)

    def or_(self, a, b):
        return self.not_(self.and_(self.not_(a), self.not_(b)))

    def any_(self, bits):
        out = False
        for b in bits:
            out = self.or_(out, b)
        return out

    def add(self, a, b, carry):
        out = []
        for x, y in zip(a, b):
            half = self.xor(x, y)
            out.append(self.xor(half, carry))
            carry = self.xor(self.and_(x, y), self.and_(half, carry))
        return out, carry

    def bits(self, e: tuple, wires: Mapping[str, Sequence[int]], width: int) -> list:
        kind = e[0]

        def one(b):
            return [b] + [False] * (width - 1)
        if kind == "num":
            return [bool(e[1] >> k & 1) for k in range(width)]
        if kind == "var":
            return [*wires[e[1]], *[False] * (width - len(wires[e[1]]))]
        if kind == "bit":
            return one(wires[e[1]][e[2]])
        a = self.bits(e[1], wires, width)
        if kind == "!":
            return one(self.not_(self.any_(a)))
        if kind == "~":
            return [self.not_(x) for x in a]
        if kind in ("<<", ">>"):
            n = min(e[2][1], width)
            return [False] * n + a[:width - n] if kind == "<<" else a[n:] + [False] * n
        b = self.bits(e[2], wires, width)
        if kind == "+":
            return self.add(a, b, False)[0]
        if kind == "-":
            return self.add(a, [self.not_(x) for x in b], True)[0]
        if kind == "*":
            out = [False] * width
            for k in range(width):
                if b[k] is not False:
                    out = self.add(out, [False] * k + [self.and_(x, b[k]) for x in a[:width - k]], False)[0]
            return out
        if kind in ("&", "|", "^"):
            return [{"&": self.and_, "|": self.or_, "^": self.xor}[kind](x, y) for x, y in zip(a, b)]
        if kind in ("&&", "||"):
            return one((self.and_ if kind == "&&" else self.or_)(self.any_(a), self.any_(b)))
        if kind in ("=", "!="):
            differ = self.any_(self.xor(x, y) for x, y in zip(a, b))
            return one(differ if kind == "!=" else self.not_(differ))
        if kind in (">", "<="):
            a, b = b, a
        fits = self.add(a, [self.not_(x) for x in b], True)[1]  # the carry of a - b: 1 if a >= b
        return one(self.not_(fits) if kind in ("<", ">") else fits)


def _plan(e: tuple, widths: Mapping[str, int], width: int, size: int, strategy: str) -> tuple[int, Any, dict[int, int], tuple[int, ...]]:
    """Constant bits, and a circuit for the others: inputs first, {its output wire: bit of the target}, helper wires."""
    total, wires = 0, {}
    for x, w in widths.items():
        wires[x] = tuple(range(total, total + w))
        total += w
    net = _Net(max(total, 1))
    out = net.bits(e, wires, width)[:size]
    out += [False] * (size - len(out))
    constant = sum(1 << k for k, b in enumerate(out) if b is True)
    slots = {}
    for k, b in enumerate(out):
        if not isinstance(b, bool):
            net.f.output(b)
            slots[len(slots)] = k
    if not slots:
        return constant, None, {}, ()
    plan = compile_logic(net.f, strategy=strategy)
    return constant, plan.circuit, {plan.output_wires[j]: k for j, k in slots.items()}, plan.ancilla_wires


def run_bits(circuit: CircuitIR, bits: Sequence[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """Run a circuit that maps bit patterns to bit patterns on many of them at once: one array of bits per qubit.

    Returns the bits at the end and the phases in turns.
    """
    from .smt_a40 import _steps
    steps, whole = _steps(circuit)
    w = [np.array(b, bool) for b in bits]
    if len(w) != circuit.n_qubits:
        raise ValidationError("give one array for each qubit")
    phase = np.full(len(w[0]), float(whole))
    for kind, controls, *rest in steps:
        on = np.logical_and.reduce([w[q] for q in controls]) if controls else True
        if kind == "flip":
            w[rest[0]] = w[rest[0]] ^ on
        elif kind == "turn":
            phase += np.where(on, float(rest[0]), 0.0)
        else:
            a, b = rest
            change = (w[a] ^ w[b]) & on
            w[a], w[b] = w[a] ^ change, w[b] ^ change
    return w, phase % 1


__all__ = ["BrokenPromiseError", "CompiledReversible", "ReversibleProgram", "run_bits"]
