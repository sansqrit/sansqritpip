"""Typed quantum programs: single-assignment form, linear and affine types, qubit reuse and a decompiler.

    fn bell(a: qubit, b: qubit) -> (qubit, qubit) {
        a = h(a)
        a, b = cx(a, b)
        return a, b
    }

A ``qubit`` is linear: every value is used exactly once, so it can be neither copied nor forgotten. A ``scratch`` qubit is affine:
it may be forgotten, which resets it. ``bit`` and ``angle`` values are ordinary. Assigning a name again makes a new value.
"""
from __future__ import annotations

import ast
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

GATES = {"x": ("X", 1, 0), "y": ("Y", 1, 0), "z": ("Z", 1, 0), "h": ("H", 1, 0), "s": ("S", 1, 0), "sdg": ("Sdg", 1, 0), "t": ("T", 1, 0), "tdg": ("Tdg", 1, 0), "rx": ("Rx", 1, 1), "ry": ("Ry", 1, 1), "rz": ("Rz", 1, 1),
         "cx": ("CNOT", 2, 0), "cz": ("CZ", 2, 0), "swap": ("SWAP", 2, 0), "ccx": ("Toffoli", 3, 0)}
TYPES = ("qubit", "scratch", "bit", "angle")


# ------------------------------------------------------------------ single-assignment form
@dataclass(frozen=True)
class Op:
    """``results = name(params)(uses)``. Qubit values are named q<wire>.<version>, bits b<bit>.<version>."""

    name: str
    params: tuple
    uses: tuple[str, ...]
    results: tuple[str, ...]
    condition: tuple[str, int] | None = None
    matrix: Any = None
    label: str | None = None


@dataclass(frozen=True)
class SSA:
    n_qubits: int
    n_clbits: int
    ops: tuple[Op, ...]
    outputs: tuple[str, ...]  # the last value of every classical bit
    global_phase: float = 0.0

    def text(self) -> str:
        line = lambda o: f"{', '.join(o.results)} = {o.name}{'(' + ', '.join(map(str, o.params)) + ')' if o.params else ''} {', '.join(o.uses)}" + (f" if {o.condition[0]} == {o.condition[1]}" if o.condition else "")
        return "\n".join([line(o) for o in self.ops] + ["return " + ", ".join(self.outputs)])


def to_ssa(circuit: CircuitIR) -> SSA:
    """Every operation takes qubit values and gives new ones; a conditional write merges with the bit's old value."""
    q, b, ops = [0] * circuit.n_qubits, [0] * circuit.n_clbits, []
    for i in circuit:
        uses = [f"q{w}.{q[w]}" for w in i.qubits]
        if i.condition is not None:
            uses += [f"b{c}.{b[c]}" for c in i.clbits]
        condition = (f"b{i.condition[0]}.{b[i.condition[0]]}", i.condition[1]) if i.condition is not None else None
        for w in i.qubits:
            q[w] += 1
        for c in i.clbits:
            b[c] += 1
        ops.append(Op(i.name, i.params, tuple(uses), tuple([f"q{w}.{q[w]}" for w in i.qubits] + [f"b{c}.{b[c]}" for c in i.clbits]), condition, i.matrix, i.label))
    return SSA(circuit.n_qubits, circuit.n_clbits, tuple(ops), tuple(f"b{c}.{v}" for c, v in enumerate(b)), circuit.global_phase)


def check_ssa(s: SSA) -> None:
    """Each value is defined once, before its use, and each qubit value is used at most once (no copies)."""
    known = {f"q{w}.0" for w in range(s.n_qubits)} | {f"b{c}.0" for c in range(s.n_clbits)}
    spent: set[str] = set()
    for k, o in enumerate(s.ops):
        for v in (*o.uses, *((o.condition[0],) if o.condition else ())):
            if v not in known:
                raise ValidationError(f"operation {k} ({o.name}) uses {v} before it is defined")
            if v[0] == "q":
                if v in spent:
                    raise ValidationError(f"operation {k} ({o.name}) uses {v} a second time; quantum values cannot be copied")
                spent.add(v)
        for v in o.results:
            if v in known:
                raise ValidationError(f"operation {k} ({o.name}) defines {v} a second time")
            known.add(v)
        wires = lambda vs: [v.split(".")[0] for v in vs if v[0] == "q"]
        if wires(o.uses) != wires(o.results):
            raise ValidationError(f"operation {k} ({o.name}) does not return the qubits it takes")
    if any(v not in known for v in s.outputs):
        raise ValidationError("an output is not defined")


def from_ssa(s: SSA, order=None, place=None) -> CircuitIR:
    """Circuit with the operations in program order, or in another order that respects all uses."""
    check_ssa(s)
    order = range(len(s.ops)) if order is None else order
    place = place or {w: w for w in range(s.n_qubits)}
    c = CircuitIR(max(place.values()) + 1, s.n_clbits, global_phase=s.global_phase)
    at = lambda v: int(v[1:].split(".")[0])
    for k in order:
        o = s.ops[k]
        if k < 0:
            continue
        c.append(o.name, [place[at(v)] for v in o.uses if v[0] == "q"], o.params, clbits=[at(v) for v in o.results if v[0] == "b"], condition=(at(o.condition[0]), o.condition[1]) if o.condition else None, matrix=o.matrix, label=o.label)
    return c


def reuse_qubits(circuit: CircuitIR, *, verify: bool | None = None) -> tuple[CircuitIR, dict[str, Any]]:
    """Run the circuit on fewer qubits: once a qubit has been measured for the last time it is reset and takes the place of a later one.

    Only recorded bits are kept, so the final quantum state is not an output. The order in which qubits are finished is greedy;
    the result is not guaranteed to be the smallest possible.
    """
    start = time.perf_counter()
    s = to_ssa(circuit)
    if not circuit.n_clbits or not any(o.name == "measure" for o in s.ops):
        raise ValidationError("qubit reuse needs recorded measurements")
    at = lambda v: int(v[1:].split(".")[0])
    # Dependencies: values used, plus the order of reads and writes of each classical bit, since bits keep their places.
    before: list[set[int]] = []
    made: dict[str, int] = {}
    writer: dict[int, int] = {}
    readers: dict[int, list[int]] = {}
    for k, o in enumerate(s.ops):
        need = {made[v] for v in o.uses if v in made}
        if o.condition:
            c = at(o.condition[0])
            if c in writer:
                need.add(writer[c])
            readers.setdefault(c, []).append(k)
        for v in o.results:
            made[v] = k
            if v[0] == "b":
                c = at(v)
                need |= {writer[c]} if c in writer else set()
                need |= set(readers.pop(c, ()))
                writer[c] = k
        before.append(need - {k})
    cone: list[set[int]] = []
    for need in before:
        cone.append(set().union(need, *(cone[j] for j in need)))
    wires = [[at(v) for v in o.uses if v[0] == "q"] for o in s.ops]
    last = {w: k for k, ws in enumerate(wires) for w in ws}
    todo, done, live, order = set(last), set(), set(), []
    place: dict[int, int] = {}
    free: list[int] = []
    width = 0
    out = CircuitIR(circuit.n_qubits, circuit.n_clbits, global_phase=circuit.global_phase)
    dirty: set[int] = set()
    while todo:
        def cost(w):
            todo_ops = (cone[last[w]] | {last[w]}) - done
            opened = {x for k in todo_ops for x in wires[k]} - live
            return len(opened), len(todo_ops), w
        w = min(todo, key=cost)
        for k in sorted((cone[last[w]] | {last[w]}) - done):
            for x in wires[k]:
                if x not in live:
                    if free:
                        place[x] = free.pop()
                    else:
                        place[x] = width
                        width += 1
                    live.add(x)
                    if place[x] in dirty:
                        out.reset(place[x])
                        dirty.discard(place[x])
            o = s.ops[k]
            out.append(o.name, [place[x] for x in wires[k]], o.params, clbits=[at(v) for v in o.results if v[0] == "b"], condition=(at(o.condition[0]), o.condition[1]) if o.condition else None, matrix=o.matrix, label=o.label)
            done.add(k); order.append(k)
        for x in [x for x in live if last[x] in done]:
            live.discard(x); todo.discard(x)
            free.append(place[x]); dirty.add(place[x])
    small = CircuitIR(max(width, 1), circuit.n_clbits, name=circuit.name, global_phase=circuit.global_phase)
    small.instructions.extend(out.instructions)
    checked = None
    if verify or verify is None and circuit.n_qubits <= 6:
        from .frames_a24 import _close, _distribution
        try:
            checked = _close(_distribution(circuit), _distribution(small))
        except ResourceLimitExceeded:
            if verify:
                raise
        if checked is False:
            raise ValidationError("the smaller circuit has other outcome probabilities")
    return small, {"qubits": [circuit.n_qubits, small.n_qubits], "gates": [sum(i.is_gate for i in circuit), sum(i.is_gate for i in small)], "depth": [circuit.depth(), small.depth()],
                   "resets_added": sum(i.name == "reset" for i in small) - sum(i.name == "reset" for i in circuit), "verified": checked, "seconds": time.perf_counter() - start}


# ------------------------------------------------------------------ linear and affine types
@dataclass(frozen=True)
class Function:
    name: str
    arguments: tuple[tuple[str, str], ...]
    returns: tuple[str, ...]
    body: tuple[tuple[int, tuple[str, ...], str, tuple[str, ...]], ...]  # line, targets, callee, operands
    result: tuple[str, ...]
    line: int


_HEAD = re.compile(r"fn\s+(\w+)\s*\(([^)]*)\)\s*(?:->\s*\(?([^){]*)\)?\s*)?\{")


def parse(text: str) -> dict[str, Function]:
    """Functions of a typed program. Statements: ``a, b = gate(a, b)``, ``q = new()``, ``drop(q)``, ``c = measure(q)``, ``return ...``."""
    found: dict[str, Function] = {}
    head, body, result = None, [], None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#")[0].strip()
        if not line:
            continue
        bad = lambda why: ValidationError(f"line {number}: {why}")
        if head is None:
            m = _HEAD.fullmatch(line)
            if not m:
                raise bad("expected 'fn name(arguments) -> (types) {'")
            arguments = []
            for a in filter(None, (x.strip() for x in m[2].split(","))):
                name, _, kind = (x.strip() for x in a.partition(":"))
                if not name.isidentifier() or kind not in TYPES or name in dict(arguments):
                    raise bad(f"argument {a!r} needs its own name and a type from {', '.join(TYPES)}")
                arguments.append((name, kind))
            returns = tuple(x.strip() for x in (m[3] or "").split(",") if x.strip())
            if any(r not in TYPES for r in returns) or m[1] in found or m[1] in {*GATES, "new", "drop", "measure"}:
                raise bad("unknown return type, or a function name that is taken")
            head, body, result = (m[1], tuple(arguments), returns, number), [], None
        elif line == "}":
            found[head[0]] = Function(head[0], head[1], head[2], tuple(body), result or (), head[3])
            head = None
        elif result is not None:
            raise bad("statement after return")
        elif line.startswith("return"):
            result = tuple(x.strip() for x in line[6:].split(",") if x.strip())
        else:
            m = re.fullmatch(r"(?:([\w\s,]+)=)?\s*(\w+)\s*\((.*)\)", line)
            if not m:
                raise bad(f"cannot read {line!r}")
            targets = tuple(x.strip() for x in (m[1] or "").split(",") if x.strip())
            if len(set(targets)) != len(targets):
                raise bad("the same name twice on the left")
            body.append((number, targets, m[2], tuple(x.strip() for x in m[3].split(",") if x.strip())))
    if head is not None or not found:
        raise ValidationError("a function is not closed" if head else "the program has no function")
    return found


def _angle(text: str) -> float | None:
    """A constant angle such as -pi/4, or None if the text is not one."""
    def value(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id == "pi":
            return math.pi
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -value(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
            a, b = value(n.left), value(n.right)
            return a + b if isinstance(n.op, ast.Add) else a - b if isinstance(n.op, ast.Sub) else a * b if isinstance(n.op, ast.Mult) else a / b
        raise ValueError
    try:
        out = value(ast.parse(text, mode="eval").body)
        return out if math.isfinite(out) else None
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
        return None


def check_types(program: dict[str, Function] | str) -> dict[str, Function]:
    """Reject copies, forgotten qubits and wrong types before anything runs."""
    fs = parse(program) if isinstance(program, str) else program
    for f in fs.values():
        kinds = dict(f.arguments)  # live names
        spent: dict[str, int] = {}

        def take(name, want, line):
            if want == "angle" and name not in kinds:
                if _angle(name) is None:
                    raise ValidationError(f"line {line}: {name!r} is not an angle")
                return
            if name not in kinds:
                raise ValidationError(f"line {line}: {name} was already used on line {spent[name]}; quantum values cannot be copied" if name in spent else f"line {line}: {name} is not defined")
            have = kinds[name]
            if have != want and not (want == "qubit" and have == "scratch"):
                raise ValidationError(f"line {line}: {name} is a {have}, but a {want} is needed")
            if have in ("qubit", "scratch"):
                spent[name] = line
                del kinds[name]
            return have
        for line, targets, callee, operands in f.body:
            if callee in GATES:
                _, wires, angles = GATES[callee]
                want, give = ["angle"] * angles + ["qubit"] * wires, None
            elif callee in ("new", "scratch"):
                want, give = [], ["qubit" if callee == "new" else "scratch"]
            elif callee == "drop":
                want, give = ["qubit"], []
            elif callee == "measure":
                want, give = ["qubit"], ["bit"]
            elif callee in fs:
                if fs[callee].line >= f.line:
                    raise ValidationError(f"line {line}: {callee} must be defined above; recursion is not supported")
                want, give = [k for _, k in fs[callee].arguments], list(fs[callee].returns)
            else:
                raise ValidationError(f"line {line}: unknown function {callee}")
            if len(operands) != len(want):
                raise ValidationError(f"line {line}: {callee} takes {len(want)} values, not {len(operands)}")
            had = [take(o, w, line) for o, w in zip(operands, want)]
            if give is None:
                give = [h for h, w in zip(had, want) if w == "qubit"]  # a scratch qubit stays one
            if len(targets) != len(give):
                raise ValidationError(f"line {line}: {callee} gives {len(give)} values, but {len(targets)} names receive them")
            for t, g in zip(targets, give):
                if kinds.get(t) == "qubit":
                    raise ValidationError(f"line {line}: {t} still holds a qubit, which would be forgotten")
                kinds[t] = g
                spent.pop(t, None)
        if len(f.result) != len(f.returns):
            raise ValidationError(f"{f.name}: returns {len(f.result)} values, declared are {len(f.returns)}")
        for name, want in zip(f.result, f.returns):
            take(name, want, f.line)
        left = [n for n, k in kinds.items() if k == "qubit"]
        if left:
            raise ValidationError(f"{f.name}: {', '.join(left)} is never used; return, measure or drop it")
    return fs


@dataclass(frozen=True)
class Compiled:
    circuit: CircuitIR
    arguments: dict[str, int]  # qubit arguments and their wires
    results: tuple[tuple[str, int], ...]  # ("qubit", wire) or ("bit", classical bit)
    report: dict[str, Any] = field(default_factory=dict)


def compile_typed(text: str, main: str, **angles: float) -> Compiled:
    """Check the types, expand all calls and give every value a wire. Dropped, forgotten and measured qubits are reset when their wire is used again."""
    start = time.perf_counter()
    fs = check_types(text)
    if main not in fs:
        raise ValidationError(f"no function {main}")
    f = fs[main]
    if any(k == "bit" for _, k in f.arguments) or set(angles) != {n for n, k in f.arguments if k == "angle"}:
        raise ValidationError("give a number for every angle argument; bits cannot be arguments of the main function")
    ops: list[tuple] = []
    free, made, bits, allocated = [], 0, 0, 0
    dirty: set[int] = set()

    def fresh():
        nonlocal made, allocated
        allocated += 1
        if free:
            w = free.pop()
            if w in dirty:
                ops.append(("reset", [w], [], [])); dirty.discard(w)
            return w
        made += 1
        return made - 1

    def run(f, values):
        nonlocal bits
        env = dict(zip((n for n, _ in f.arguments), values))
        kinds = dict(f.arguments)

        def release(w):
            free.append(w); dirty.add(w)
        for _, targets, callee, operands in f.body:
            got = [env[o] if o in env else _angle(o) for o in operands]
            took = [kinds.get(o) for o in operands]
            for o in operands:
                if kinds.get(o) in ("qubit", "scratch"):
                    del kinds[o], env[o]
            for t in targets:  # a forgotten scratch qubit
                if kinds.get(t) == "scratch":
                    release(env.pop(t)); del kinds[t]
            if callee in GATES:
                name, _, n = GATES[callee]
                ops.append((name, got[n:], got[:n], []))
                give, types = got[n:], took[n:]
            elif callee in ("new", "scratch"):
                give, types = [fresh()], ["qubit" if callee == "new" else "scratch"]
            elif callee == "drop":
                release(got[0]); give, types = [], []
            elif callee == "measure":
                ops.append(("measure", got, [], [bits])); release(got[0])
                give, types = [bits], ["bit"]; bits += 1
            else:
                give, types = run(fs[callee], got), fs[callee].returns
            if len(ops) > 100_000:
                raise ResourceLimitExceeded("the expanded program has more than 100,000 operations")
            for t, v, k in zip(targets, give, types):
                env[t], kinds[t] = v, k
        out = [env[n] for n in f.result]
        for n in f.result:
            if kinds[n] in ("qubit", "scratch"):
                del kinds[n]
        for n, k in kinds.items():
            if k == "scratch":
                release(env[n])
        return out
    values = [angles[n] if k == "angle" else fresh() for n, k in f.arguments]
    inputs = {n: v for (n, k), v in zip(f.arguments, values) if k != "angle"}
    results = run(f, values)
    if made > 5000:
        raise ResourceLimitExceeded("more than 5000 qubits")
    c = CircuitIR(max(made, 1), bits, name=main)
    for name, wires, params, clbits in ops:
        c.append(name, wires, params, clbits=clbits)
    return Compiled(c, inputs, tuple(("bit" if k == "bit" else "qubit", v) for k, v in zip(f.returns, results)),
                    {"qubits": made, "qubit_values_created": allocated, "gates": sum(i.is_gate for i in c), "depth": c.depth(), "resets": sum(i.name == "reset" for i in c), "seconds": time.perf_counter() - start})


# ------------------------------------------------------------------ decompiler
@dataclass(frozen=True)
class Gate:
    """Qubits are ``start + step * loop variables``; angles likewise."""

    name: str
    qubits: tuple[tuple, ...]  # (start, step of the innermost loop, next loop, ...)
    params: tuple[tuple, ...]
    clbits: tuple[tuple, ...] = ()
    condition: tuple | None = None


@dataclass(frozen=True)
class Loop:
    count: int
    body: tuple


def _shape(node):
    return (node.name, len(node.qubits), len(node.params), len(node.clbits), node.condition) if isinstance(node, Gate) else (node.count, tuple(_shape(b) for b in node.body))


def _numbers(node) -> list:
    if isinstance(node, Gate):
        return [*node.qubits, *node.clbits, *node.params]
    return [v for b in node.body for v in _numbers(b)]


def _advance(node, rows, depth):
    """The node with one more loop step per number, taken from ``rows`` in order; steps of the ``depth`` enclosing loops stay last."""
    if isinstance(node, Gate):
        grow = lambda vs: tuple(v[:len(v) - depth] + (next(rows),) + v[len(v) - depth:] for v in vs)
        qubits, clbits = grow(node.qubits), grow(node.clbits)
        return Gate(node.name, qubits, grow(node.params), clbits, node.condition)
    return Loop(node.count, tuple(_advance(b, rows, depth) for b in node.body))


def _fold(nodes: list, max_period: int, depth: int = 0) -> list:
    """Replace the repeats that save the most lines, until nothing repeats, then look inside the loops."""
    while True:
        shapes, best = [_shape(n) for n in nodes], None
        numbers = [_numbers(n) for n in nodes]
        for period in range(1, min(max_period, len(nodes) // 2) + 1):
            k = 0
            while k + 2 * period <= len(nodes):
                if shapes[k:k + period] != shapes[k + period:k + 2 * period]:
                    k += 1
                    continue
                first = [v for x in numbers[k:k + period] for v in x]
                second = [v for x in numbers[k + period:k + 2 * period] for v in x]
                if any(a[1:] != b[1:] for a, b in zip(first, second)):
                    k += 1
                    continue
                steps, count = [b[0] - a[0] for a, b in zip(first, second)], 2
                while k + (count + 1) * period <= len(nodes) and shapes[k + count * period:k + (count + 1) * period] == shapes[k:k + period]:
                    now = [v for x in numbers[k + count * period:k + (count + 1) * period] for v in x]
                    if all(v[1:] == a[1:] and abs(v[0] - (a[0] + count * d)) <= 1e-12 * max(1, abs(v[0])) for v, a, d in zip(now, first, steps)):
                        count += 1
                    else:
                        break
                saved = (count - 1) * sum(_lines(n) for n in nodes[k:k + period]) - 1
                if saved > 0 and (best is None or saved > best[0]):
                    best = saved, k, period, count, steps
                k += 1
        if best is None:
            return [Loop(n.count, tuple(_fold(list(n.body), max_period, depth + 1))) if isinstance(n, Loop) else n for n in nodes]
        _, k, period, count, steps = best
        rows = iter(steps)
        nodes = nodes[:k] + [Loop(count, tuple(_advance(n, rows, depth) for n in nodes[k:k + period]))] + nodes[k + count * period:]


def _lines(node) -> int:
    return 1 if isinstance(node, Gate) else 1 + sum(_lines(b) for b in node.body)


@dataclass(frozen=True)
class Decompiled:
    n_qubits: int
    n_clbits: int
    global_phase: float
    body: tuple
    report: dict[str, Any]

    def rebuild(self) -> CircuitIR:
        c = CircuitIR(self.n_qubits, self.n_clbits, global_phase=self.global_phase)

        def go(nodes, loops):  # loops: innermost first
            value = lambda v: v[0] + sum(a * b for a, b in zip(v[1:], loops))
            for n in nodes:
                if isinstance(n, Loop):
                    for k in range(n.count):
                        go(n.body, (k, *loops))
                else:
                    c.append(n.name, [value(v) for v in n.qubits], [value(v) for v in n.params], clbits=[value(v) for v in n.clbits], condition=n.condition)
        go(self.body, ())
        return c

    def source(self) -> str:
        """Python code that builds the same circuit."""
        out = ["from sansqrit import CircuitIR", "", f"c = CircuitIR({self.n_qubits}, {self.n_clbits}" + (f", global_phase={self.global_phase!r})" if self.global_phase else ")")]

        def go(nodes, depth):
            names = [f"i{k}" for k in range(depth, 0, -1)]
            term = lambda s, n: n if s == 1 else f"{s!r} * {n}"

            def value(v):
                parts = [term(s, n) for s, n in zip(v[1:], names) if s]
                return " + ".join(([repr(v[0])] if v[0] or not parts else []) + parts).replace("+ -", "- ")
            for n in nodes:
                pad = "    " * depth
                if isinstance(n, Loop):
                    out.append(f"{pad}for i{depth + 1} in range({n.count}):")
                    go(n.body, depth + 1)
                else:
                    extra = (f", clbits=[{', '.join(map(value, n.clbits))}]" if n.clbits else "") + (f", condition={n.condition}" if n.condition else "")
                    out.append(f"{pad}c.append({n.name!r}, [{', '.join(map(value, n.qubits))}]" + (f", [{', '.join(map(value, n.params))}]" if n.params else "") + extra + ")")
        go(self.body, 0)
        return "\n".join(out) + "\n"


def decompile(circuit: CircuitIR, *, max_period: int = 64) -> Decompiled:
    """Find loops, also nested ones and ones over qubits and angles. The result is rebuilt and compared before it is returned."""
    start = time.perf_counter()
    if any(i.matrix is not None or i.label is not None for i in circuit) or not circuit.is_bound():
        raise FeatureNotAvailableError("explicit matrices, labels and free parameters are not supported by the decompiler")
    if len(circuit) > 5000:
        raise ResourceLimitExceeded("the decompiler takes at most 5000 operations")
    one = lambda vs: tuple((v,) for v in vs)
    nodes = _fold([Gate(i.name, one(i.qubits), one(float(p) for p in i.params), one(i.clbits), i.condition) for i in circuit], max_period)
    # Adding steps can differ from the source in the last digits; the report gives the largest difference.
    d = Decompiled(circuit.n_qubits, circuit.n_clbits, circuit.global_phase, tuple(nodes), {"operations": len(circuit), "lines": sum(_lines(n) for n in nodes)})
    back = d.rebuild()
    worst = 0.0
    if len(back) != len(circuit):
        raise ValidationError("the rebuilt circuit differs from the source")
    for a, b in zip(circuit, back):
        if (a.name, a.qubits, a.clbits, a.condition) != (b.name, b.qubits, b.clbits, b.condition):
            raise ValidationError("the rebuilt circuit differs from the source")
        worst = max([worst, *(abs(x - y) for x, y in zip(a.numeric_params(), b.numeric_params()))])
    if worst > 1e-9:
        raise ValidationError("the rebuilt circuit has other angles")
    d.report.update({"largest_angle_difference": worst, "seconds": time.perf_counter() - start})
    return d


__all__ = ["Op", "SSA", "to_ssa", "check_ssa", "from_ssa", "reuse_qubits", "Function", "parse", "check_types", "Compiled", "compile_typed", "Gate", "Loop", "Decompiled", "decompile"]
