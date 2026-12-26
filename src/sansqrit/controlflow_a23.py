"""Programs with branches and loops on measured bits: typed source tree, compiler, block graph and OpenQASM 3.

``Program`` is the source form: straight sections plus ``if``/``else``, bounded ``while`` and counted ``for``.
``interpret`` runs that tree directly and exactly. ``compile_program`` folds branches whose bits are known, compiles every
straight section for a target and lowers the result to a ``FlowGraph`` of basic blocks. ``execute_graph`` runs the graph with
separate code, so the two can be compared.

A ``while`` loop always has ``max_iterations``. Runs that still want another pass then stop, and their probability is reported
as ``unfinished``; they are never counted as a normal end. ``break``, ``continue`` and arithmetic on classical bits are not supported.
"""
from __future__ import annotations

import ast
import re
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import INSTRUCTION_SET, CircuitIR
from .quantum.matrices import gate_matrix
from .quantum.parameters import Parameter, ParameterExpression, expression_from_dict
from .quantum.simulator import apply_matrix, instruction_matrix

_MAX_BLOCKS = 20_000


# ---------------------------------------------------------------- conditions
@dataclass(frozen=True)
class Condition:
    """A typed predicate on classical bits. Combine with ``&``, ``|`` and ``~``."""

    op: str                                  # "eq", "not", "and", "or"
    bits: tuple[int, ...] = ()
    value: int = 0
    args: tuple["Condition", ...] = ()

    def __post_init__(self):
        good = {"eq": bool(self.bits) and not self.args, "not": len(self.args) == 1 and not self.bits, "and": len(self.args) == 2 and not self.bits,
                "or": len(self.args) == 2 and not self.bits}.get(self.op, False)
        if not good or any(not isinstance(a, Condition) for a in self.args):
            raise ValidationError("invalid condition")
        if self.op == "eq" and (any(type(b) is not int or b < 0 for b in self.bits) or len(set(self.bits)) != len(self.bits) or type(self.value) is not int
                                or not 0 <= self.value < 1 << len(self.bits)):
            raise ValidationError("a condition compares distinct bits with a value that fits in them")

    def __and__(self, other): return Condition("and", args=(self, other))
    def __or__(self, other): return Condition("or", args=(self, other))
    def __invert__(self): return Condition("not", args=(self,))

    def __bool__(self):
        raise ValidationError("a condition has no value while the program is being built; use program.if_(...), & , | and ~")

    def uses(self) -> set[int]:
        return set(self.bits).union(*(a.uses() for a in self.args)) if self.args else set(self.bits)

    def evaluate(self, known) -> bool | None:
        """Truth value from a mapping bit -> 0/1, or None when the missing bits matter."""
        if self.op == "eq":
            seen = [(known.get(b), self.value >> k & 1) for k, b in enumerate(self.bits)]
            if any(v is not None and v != want for v, want in seen):
                return False
            return None if any(v is None for v, _ in seen) else True
        parts = [a.evaluate(known) for a in self.args]
        if self.op == "not":
            return None if parts[0] is None else not parts[0]
        decisive = self.op == "or"
        return decisive if decisive in parts else None if None in parts else not decisive

    def implied(self, truth: bool) -> dict[int, int]:
        """Bits whose value follows from the condition being true or false."""
        if self.op == "eq":
            if truth:
                return {b: self.value >> k & 1 for k, b in enumerate(self.bits)}
            return {self.bits[0]: 1 - self.value} if len(self.bits) == 1 else {}
        if self.op == "not":
            return self.args[0].implied(not truth)
        if (self.op == "and") == truth:
            return {**self.args[0].implied(truth), **self.args[1].implied(truth)}
        return {}

    def to_qasm(self, whole: int) -> str:
        if self.op == "eq":
            if self.bits == tuple(range(whole)) and whole > 1:
                return f"c == {self.value}"
            return " && ".join(f"c[{b}] == {'true' if self.value >> k & 1 else 'false'}" for k, b in enumerate(self.bits))
        parts = [f"({a.to_qasm(whole)})" for a in self.args]
        return "!" + parts[0] if self.op == "not" else (" && " if self.op == "and" else " || ").join(parts)


def bit(index: int, value: int = 1) -> Condition:
    """True when classical bit ``index`` holds ``value``."""
    return Condition("eq", (index,), value)


def register_equals(bits, value: int) -> Condition:
    """True when the listed bits, least significant first, spell ``value``."""
    return Condition("eq", tuple(bits), value)


# -------------------------------------------------------------- source tree
@dataclass
class If:
    condition: Condition
    then: list
    otherwise: list = field(default_factory=list)


@dataclass
class While:
    condition: Condition
    body: list
    max_iterations: int


@dataclass
class For:
    values: tuple[float, ...]
    body: list
    parameter: Parameter


_GATES = {n for n in dir(CircuitIR) if n in {"i", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "p", "u", "cx", "cz", "cy", "ch", "swap", "crx", "cry", "crz",
                                             "cp", "rxx", "ryy", "rzz", "ccx", "ccz", "cswap", "mcx", "mcz", "unitary", "barrier", "reset", "measure", "append"}}


class Program:
    """Builder for a structured program. Gate methods are those of ``CircuitIR``."""

    def __init__(self, n_qubits: int, n_clbits: int = 0, *, name: str = "program"):
        CircuitIR(n_qubits, n_clbits)  # validates both sizes
        self.n_qubits, self.n_clbits, self.name = n_qubits, n_clbits, name
        self.body: list = []
        self._stack = [self.body]
        self._loops = 0

    def __getattr__(self, name):
        if name not in _GATES:
            raise AttributeError(name)

        def call(*args, **kwargs):
            level = self._stack[-1]
            section = level[-1] if level and isinstance(level[-1], CircuitIR) else CircuitIR(self.n_qubits, self.n_clbits, name=self.name)
            getattr(section, name)(*args, **kwargs)
            if not (level and level[-1] is section):
                level.append(section)
            return self
        return call

    @contextmanager
    def _inside(self, node, body):
        self._stack[-1].append(node)
        self._stack.append(body)
        try:
            yield node.parameter if isinstance(node, For) else self
        finally:
            self._stack.pop()

    def _check(self, condition):
        if not isinstance(condition, Condition) or any(b >= self.n_clbits for b in condition.uses()):
            raise ValidationError("expected a condition on classical bits of this program", code="SQ-219")

    def if_(self, condition: Condition):
        self._check(condition)
        node = If(condition, [])
        return self._inside(node, node.then)

    @contextmanager
    def else_(self):
        node = self._stack[-1][-1] if self._stack[-1] else None
        if not isinstance(node, If) or node.otherwise:
            raise ValidationError("else_ must directly follow if_")
        self._stack.append(node.otherwise)
        try:
            yield self
        finally:
            self._stack.pop()

    def while_(self, condition: Condition, *, max_iterations: int):
        self._check(condition)
        if type(max_iterations) is not int or not 1 <= max_iterations <= 1_000_000:
            raise ValidationError("max_iterations must be between 1 and 1,000,000")
        node = While(condition, [], max_iterations)
        return self._inside(node, node.body)

    def for_(self, values):
        """Repeat the block for each value. The block receives a parameter to use in gate angles."""
        values = tuple(float(v) for v in values)
        if len(values) > 100_000 or not np.all(np.isfinite(values)):
            raise ValidationError("a for loop takes at most 100,000 finite values")
        self._loops += 1
        node = For(values, [], Parameter(f"k{self._loops}"))
        return self._inside(node, node.body)

    @classmethod
    def from_circuit(cls, c: CircuitIR) -> "Program":
        p = cls(c.n_qubits, c.n_clbits, name=c.name)
        p.body.append(c.copy())
        return p

    def to_circuit(self) -> CircuitIR:
        """A flat circuit with conditioned gates, when the program can be written that way. ``for`` loops are unrolled."""
        out = CircuitIR(self.n_qubits, self.n_clbits, name=self.name)

        def walk(body, condition):
            for node in body:
                if isinstance(node, CircuitIR):
                    out.global_phase += node.global_phase
                    for i in node:
                        if condition is not None and (not i.is_gate or i.condition is not None):
                            raise FeatureNotAvailableError("a branch with measurement, reset or a further condition needs the block graph")
                        out.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=condition or i.condition, matrix=i.matrix, label=i.label)
                elif isinstance(node, If) and condition is None and node.condition.op == "eq" and len(node.condition.bits) == 1:
                    (b,), v = node.condition.bits, node.condition.value
                    walk(node.then, (b, v))
                    walk(node.otherwise, (b, 1 - v))
                else:
                    raise FeatureNotAvailableError(f"a flat circuit cannot hold this {type(node).__name__.lower()}; use the block graph")
        walk(_unroll(self.body), None)
        return out

    def to_qasm3(self) -> str:
        return program_to_qasm3(self)


def _bind(body, values):
    out = []
    for node in body:
        if isinstance(node, CircuitIR):
            out.append(node.bind(values))
        elif isinstance(node, If):
            out.append(If(node.condition, _bind(node.then, values), _bind(node.otherwise, values)))
        elif isinstance(node, While):
            out.append(While(node.condition, _bind(node.body, values), node.max_iterations))
        else:
            out.append(For(node.values, _bind(node.body, values), node.parameter))
    return out


def _parameters(body) -> set:
    out = set()
    for node in body:
        if isinstance(node, CircuitIR):
            out |= set(node.parameters)
        elif isinstance(node, If):
            out |= _parameters(node.then) | _parameters(node.otherwise)
        else:
            out |= _parameters(node.body)
    return out


def _size(body) -> int:
    return sum(1 + len(n) if isinstance(n, CircuitIR) else 1 + (_size(n.then) + _size(n.otherwise) if isinstance(n, If) else _size(n.body)) for n in body)


def _unroll(body, *, when=lambda node: True):
    """Replace ``for`` loops chosen by ``when`` with their repeated bodies."""
    out = []
    for node in body:
        if isinstance(node, If):
            node = If(node.condition, _unroll(node.then, when=when), _unroll(node.otherwise, when=when))
        elif isinstance(node, While):
            node = While(node.condition, _unroll(node.body, when=when), node.max_iterations)
        elif isinstance(node, For):
            node = For(node.values, _unroll(node.body, when=when), node.parameter)
            if when(node):
                if len(node.values) * _size(node.body) > 1_000_000:
                    raise ResourceLimitExceeded("unrolling this loop would exceed 1,000,000 operations")
                for v in node.values:
                    out += _bind(node.body, {node.parameter: v})
                continue
        out.append(node)
    return out


# ------------------------------------------------------------- exact engines
class _Mixed:
    """Exact ensemble step functions on unnormalised density matrices, one per assignment of the classical bits."""

    def __init__(self, n):
        self.n, self.row = n, np.arange(1 << n)

    def section(self, circuit, bits, rho):
        """Yield (bits, rho) after a straight section."""
        n, now = self.n, {bits: rho}
        for i in circuit:
            if i.name == "barrier":
                continue
            after = {}

            def add(key, value):
                after[key] = after[key] + value if key in after else value
            if i.is_gate:
                u = instruction_matrix(i)
            for key, r in now.items():
                if i.condition is not None and key[i.condition[0]] != i.condition[1]:
                    add(key, r)
                elif i.is_gate:
                    flat = apply_matrix(r.reshape(-1), 2 * n, u, tuple(q + n for q in i.qubits))
                    add(key, apply_matrix(flat, 2 * n, u.conj(), i.qubits).reshape(r.shape))
                else:
                    parts = [(key, r)]
                    for j, q in enumerate(i.qubits):
                        parts = [piece for k, x in parts for piece in self._project(i, j, q, k, x)]
                    for k, x in parts:
                        add(k, x)
            now = after
        return now.items()

    def _project(self, i, j, q, key, r):
        for value in (0, 1):
            keep = (self.row >> q & 1) == value
            part = r * np.outer(keep, keep)
            if part.trace().real <= 1e-15:
                continue
            if i.name == "measure":
                b = i.clbits[j]
                yield key[:b] + (value,) + key[b + 1:], part
            else:
                yield key, part[np.ix_(self.row ^ 1 << q, self.row ^ 1 << q)] if value else part


def _start(n_qubits, n_clbits, initial, max_qubits):
    if n_qubits > max_qubits:
        raise ResourceLimitExceeded(f"exact evaluation of branching programs is limited to {max_qubits} qubits")
    if initial is None:
        psi = np.zeros(1 << n_qubits, complex)
        psi[0] = 1
    else:
        psi = np.asarray(initial, complex).reshape(-1)
        if psi.shape != (1 << n_qubits,) or not np.isclose(np.linalg.norm(psi), 1):
            raise ValidationError("the initial state must be a normalised vector of the program's width")
    return (0,) * n_clbits, np.outer(psi, psi.conj())


@dataclass
class ExactRun:
    """Final density matrix for every assignment of the classical bits, and those stopped by a loop bound."""

    finished: dict
    unfinished: dict
    n_clbits: int

    def probabilities(self) -> dict[str, float]:
        """Probability of each classical outcome. The keys have bit 0 on the right. Unfinished runs are not included."""
        return {"".join(map(str, reversed(k))): float(r.trace().real) for k, r in sorted(self.finished.items())}

    @property
    def unfinished_probability(self) -> float:
        return float(sum(r.trace().real for r in self.unfinished.values()))

    def distance(self, other: "ExactRun") -> float:
        """Largest difference between matching density-matrix entries over all outcomes."""
        worst = 0.0
        for a, b in ((self.finished, other.finished), (self.unfinished, other.unfinished)):
            for k in a.keys() | b.keys():
                worst = max(worst, float(np.abs(a.get(k, 0) - b.get(k, 0)).max()))
        return worst


def _merge(into, items):
    for k, r in items:
        into[k] = into[k] + r if k in into else r


def interpret(program: Program, *, initial=None, max_qubits: int = 6) -> ExactRun:
    """Run the source tree exactly, following every branch."""
    if _parameters_free(program.body):
        raise ValidationError("bind every free parameter before running the program")
    key, rho = _start(program.n_qubits, program.n_clbits, initial, max_qubits)
    engine, stuck = _Mixed(program.n_qubits), {}

    def split(condition, states):
        yes, no = {}, {}
        for k, r in states.items():
            (yes if condition.evaluate(dict(enumerate(k))) else no)[k] = r
        return yes, no

    def run(body, states, values):
        for node in body:
            if isinstance(node, CircuitIR):
                section, after = node.bind(values) if node.parameters else node, {}
                for k, r in states.items():
                    _merge(after, engine.section(section, k, r))
                states = after
            elif isinstance(node, If):
                yes, no = split(node.condition, states)
                states = run(node.then, yes, values) if yes else {}
                _merge(states, (run(node.otherwise, no, values) if no else {}).items())
            elif isinstance(node, For):
                for v in node.values:
                    states = run(node.body, states, {**values, node.parameter: v})
            else:
                done, live = {}, states
                for _ in range(node.max_iterations):
                    live, no = split(node.condition, live)
                    _merge(done, no.items())
                    if not live:
                        break
                    live = run(node.body, live, values)
                live, no = split(node.condition, live)
                _merge(done, no.items())
                _merge(stuck, live.items())
                states = done
        return dict(states)
    return ExactRun(run(program.body, {key: rho}, {}), stuck, program.n_clbits)


def _parameters_free(body, bound=frozenset()) -> set:
    out = set()
    for node in body:
        if isinstance(node, CircuitIR):
            out |= set(node.parameters) - bound
        elif isinstance(node, If):
            out |= _parameters_free(node.then, bound) | _parameters_free(node.otherwise, bound)
        elif isinstance(node, While):
            out |= _parameters_free(node.body, bound)
        else:
            out |= _parameters_free(node.body, bound | {node.parameter})
    return out


# --------------------------------------------------------------- block graph
@dataclass(frozen=True)
class Jump:
    to: int


@dataclass(frozen=True)
class Branch:
    condition: Condition
    yes: int
    no: int


@dataclass(frozen=True)
class Count:
    """Loop header: while ``counter`` has values left take the next one and go to ``body``, else reset it and go to ``exit``."""

    counter: int
    values: tuple[float, ...] | int  # a number means that many passes without a value
    parameter: Parameter | None
    body: int
    exit: int


@dataclass(frozen=True)
class Stop:
    finished: bool = True


@dataclass
class Block:
    section: CircuitIR
    end: Jump | Branch | Count | Stop


@dataclass
class FlowGraph:
    """Basic blocks, entry at block 0. Each block is a straight section followed by one typed way out."""

    n_qubits: int
    n_clbits: int
    blocks: list[Block]
    counters: int = 0

    def successors(self, k: int) -> tuple[int, ...]:
        e = self.blocks[k].end
        return (e.to,) if isinstance(e, Jump) else (e.yes, e.no) if isinstance(e, Branch) else (e.body, e.exit) if isinstance(e, Count) else ()

    def loop_heads(self) -> list[int]:
        """Blocks that some path returns to: the targets of edges into a block still open in a depth-first walk."""
        out, state, todo = set(), {}, [(0, iter(self.successors(0)))]
        state[0] = 1
        while todo:
            k, it = todo[-1]
            nxt = next(it, None)
            if nxt is None:
                state[k] = 2
                todo.pop()
            elif state.get(nxt) == 1:
                out.add(nxt)
            elif nxt not in state:
                state[nxt] = 1
                todo.append((nxt, iter(self.successors(nxt))))
        return sorted(out)

    def check(self) -> "FlowGraph":
        """Refuse a graph with bad targets, sizes, conditions, counters, unreachable blocks or no way to finish."""
        n = len(self.blocks)
        if not 1 <= n <= _MAX_BLOCKS:
            raise ValidationError("a flow graph needs 1 to 20,000 blocks")
        for k, b in enumerate(self.blocks):
            if (b.section.n_qubits, b.section.n_clbits) != (self.n_qubits, self.n_clbits):
                raise ValidationError(f"block {k} has a different width")
            if not isinstance(b.end, (Jump, Branch, Count, Stop)) or any(type(t) is not int or not 0 <= t < n for t in self.successors(k)):
                raise ValidationError(f"block {k} has an invalid exit")
            if isinstance(b.end, Branch) and any(x >= self.n_clbits for x in b.end.condition.uses()):
                raise ValidationError(f"block {k} branches on a bit that does not exist")
            if isinstance(b.end, Count) and not 0 <= b.end.counter < self.counters:
                raise ValidationError(f"block {k} uses an unknown counter")
        reach, todo = {0}, [0]
        while todo:
            for t in self.successors(todo.pop()):
                if t not in reach:
                    reach.add(t)
                    todo.append(t)
        if len(reach) != n:
            raise ValidationError(f"unreachable blocks: {sorted(set(range(n)) - reach)[:10]}")
        if not any(isinstance(b.end, Stop) for b in self.blocks):
            raise ValidationError("no block ends the program")
        return self

    def run(self, shots: int = 1024, *, seed: int | None = None, max_steps: int = 1_000_000, max_qubits: int = 20) -> dict[str, int]:
        """Sample runs one at a time on a state vector. Runs stopped by a loop bound are counted under ``"unfinished"``."""
        if type(shots) is not int or shots < 1 or self.n_qubits > max_qubits:
            raise ValidationError(f"needs at least one shot and at most {max_qubits} qubits")
        rng, counts = np.random.default_rng(seed), {}
        bound = {}
        for _ in range(shots):
            psi = np.zeros(1 << self.n_qubits, complex)
            psi[0] = 1
            bits, counters, values, k, steps = [0] * self.n_clbits, [0] * self.counters, {}, 0, 0
            while True:
                b = self.blocks[k]
                tag = (k, tuple(sorted((p.uid, v) for p, v in values.items() if p in b.section.parameters))) if b.section.parameters else (k, ())
                if tag not in bound:
                    if len(bound) > 10_000:
                        bound.clear()
                    s = b.section.bind(values) if b.section.parameters else b.section
                    bound[tag] = [(i, instruction_matrix(i) if i.is_gate else None) for i in s if i.name != "barrier"]
                for i, u in bound[tag]:
                    if i.condition is None or bits[i.condition[0]] == i.condition[1]:
                        psi = self._step(psi, i, u, bits, rng)
                steps += 1 + len(bound[tag])
                if steps > max_steps:
                    raise ResourceLimitExceeded(f"one run took more than {max_steps} steps")
                if isinstance(b.end, Stop):
                    key = "".join(map(str, reversed(bits))) if b.end.finished else "unfinished"
                    counts[key] = counts.get(key, 0) + 1
                    break
                k = _next(b.end, bits, counters, values)
        return counts

    def _step(self, psi, i, u, bits, rng):
        if i.is_gate:
            return apply_matrix(psi, self.n_qubits, u, i.qubits)
        for j, q in enumerate(i.qubits):
            t = psi.reshape(-1, 2, 1 << q)
            value = int(rng.random() < float(np.sum(np.abs(t[:, 1]) ** 2)))
            new = np.zeros_like(t)
            new[:, value if i.name == "measure" else 0] = t[:, value]
            psi = new.reshape(-1) / np.linalg.norm(new)
            if i.name == "measure":
                bits[i.clbits[j]] = value
        return psi


def _next(end, bits, counters, values) -> int:
    if isinstance(end, Jump):
        return end.to
    if isinstance(end, Branch):
        return end.yes if end.condition.evaluate(dict(enumerate(bits))) else end.no
    k, limit = counters[end.counter], end.values if isinstance(end.values, int) else len(end.values)
    if k < limit:
        counters[end.counter] = k + 1
        if end.parameter is not None:
            values[end.parameter] = end.values[k]
        return end.body
    counters[end.counter] = 0
    return end.exit


def lower(program: Program) -> FlowGraph:
    """Turn the source tree into basic blocks. Nothing is unrolled."""
    blank = lambda: CircuitIR(program.n_qubits, program.n_clbits, name=program.name)  # noqa: E731
    blocks, counters = [Block(blank(), Stop())], 0

    def new():
        if len(blocks) >= _MAX_BLOCKS:
            raise ResourceLimitExceeded("the program needs more than 20,000 blocks")
        blocks.append(Block(blank(), Stop()))
        return len(blocks) - 1

    def walk(body, at):
        nonlocal counters
        for node in body:
            if isinstance(node, CircuitIR):
                if len(blocks[at].section):
                    nxt = new()
                    blocks[at].end = Jump(nxt)
                    at = nxt
                blocks[at].section = node.copy()
            elif isinstance(node, If):
                yes, after = new(), new()
                no = new() if node.otherwise else after
                blocks[at].end = Branch(node.condition, yes, no)
                blocks[walk(node.then, yes)].end = Jump(after)
                if node.otherwise:
                    blocks[walk(node.otherwise, no)].end = Jump(after)
                at = after
            else:
                head, first, after = new(), new(), new()
                blocks[at].end = Jump(head)
                number, counters = counters, counters + 1
                if isinstance(node, For):
                    blocks[head].end = Count(number, node.values, node.parameter, first, after)
                else:
                    # test, then count the pass; a pass beyond the bound goes to a block that ends the run as unfinished
                    guard, stuck, leave = new(), new(), new()
                    blocks[head].end = Branch(node.condition, guard, leave)
                    blocks[guard].end = Count(number, node.max_iterations, None, first, stuck)
                    blocks[stuck].end = Stop(False)
                    # leaving normally must also reset the counter, so that an enclosing loop can enter again
                    blocks[leave].end = Count(number, 0, None, after, after)
                blocks[walk(node.body, first)].end = Jump(head)
                at = after
        return at
    walk(program.body, 0)
    return _tidy(FlowGraph(program.n_qubits, program.n_clbits, blocks, counters))


def _tidy(g: FlowGraph) -> FlowGraph:
    """Skip empty jump blocks, join chains and drop blocks that cannot be reached."""
    def target(k):
        seen = set()
        while isinstance(g.blocks[k].end, Jump) and not len(g.blocks[k].section) and k not in seen:
            seen.add(k)
            k = g.blocks[k].end.to
        return k

    def redirect(end, f):
        if isinstance(end, Jump):
            return Jump(f(end.to))
        if isinstance(end, Branch):
            return Branch(end.condition, f(end.yes), f(end.no))
        if isinstance(end, Count):
            return Count(end.counter, end.values, end.parameter, f(end.body), f(end.exit))
        return end
    for b in g.blocks:
        b.end = redirect(b.end, target)
    order, seen = [], set()
    todo = [target(0)]
    entries = {}
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        order.append(k)
        for t in g.successors(k):
            entries[t] = entries.get(t, 0) + 1
            todo.append(t)
    joined = set()
    for k in order:
        while k not in joined and isinstance(g.blocks[k].end, Jump) and entries[g.blocks[k].end.to] == 1 and g.blocks[k].end.to not in (k, order[0]):
            t = g.blocks[k].end.to
            if t in joined:
                break
            section = g.blocks[k].section.compose(g.blocks[t].section)
            g.blocks[k] = Block(section, g.blocks[t].end)
            joined.add(t)
    keep = [k for k in order if k not in joined]
    place = {k: j for j, k in enumerate(keep)}
    return FlowGraph(g.n_qubits, g.n_clbits, [Block(g.blocks[k].section, redirect(g.blocks[k].end, place.__getitem__)) for k in keep], g.counters).check()


def execute_graph(g: FlowGraph, *, initial=None, max_qubits: int = 6, max_visits: int = 2_000_000) -> ExactRun:
    """Run a block graph exactly. Every (block, bits, counters) state is advanced once per arrival."""
    g.check()
    key, rho = _start(g.n_qubits, g.n_clbits, initial, max_qubits)
    engine = _Mixed(g.n_qubits)
    done, stuck, visits = {}, {}, 0
    live = {(0, key, (0,) * g.counters): (rho, {})}
    while live:
        after = {}
        for (k, bits, counters), (r, values) in live.items():
            visits += 1
            if visits > max_visits:
                raise ResourceLimitExceeded("exact execution of the graph exceeded its step limit")
            b = g.blocks[k]
            section = b.section.bind(values) if b.section.parameters else b.section
            for new, x in engine.section(section, bits, r):
                if isinstance(b.end, Stop):
                    _merge(done if b.end.finished else stuck, [(new, x)])
                    continue
                count, held = list(counters), dict(values)
                t = _next(b.end, new, count, held)
                # the counters fix every loop value in scope, so states that agree on them can be added
                tag = (t, new, tuple(count))
                after[tag] = (after[tag][0] + x, held) if tag in after else (x, held)
        live = after
    return ExactRun(done, stuck, g.n_clbits)


# ------------------------------------------------------------------ compiler
@dataclass
class CompiledProgram:
    program: Program
    graph: FlowGraph
    report: dict


def _written(body) -> set[int]:
    out = set()
    for node in body:
        if isinstance(node, CircuitIR):
            out |= {b for i in node for b in i.clbits}
        elif isinstance(node, If):
            out |= _written(node.then) | _written(node.otherwise)
        else:
            out |= _written(node.body)
    return out


def _fold(body, known, report):
    """Remove branches, loops and conditions decided by bits whose value is certain. Returns (body, known bits after it)."""
    out, known = [], dict(known)
    for node in body:
        if isinstance(node, CircuitIR):
            section = CircuitIR(node.n_qubits, node.n_clbits, name=node.name, global_phase=node.global_phase)
            for i in node:
                condition = i.condition
                if condition is not None and condition[0] in known:
                    report["conditions_decided"] += 1
                    if known[condition[0]] != condition[1]:
                        continue
                    condition = None
                section.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=condition, matrix=i.matrix, label=i.label)
                for b in i.clbits:
                    known.pop(b, None)
            out.append(section)
        elif isinstance(node, If):
            value = node.condition.evaluate(known)
            if value is not None:
                report["branches_removed"] += 1
                inner, known = _fold(node.then if value else node.otherwise, known, report)
                out += inner
                continue
            then, a = _fold(node.then, {**known, **node.condition.implied(True)}, report)
            otherwise, b = _fold(node.otherwise, {**known, **node.condition.implied(False)}, report)
            known = {k: v for k, v in a.items() if b.get(k) == v}
            out.append(If(node.condition, then, otherwise))
        else:
            if isinstance(node, For) and not node.values or isinstance(node, While) and node.condition.evaluate(known) is False:
                report["loops_removed"] += 1
                continue
            changed = _written(node.body)
            known = {k: v for k, v in known.items() if k not in changed}  # true at the start of every pass
            if isinstance(node, For):
                inner, known = _fold(node.body, known, report)
                out.append(For(node.values, inner, node.parameter))
            else:
                inner, _ = _fold(node.body, {**known, **node.condition.implied(True)}, report)
                known = {**known, **node.condition.implied(False)}
                out.append(While(node.condition, inner, node.max_iterations))
    return out, known


def _join(body, compile_section):
    out = []
    for node in body:
        if isinstance(node, CircuitIR):
            if out and isinstance(out[-1], CircuitIR):
                out[-1] = out[-1].compose(node)
            else:
                out.append(node)
        elif isinstance(node, If):
            out.append(If(node.condition, _join(node.then, compile_section), _join(node.otherwise, compile_section)))
        elif isinstance(node, While):
            out.append(While(node.condition, _join(node.body, compile_section), node.max_iterations))
        else:
            out.append(For(node.values, _join(node.body, compile_section), node.parameter))
    return [compile_section(n) if isinstance(n, CircuitIR) else n for n in out]


def _operations(body) -> int:
    return sum(len(n) if isinstance(n, CircuitIR) else _operations(n.then) + _operations(n.otherwise) if isinstance(n, If) else _operations(n.body) for n in body)


def compile_program(program: Program, *, target=None, optimize: bool = True, verify: bool = False) -> CompiledProgram:
    """Compile for a ``CompilerTarget``. Routing returns every qubit to its place inside each section, so paths can meet safely.

    ``verify=True`` compares the graph with the interpreter on the zero state and on two random input states. A random input
    tells two different programs apart with probability one; the test is limited to 6 qubits.
    """
    from .compiler import CompilerTarget, compile_circuit
    target = target or CompilerTarget()
    if _parameters_free(program.body):
        raise ValidationError("bind every free parameter before compiling the program")
    report = {"branches_removed": 0, "loops_removed": 0, "conditions_decided": 0, "operations_before": _operations(program.body)}
    body = program.body
    if target.basis is not None:  # a changing angle has no fixed lowering to most gate sets
        body = _unroll(body, when=lambda node: node.parameter in _parameters(node.body))
    if optimize:
        body, _ = _fold(body, dict.fromkeys(range(program.n_clbits), 0), report)

    def one(section):
        return compile_circuit(section, target=target, optimize=optimize).circuit if len(section) else section
    out = Program(program.n_qubits, program.n_clbits, name=program.name)
    out.body = _join(body, one)
    out._stack = [out.body]
    graph = lower(out)
    report.update(operations_after=_operations(out.body), blocks=len(graph.blocks), loops=len(graph.loop_heads()), target=target.name, verification="not_requested")
    if verify:
        rng, worst = np.random.default_rng(20260729), 0.0
        for k in range(3):
            psi = None
            if k:
                psi = rng.normal(size=1 << program.n_qubits) + 1j * rng.normal(size=1 << program.n_qubits)
                psi /= np.linalg.norm(psi)
            worst = max(worst, interpret(program, initial=psi).distance(execute_graph(graph, initial=psi)))
        if worst > 1e-9:
            raise ValidationError(f"the compiled program differs from its source by {worst:.3g}")
        report["verification"] = f"interpreter and graph agree within {worst:.1e}"
    return CompiledProgram(out, graph, report)


# ---------------------------------------------------------------- OpenQASM 3
def program_to_qasm3(program: Program) -> str:
    """OpenQASM 3 text with ``if``, ``while`` and ``for``.

    Loops over whole numbers stay loops; others are unrolled. The language has no bound on ``while``, so it is written as a
    comment that ``program_from_qasm3`` reads back. Global phases are dropped: no measurement can see them.
    """
    from .quantum.qasm_io import _ins_to_qasm
    if _parameters_free(program.body):
        raise ValidationError("bind every free parameter before exporting the program")
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{program.n_qubits}] q;"] + ([f"bit[{program.n_clbits}] c;"] if program.n_clbits else [])

    def walk(body, pad):
        for node in body:
            if isinstance(node, CircuitIR):
                for i in node:
                    if i.name == "CU":
                        raise ValidationError("QASM3 CU phase-bearing gate unsupported", code="SQ-232")
                    lines.extend(pad + s for s in _ins_to_qasm(i, 3, node).split("\n"))
                continue
            if isinstance(node, If):
                lines.append(f"{pad}if ({node.condition.to_qasm(program.n_clbits)}) {{")
                walk(node.then, pad + "  ")
                if node.otherwise:
                    lines.append(pad + "} else {")
                    walk(node.otherwise, pad + "  ")
            elif isinstance(node, While):
                lines.append(f"{pad}// sansqrit max_iterations={node.max_iterations}")
                lines.append(f"{pad}while ({node.condition.to_qasm(program.n_clbits)}) {{")
                walk(node.body, pad + "  ")
            else:
                lines.append(f"{pad}for int {node.parameter.name} in {{{', '.join(str(int(v)) for v in node.values)}}} {{")
                walk(node.body, pad + "  ")
            lines.append(pad + "}")
    walk(_unroll(program.body, when=lambda n: not n.values or any(v != int(v) for v in n.values)), "")
    return "\n".join(lines) + "\n"


def program_to_qiskit(program: Program):
    """A Qiskit circuit with ``if_test``, ``while_loop`` and ``for_loop``, compound conditions included.

    Qiskit has no bound on ``while`` either, so the exported loop runs until its condition fails. Global phases inside
    branches and loops are dropped.
    """
    from .interop import _need, build_qiskit
    _need("qiskit", "qiskit", "Qiskit")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr
    if _parameters_free(program.body):
        raise ValidationError("bind every free parameter before exporting the program")
    qc = QuantumCircuit(program.n_qubits, program.n_clbits, name=program.name)

    def convert(c):
        if c.op == "eq":
            if len(c.bits) == 1:
                return expr.lift(qc.clbits[c.bits[0]]) if c.value else expr.logic_not(qc.clbits[c.bits[0]])
            parts = [convert(bit(b, c.value >> k & 1)) for k, b in enumerate(c.bits)]
        else:
            parts = [convert(a) for a in c.args]
        if c.op == "not":
            return expr.logic_not(parts[0])
        while len(parts) > 1:
            parts[:2] = [(expr.logic_or if c.op == "or" else expr.logic_and)(parts[0], parts[1])]
        return parts[0]

    def gate(i, loops):
        # one instruction at a time: QuantumCircuit.compose cannot map classical bits inside a control-flow block (Qiskit 2.6)
        one = CircuitIR(program.n_qubits, program.n_clbits).append(i.name, i.qubits, i.params, clbits=i.clbits, matrix=i.matrix, label=i.label)
        built = build_qiskit(one)
        built = built.assign_parameters({q: loops[q.name] for q in built.parameters})
        for item in built.data:
            qc.append(item.operation, [built.find_bit(q).index for q in item.qubits], [built.find_bit(x).index for x in item.clbits])

    def walk(body, loops):
        for node in body:
            if isinstance(node, CircuitIR):
                for i in node:
                    if i.condition is None:
                        gate(i, loops)
                    else:
                        with qc.if_test((qc.clbits[i.condition[0]], i.condition[1])):
                            gate(i, loops)
            elif isinstance(node, If):
                with qc.if_test(convert(node.condition)) as otherwise:
                    walk(node.then, loops)
                if node.otherwise:
                    with otherwise:
                        walk(node.otherwise, loops)
            elif isinstance(node, While):
                with qc.while_loop(convert(node.condition)):
                    walk(node.body, loops)
            else:
                with qc.for_loop([int(v) for v in node.values]) as k:
                    walk(node.body, {**loops, node.parameter.name: k})
    walk(_unroll(program.body, when=lambda n: not n.values or any(v != int(v) for v in n.values)), {})
    return qc


def _parse_condition(text: str, cregs: dict) -> Condition:
    source = re.sub(r"!(?!=)", " not ", text.replace("&&", " and ").replace("||", " or "))
    try:
        tree = ast.parse(source.strip(), mode="eval").body
    except SyntaxError:
        raise ValidationError(f"cannot read the condition {text!r}", code="SQ-244") from None

    def operand(n):
        if isinstance(n, ast.Name) and n.id in cregs:
            return list(cregs[n.id])
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in cregs and isinstance(n.slice, ast.Constant) \
                and type(n.slice.value) is int and 0 <= n.slice.value < len(cregs[n.value.id]):
            return [cregs[n.value.id][n.slice.value]]
        return None

    def walk(n):
        if isinstance(n, ast.BoolOp):
            parts = [walk(v) for v in n.values]
            while len(parts) > 1:
                parts[:2] = [Condition("and" if isinstance(n.op, ast.And) else "or", args=(parts[0], parts[1]))]
            return parts[0]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            return ~walk(n.operand)
        bits = operand(n)
        if bits is not None and len(bits) == 1:
            return bit(bits[0])
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Eq, ast.NotEq)):
            bits, right = operand(n.left), n.comparators[0]
            value = {"true": 1, "false": 0}.get(right.id) if isinstance(right, ast.Name) else right.value if isinstance(right, ast.Constant) else None
            if bits is not None and type(value) is int:
                c = register_equals(bits, value)
                return ~c if isinstance(n.ops[0], ast.NotEq) else c
        raise ValidationError(f"unsupported condition {text!r}", code="SQ-244")
    return walk(tree)


def _group(text: str, at: int) -> int:
    """Index just after the bracket that closes the one at ``at``."""
    pairs, depth = {"(": ")", "{": "}"}, 0
    for k in range(at, len(text)):
        depth += (text[k] == text[at]) - (text[k] == pairs[text[at]])
        if depth == 0:
            return k + 1
    raise ValidationError("unbalanced brackets", code="SQ-244")


def _statements(text: str) -> list[str]:
    """Split a block into statements, keeping ``for int k in {0, 1}`` together with its body."""
    from .quantum.qasm_io import _split_statements
    out = []
    for s in filter(None, (s.strip() for s in _split_statements(text))):
        if out and re.fullmatch(r"for\b[^{}]*\bin\s*\{[^{}]*\}", out[-1]):
            out[-1] += " " + s
        else:
            out.append(s)
    return out


def program_from_qasm3(text: str, *, max_iterations: int = 1000) -> Program:
    """Read OpenQASM 3 with nested ``if``/``else``, ``while`` and ``for int``. Everything else follows the strict circuit reader.

    ``max_iterations`` applies to loops that carry no ``// sansqrit max_iterations=N`` comment.
    """
    from .quantum.qasm_io import _COMMENT, parse_qasm
    text = re.sub(r"//[ \t]*sansqrit max_iterations=(\d+)[ \t]*(?=\r?$)", r"@bound \1;", text, flags=re.M)
    top = _statements(_COMMENT.sub("", text))
    if not top or not re.fullmatch(r"OPENQASM\s+3(\.\d+)?\s*;", top[0]):
        raise ValidationError("an OpenQASM 3 header is required", code="SQ-240")
    top[0] = "OPENQASM 3.0;"
    declaration = re.compile(r"(include|qubit|bit)\b")
    split = next((k for k, s in enumerate(top) if k and not declaration.match(s)), len(top))
    head, body = top[:split], top[split:]
    empty = parse_qasm("\n".join(head))
    cregs, used = {}, 0
    for s in head:
        m = re.fullmatch(r"bit\s*\[(\d+)\]\s*(\w+)\s*;", s)
        if m:
            cregs[m.group(2)] = range(used, used + int(m.group(1)))
            used += int(m.group(1))
    out = Program(empty.n_qubits, empty.n_clbits, name="qasm_import")

    def straight(lines, loops):
        extra = [f"input float[64] {n};" for n in loops]
        c = parse_qasm("\n".join(head + extra + lines))
        symbols = {(p.name, p.uid): loops[p.name] for p in c.parameters}
        for i in c:
            i.params = tuple(expression_from_dict(p.to_dict(), symbols) if isinstance(p, ParameterExpression) else p for p in i.params)
        return c

    def walk(statements, loops, depth):
        if depth > 50:
            raise ResourceLimitExceeded("blocks are nested more than 50 deep")
        level, lines, bound = out._stack[-1], [], None

        def flush():
            if lines:
                level.append(straight(lines, loops))
                lines.clear()

        def inner(source, to, names):
            source = source.strip()
            out._stack.append(to)
            walk(_statements(source[1:-1] if source.startswith("{") else source), names, depth + 1)
            out._stack.pop()
        k = 0
        while k < len(statements):
            s = statements[k]
            k += 1
            m = re.match(r"@bound (\d+);$", s)
            if m:
                bound = int(m.group(1))
                continue
            word = re.match(r"(if|while|for|else|break|continue|switch|def|gate|let|box)\b", s)
            if bound is not None and not (word and word.group(1) == "while"):
                raise ValidationError("a max_iterations comment must stand directly before its while loop", code="SQ-244")
            if not word:
                if re.match(r"(include|qubit|bit|input|output|int|uint|float|bool|angle|const)\b", s):
                    raise ValidationError(f"declarations must come first and be registers: {s[:60]!r}", code="SQ-243")
                lines.append(s)
                continue
            flush()
            word = word.group(1)
            if word in ("if", "while"):
                at = re.match(r"\w+\s*", s).end()
                if s[at:at + 1] != "(":
                    raise ValidationError(f"{word} needs a condition in brackets", code="SQ-244")
                end = _group(s, at)
                condition, rest = _parse_condition(s[at + 1:end - 1], cregs), s[end:]
                if word == "while":
                    limit, bound = max_iterations if bound is None else bound, None
                    with out.while_(condition, max_iterations=limit):
                        node = out._stack[-2][-1]
                    inner(rest, node.body, loops)
                    continue
                with out.if_(condition):
                    node = out._stack[-2][-1]
                inner(rest, node.then, loops)
                if k < len(statements) and re.match(r"else\b", statements[k]):
                    inner(statements[k][4:], node.otherwise, loops)
                    k += 1
            elif word == "for":
                m = re.match(r"for\s+u?int(?:\s*\[\d+\])?\s+([A-Za-z_]\w*)\s+in\s*(?:\{([^{}]*)\}|\[([^\]]*)\])\s*", s)
                if not m or m.group(1) in loops or m.group(1) in cregs or m.group(1) in {"q", "pi", "e"}:
                    raise ValidationError(f"unsupported for loop: {s[:60]!r}", code="SQ-244")
                try:
                    if m.group(2) is not None:
                        values = [int(v) for v in m.group(2).split(",") if v.strip()]
                    else:
                        parts = [int(v) for v in m.group(3).split(":")]
                        first, step, last = (parts[0], 1, parts[1]) if len(parts) == 2 else parts
                        values = range(first, last + (1 if step > 0 else -1), step)  # both ends are included in OpenQASM
                except ValueError:
                    raise ValidationError("for loops need whole-number values", code="SQ-244") from None
                with out.for_(values) as parameter:
                    node = out._stack[-2][-1]
                inner(s[m.end():], node.body, {**loops, m.group(1): parameter})
            else:
                raise FeatureNotAvailableError(f"'{word}' is not supported in imported programs")
        if bound is not None:
            raise ValidationError("a max_iterations comment has no while loop after it", code="SQ-244")
        flush()
    walk(body, {}, 0)
    return out


__all__ = ["Condition", "bit", "register_equals", "If", "While", "For", "Program", "ExactRun", "interpret", "Jump", "Branch", "Count", "Stop", "Block", "FlowGraph",
           "lower", "execute_graph", "CompiledProgram", "compile_program", "program_to_qasm3", "program_from_qasm3", "program_to_qiskit"]
