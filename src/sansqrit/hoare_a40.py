"""Hoare logic for programs with measurements, branches and loops: statements that hold for every input state.

    p = Program(3, 2); ...                                                     # teleportation
    before = Assertion.vector(3, 2, state, [0]) & Assertion.stabilizer(3, 2, ["X1 X2", "Z1 Z2"])
    r = verify_triple(before, p, Assertion.vector(3, 2, state, [2]))           # {before} p {after}
    r.valid, r.margin, r.witness                                               # a state and bits that break it, if there are any

An assertion gives every value of the classical bits a matrix between 0 and 1. The number tr(M rho) says how much the state rho has
the property; for a projector 1 means "certainly". The triple {P} S {Q} holds if P promises no more before S than Q gives after it.
It is decided by going backwards: ``weakest_precondition(S, Q)`` is the best P there is, made one statement after the other.

Loops: a ``while`` loop of a Program has a largest number of passes, and all of them are followed. A run that is stopped by that
number breaks the triple, unless ``partial=True``. With an invariant for a loop the answer holds for any number of passes; the
invariant must be kept by the body and must give Q when the loop ends, and both are checked.

Numbers are floating point with a tolerance of 1e-9, for up to 6 qubits and 8 classical bits.
References: https://arxiv.org/abs/0906.4586 (the logic), https://arxiv.org/abs/1911.12557 (expected costs)
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

from .controlflow_a23 import Condition, For, If, Program, While, _parameters_free, bit, interpret
from .errors import ResourceLimitExceeded, UnboundParameterError, ValidationError
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import apply_matrix, instruction_matrix

TOLERANCE = 1e-9
MAX_QUBITS, MAX_CLBITS = 6, 8
Bits = tuple


def _keys(n: int):
    return product((0, 1), repeat=n)


@dataclass(frozen=True, eq=False)
class Assertion:
    """One matrix between 0 and 1 for each value of the classical bits; bit 0 comes first in the key. Missing ones are 0 ("false")."""

    n_qubits: int
    n_clbits: int
    parts: Mapping[Bits, np.ndarray]

    def __post_init__(self) -> None:
        if not 1 <= self.n_qubits <= MAX_QUBITS or not 0 <= self.n_clbits <= MAX_CLBITS:
            raise ResourceLimitExceeded(f"assertions are for 1 to {MAX_QUBITS} qubits and at most {MAX_CLBITS} classical bits")
        clean = {}
        for k, m in self.parts.items():
            m = np.asarray(m, complex)
            if len(k) != self.n_clbits or m.shape != (1 << self.n_qubits,) * 2 or not np.allclose(m, m.conj().T, atol=1e-8):
                raise ValidationError("an assertion needs a Hermitian matrix of the right size for each value of the bits")
            low, *_, high = np.linalg.eigvalsh(m)
            if low < -1e-8 or high > 1 + 1e-8:
                raise ValidationError(f"the matrices of an assertion must lie between 0 and 1; found {low:.3g} to {high:.3g}")
            if high > 1e-14:
                clean[tuple(k)] = m
        object.__setattr__(self, "parts", clean)

    # ------------------------------------------------------------- making them
    @classmethod
    def matrix(cls, n_qubits: int, n_clbits: int, m: Any) -> "Assertion":
        """The same matrix for all values of the bits."""
        return cls(n_qubits, n_clbits, {k: np.asarray(m, complex) for k in _keys(n_clbits)})

    @classmethod
    def true(cls, n_qubits: int, n_clbits: int = 0) -> "Assertion":
        return cls.matrix(n_qubits, n_clbits, np.eye(1 << n_qubits))

    @classmethod
    def vector(cls, n_qubits: int, n_clbits: int, state: Any, qubits: Sequence[int] | None = None) -> "Assertion":
        """The listed qubits are in this pure state. The first one belongs to the last binary digit of the index."""
        q = tuple(range(n_qubits)) if qubits is None else tuple(qubits)
        v = np.asarray(state, complex).reshape(-1)
        if len(set(q)) != len(q) or any(not 0 <= x < n_qubits for x in q) or v.shape != (1 << len(q),) or not np.isclose(np.linalg.norm(v), 1):
            raise ValidationError("give a normalised vector that fits to the listed qubits")
        return cls.matrix(n_qubits, n_clbits, _spread(np.outer(v, v.conj()), q, n_qubits))

    @classmethod
    def stabilizer(cls, n_qubits: int, n_clbits: int, paulis: Sequence[str]) -> "Assertion":
        """All of these commuting products have the value +1: "X0 X1", "-Z2"."""
        m = np.eye(1 << n_qubits, dtype=complex)
        for text in paulis:
            p = _pauli(text, n_qubits)
            if not np.allclose(p @ m, m @ p):
                raise ValidationError(f"{text!r} does not commute with the products before it")
            m = m @ (np.eye(1 << n_qubits) + p) / 2
        return cls.matrix(n_qubits, n_clbits, m)

    def when(self, condition: Condition) -> "Assertion":
        """This, and the condition on the classical bits holds."""
        return Assertion(self.n_qubits, self.n_clbits, {k: m for k, m in self.parts.items() if condition.evaluate(dict(enumerate(k)))})

    def __and__(self, other: "Assertion") -> "Assertion":
        """Both hold. The matrices must commute; otherwise "and" has no such simple meaning."""
        self._fits(other)
        out = {}
        for k in self.parts.keys() & other.parts.keys():
            a, b = self.parts[k], other.parts[k]
            if not np.allclose(a @ b, b @ a, atol=1e-9):
                raise ValidationError("these assertions do not commute")
            out[k] = a @ b
        return Assertion(self.n_qubits, self.n_clbits, out)

    def __or__(self, other: "Assertion") -> "Assertion":
        """One or the other, for assertions about different values of the classical bits."""
        self._fits(other)
        if self.parts.keys() & other.parts.keys():
            raise ValidationError("the two sides must belong to different values of the classical bits")
        return Assertion(self.n_qubits, self.n_clbits, {**self.parts, **other.parts})

    def _fits(self, other: "Assertion") -> None:
        if (self.n_qubits, self.n_clbits) != (other.n_qubits, other.n_clbits):
            raise ValidationError("the assertions are about programs of different sizes")

    def value(self, rho: Any, bits: Bits) -> float:
        """How much a state has this property. A vector or a density matrix."""
        rho = np.asarray(rho, complex)
        rho = np.outer(rho, rho.conj()) if rho.ndim == 1 else rho
        m = self.parts.get(tuple(bits))
        return 0.0 if m is None else float(np.real(np.sum(m * rho.T)))

    def implies(self, other: "Assertion") -> tuple[float, Bits, np.ndarray]:
        """The smallest value of (other - self) over all states, the bits and the state that give it. Implied if it is not negative."""
        self._fits(other)
        best = (math.inf, (0,) * self.n_clbits, np.eye(1 << self.n_qubits)[0])
        zero = np.zeros((1 << self.n_qubits,) * 2)
        for k in _keys(self.n_clbits):
            if k in self.parts:
                w, v = np.linalg.eigh(other.parts.get(k, zero) - self.parts[k])
                if w[0] < best[0]:
                    best = float(w[0]), k, v[:, 0]
        return best if best[0] < math.inf else (0.0, *best[1:])


def _spread(m: np.ndarray, q: Sequence[int], n: int) -> np.ndarray:
    d = 1 << n
    return apply_matrix(np.eye(d, dtype=complex).reshape(-1), 2 * n, m, tuple(x + n for x in q)).reshape(d, d)


def _pauli(text: str, n: int) -> np.ndarray:
    body, sign = text.strip(), 1
    if body[:1] in "+-":
        sign, body = -1 if body[0] == "-" else 1, body[1:]
    parts = re.findall(r"([XYZ])(\d+)", body)
    if not parts or re.sub(r"[XYZ]\d+", "", body).strip(" *") or len({q for _, q in parts}) != len(parts) or any(int(q) >= n for _, q in parts):
        raise ValidationError(f"cannot read {text!r}; write products like 'X0 X1' or '-Z2'")
    one = {"X": [[0, 1], [1, 0]], "Y": [[0, -1j], [1j, 0]], "Z": [[1, 0], [0, -1]]}
    m = np.eye(1 << n, dtype=complex)
    for p, q in parts:
        m = m @ _spread(np.array(one[p], complex), (int(q),), n)
    return sign * m


# ------------------------------------------------------------------- backwards through a program
class _Backwards:
    """Works on plain dicts bits -> matrix. ``weights`` adds the cost of the executed gates, which gives expected costs."""

    def __init__(self, program: Program, partial: bool, invariants: Mapping[int, Assertion], weights: Mapping[str, float] | None = None):
        self.n, self.c, self.partial, self.weights = program.n_qubits, program.n_clbits, partial, weights
        self.d = 1 << self.n
        self.row = np.arange(self.d)
        self.outline: list[Step] = []
        self.invariants, self.loops, self.conditions = dict(invariants), 0, []
        self.quiet = 0

    def _note(self, rule: str, text: str, pre: dict, post: dict, node: Any = None, values: Any = None) -> None:
        if not self.quiet and self.weights is None:
            self.outline.append(Step(rule, text, pre, post, node, values))

    def _gate(self, m: np.ndarray, i: Any) -> np.ndarray:  # u^dagger m u
        u, n = instruction_matrix(i), self.n
        left = apply_matrix(m.reshape(-1), 2 * n, u.conj().T, tuple(q + n for q in i.qubits))
        return apply_matrix(left, 2 * n, u.T, i.qubits).reshape(self.d, self.d)

    def section(self, c: CircuitIR, post: dict) -> dict:
        now = post
        for i in reversed(list(c)):
            if i.name == "barrier":
                continue
            cost = self.weights.get(i.name, self.weights.get("", 0.0)) if self.weights is not None else 0.0
            if i.is_gate:
                now = {k: m if i.condition is not None and k[i.condition[0]] != i.condition[1] else self._gate(m, i) + cost * np.eye(self.d) for k, m in now.items()}
            else:
                for j, q in reversed(list(enumerate(i.qubits))):
                    keep = [np.outer(x, x) for x in ((self.row >> q & 1) == 0, (self.row >> q & 1) == 1)]
                    after = {}
                    for k, m in now.items():
                        if i.name == "measure":
                            b = i.clbits[j]
                            after[k] = sum(keep[v] * now[k[:b] + (v,) + k[b + 1:]] for v in (0, 1))
                        else:
                            low = keep[0] * m
                            after[k] = low + low[np.ix_(self.row ^ 1 << q, self.row ^ 1 << q)]
                        if j == 0 and cost:
                            after[k] = after[k] + cost * np.eye(self.d)
                    now = after
        return now

    def body(self, body: list, post: dict, values: dict) -> dict:
        for node in reversed(body):
            pre = self.statement(node, post, values)
            if isinstance(node, CircuitIR):
                self._note("sequence", ", ".join(f"{i.name.lower()} {' '.join(map(str, i.qubits))}" for i in list(node)[:6]) + (" ..." if len(node) > 6 else ""), pre, post, node, values)
            post = pre
        return post

    def _split(self, condition: Condition, yes: dict, no: dict) -> dict:
        return {k: (yes if condition.evaluate(dict(enumerate(k))) else no)[k] for k in yes}

    def statement(self, node: Any, post: dict, values: dict) -> dict:
        if isinstance(node, CircuitIR):
            return self.section(node.bind(values) if node.parameters else node, post)
        if isinstance(node, If):
            pre = self._split(node.condition, self.body(node.then, post, values), self.body(node.otherwise, post, values))
            self._note("if", "if", pre, post, node, values)
            return pre
        if isinstance(node, For):
            self.quiet += 1
            pre = post
            for v in reversed(node.values):
                pre = self.body(node.body, pre, {**values, node.parameter: v})
            self.quiet -= 1
            self._note("for", f"for, {len(node.values)} values", pre, post, node, values)
            return pre
        number = self.loops
        self.loops += 1
        zero = {k: np.zeros((self.d, self.d), complex) for k in post}
        if number in self.invariants:
            inv = {k: self.invariants[number].parts.get(k, zero[k]) for k in post}
            before = self.body(node.body, inv, values)
            for what, wanted, given in (("kept by the body", True, before), ("enough after the loop", False, post)):
                worst, bits, state = 0.0, (0,) * self.c, None
                for k in post:
                    if bool(node.condition.evaluate(dict(enumerate(k)))) == wanted:
                        w, v = np.linalg.eigh(given[k] - inv[k])
                        if state is None or w[0] < worst:
                            worst, bits, state = float(w[0]), k, v[:, 0]
                self.conditions.append({"loop": number, "what": what, "margin": worst, "holds": worst >= -TOLERANCE, "bits": bits, "state": state})
            self._note("while with invariant", "while", inv, post, node, values)
            return inv
        self.quiet += 1
        again = {k: np.eye(self.d, dtype=complex) for k in post} if self.partial else zero
        now = self._split(node.condition, again, post)
        for _ in range(node.max_iterations):
            loops = self.loops
            new = self._split(node.condition, self.body(node.body, now, values), post)
            self.loops = loops  # the loops inside keep their numbers
            change = max(float(abs(new[k] - now[k]).max()) for k in post)
            now = new
            if change < 1e-14:
                break
        self.quiet -= 1
        self.loops += _loops(node.body)
        self._note("while", f"while, at most {node.max_iterations} passes", now, post, node, values)
        return now


def _loops(body: list) -> int:
    out = 0
    for node in body:
        if isinstance(node, If):
            out += _loops(node.then) + _loops(node.otherwise)
        elif isinstance(node, For):
            out += _loops(node.body)
        elif isinstance(node, While):
            out += 1 + _loops(node.body)
    return out


@dataclass(frozen=True, eq=False)
class Step:
    """One statement with what must hold before and after it."""

    rule: str
    text: str
    before: Mapping[Bits, np.ndarray]
    after: Mapping[Bits, np.ndarray]
    node: Any = field(repr=False, default=None)
    values: Any = field(repr=False, default=None)


@dataclass(frozen=True, eq=False)
class TripleResult:
    """``margin`` is the smallest amount by which the state after the program is better than promised; negative: the triple fails.

    ``outline`` lists the statements from the first to the last with their assertions. ``conditions`` belong to invariants.
    """

    valid: bool
    margin: float
    witness: dict[str, Any] | None
    precondition: Assertion
    outline: tuple[Step, ...]
    conditions: tuple[dict[str, Any], ...]
    partial: bool
    seconds: float

    def __bool__(self) -> bool:
        return self.valid

    def check_outline(self, *, states: int = 3, seed: int = 0) -> bool:
        """Run every statement forwards on random states, with the engine of ``interpret``, and compare with its assertions."""
        rng = np.random.default_rng(seed)
        for s in self.outline:
            if s.rule == "while with invariant":
                continue  # proved by its two conditions, not by equality
            n, c = self.precondition.n_qubits, self.precondition.n_clbits
            for _ in range(states):
                psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
                psi /= np.linalg.norm(psi)
                bits = tuple(int(b) for b in rng.integers(0, 2, c))
                reached = _forwards(s.node, s.values or {}, n, c, psi, bits, s.after, self.partial)
                promised = float(np.real(psi.conj() @ s.before[bits] @ psi))
                if reached is not None and abs(reached - promised) > 1e-8:
                    return False
        return True


def _forwards(node: Any, values: dict, n: int, c: int, psi: np.ndarray, bits: Bits, after: Mapping[Bits, np.ndarray], partial: bool) -> float | None:
    """The value of ``after`` when the statement starts from psi and the given bits; the bits are set through one more qubit."""
    from .controlflow_a23 import _bind
    extra = any(bits)
    if n + extra > MAX_QUBITS + 1:
        return None
    p = Program(n + extra, c)
    for b, v in enumerate(bits):
        if v:
            p.reset(n)
            p.x(n)
            p.measure(n, b)
    if extra:
        p.reset(n)
    p.body += _widen(_bind([node], values) if values else [node], n + extra)
    start = np.concatenate([psi, np.zeros(1 << n)]) if extra else psi
    run, total = interpret(p, initial=start, max_qubits=MAX_QUBITS + 1), 0.0
    d = 1 << n
    for k, rho in run.finished.items():
        total += float(np.real(np.sum(after[k] * rho[:d, :d].T)))
    return total + (run.unfinished_probability if partial else 0.0)


def _widen(body: list, n: int) -> list:
    out = []
    for node in body:
        if isinstance(node, CircuitIR):
            c = CircuitIR(n, node.n_clbits)
            for i in node:
                c.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix)
            out.append(c)
        elif isinstance(node, If):
            out.append(If(node.condition, _widen(node.then, n), _widen(node.otherwise, n)))
        elif isinstance(node, While):
            out.append(While(node.condition, _widen(node.body, n), node.max_iterations))
        else:
            out.append(For(node.values, _widen(node.body, n), node.parameter))
    return out


def _program(program: Any) -> Program:
    if isinstance(program, CircuitIR):
        program = Program.from_circuit(program)
    if not isinstance(program, Program):
        raise ValidationError("give a Program or a CircuitIR")
    if program.n_qubits > MAX_QUBITS or program.n_clbits > MAX_CLBITS:
        raise ResourceLimitExceeded(f"programs may have at most {MAX_QUBITS} qubits and {MAX_CLBITS} classical bits here")
    if _parameters_free(program.body):
        raise UnboundParameterError("give the named angles values first")
    return program


def _backwards(program: Program, post: Assertion, partial: bool, invariants: Mapping[int, Assertion] | None) -> tuple[Assertion, _Backwards]:
    if (post.n_qubits, post.n_clbits) != (program.n_qubits, program.n_clbits):
        raise ValidationError(f"the program has {program.n_qubits} qubits and {program.n_clbits} bits, the assertion {post.n_qubits} and {post.n_clbits}")
    count = _loops(program.body)
    for k, inv in (invariants or {}).items():
        if type(k) is not int or not 0 <= k < count:
            raise ValidationError(f"the program has {count} loops; they are numbered from 0 in the order in which going backwards meets them")
        post._fits(inv)
    e = _Backwards(program, partial, invariants or {})
    zero = np.zeros((e.d, e.d), complex)
    out = e.body(program.body, {k: post.parts.get(k, zero) for k in _keys(program.n_clbits)}, {})
    out = {k: (m + m.conj().T) / 2 for k, m in out.items()}
    return Assertion(program.n_qubits, program.n_clbits, out), e


def weakest_precondition(program: Any, post: Assertion, *, partial: bool = False) -> Assertion:
    """The weakest assertion that makes sure of ``post`` after the program. ``partial``: runs stopped by a loop bound count as good."""
    return _backwards(_program(program), post, partial, None)[0]


def verify_triple(pre: Assertion, program: Any, post: Assertion, *, partial: bool = False, invariants: Mapping[int, Assertion] | None = None) -> TripleResult:
    """Does {pre} program {post} hold for all states?

    ``invariants`` maps numbers of ``while`` loops to assertions. Loops are numbered backwards, the last one first and an outer one
    before those inside it. An invariant shows partial correctness: nothing is said about whether the loop ends, so ``partial`` must
    be set.
    """
    program, start = _program(program), time.perf_counter()
    if invariants and not partial:
        raise ValidationError("an invariant does not show that a loop ends", remediation="Set partial=True, or leave the invariant out: then all passes are followed.")
    wp, e = _backwards(program, post, partial, invariants)
    margin, bits, state = pre.implies(wp)
    witness, fine = None, margin >= -TOLERANCE
    broken = [c for c in e.conditions if not c["holds"]]
    if not fine:
        body = program.body
        whole = If(_always(program.n_clbits), list(body)) if program.n_clbits else None
        reached = None
        if not invariants:
            zero = np.zeros((e.d, e.d))
            after = {k: post.parts.get(k, zero) for k in _keys(program.n_clbits)}
            reached = _forwards(whole if whole is not None else _one(body, program), {}, program.n_qubits, program.n_clbits, state, bits, after, partial)
        witness = {"state": state, "bits": bits, "promised": pre.value(state, bits), "reached": reached}
    elif broken:
        witness = {k: broken[0][k] for k in ("loop", "what", "state", "bits")}
    return TripleResult(fine and not broken, min([margin, *(c["margin"] for c in e.conditions)]), witness, wp, tuple(reversed(e.outline)), tuple(e.conditions), partial, time.perf_counter() - start)


def _always(n: int) -> Condition:
    return bit(0) | bit(0, 0)


def _one(body: list, program: Program) -> Any:
    """All statements as one, for programs without classical bits: a loop with one pass."""
    return For((0.0,), list(body), _spare())


def _spare() -> Any:
    from .quantum.parameters import Parameter
    return Parameter("once")


class SameEffect(NamedTuple):
    """Whether two programs act alike, and the largest difference that was seen. It is true only if `same` is."""
    same: bool
    difference: float

    def __bool__(self) -> bool:
        return self.same


def same_effect(a: Any, b: Any, *, tries: int = 3, seed: int = 0) -> SameEffect:
    """Do two programs give every assertion the same weakest precondition? Then no measurement can tell them apart.

    Both programs are linear, so a few random matrices find any difference, except for ones below the tolerance. Returns also the
    largest difference that was seen.
    """
    a, b = _program(a), _program(b)
    if (a.n_qubits, a.n_clbits) != (b.n_qubits, b.n_clbits):
        raise ValidationError("the programs have different sizes")
    rng, worst, d = np.random.default_rng(seed), 0.0, 1 << a.n_qubits
    for _ in range(tries):
        parts = {}
        for k in _keys(a.n_clbits):
            g = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            h = g @ g.conj().T
            parts[k] = h / np.linalg.norm(h, 2)
        q = Assertion(a.n_qubits, a.n_clbits, parts)
        zero = np.zeros((d, d))
        pa, pb = (weakest_precondition(p, q).parts for p in (a, b))
        worst = max([worst, *(float(abs(pa.get(k, zero) - pb.get(k, zero)).max()) for k in _keys(a.n_clbits))])
    return SameEffect(worst < 1e-8, worst)


def expected_cost(program: Any, *, weights: Mapping[str, float] | None = None, state: Any = None, bits: Sequence[int] | None = None) -> float:
    """The mean number of executed operations, or their weighted sum, for one input state (all qubits 0 if none is given).

    ``weights`` maps names of operations to costs, with "" for all others; without it each one costs 1. Branches and loops count as
    often as they are taken, and runs that a loop bound stops count up to there.
    """
    program = _program(program)
    w = {"": 1.0} if weights is None else dict(weights)
    if any(not math.isfinite(x) or x < 0 for x in w.values()):
        raise ValidationError("costs are finite numbers from 0 on")
    e = _Backwards(program, False, {}, w)
    d = 1 << program.n_qubits
    out = e.body(program.body, {k: np.zeros((d, d), complex) for k in _keys(program.n_clbits)}, {})
    psi = np.eye(d)[0] if state is None else np.asarray(state, complex).reshape(-1)
    key = tuple(bits) if bits is not None else (0,) * program.n_clbits
    if psi.shape != (d,) or not np.isclose(np.linalg.norm(psi), 1) or key not in out:
        raise ValidationError("give a normalised state and bits that fit to the program")
    return float(np.real(psi.conj() @ out[key] @ psi))


__all__ = ["Assertion", "SameEffect", "Step", "TripleResult", "expected_cost", "same_effect", "verify_triple", "weakest_precondition"]
