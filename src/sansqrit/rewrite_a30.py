"""Rewriting of circuits: a catalogue of proven rules, matching through gates that commute, and one normal form.

    better, report = rewrite(circuit)                    # fewer gates, same matrix including the global phase
    normal_form(a) == normal_form(b)                     # True for circuits that differ only in the order of commuting gates

A rule is one line of text, for example ``CNOT 0 1; Rz(a) 1; CNOT 0 1 -> RZZ(a) 0 1``. Before a rule is accepted both sides are
multiplied out for more values of its angles than a trigonometric polynomial of that degree could agree on by accident, and the
difference in phase becomes part of the rule. A rule matches gates that stand apart if everything between them can be moved out of
the way: an operation may pass another one when they share no wire and no bit, or when their matrices commute.
"""
from __future__ import annotations

import heapq
import math
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError, VerificationError
from .quantum.circuit_ir import INSTRUCTION_SET, CircuitIR, Instruction
from .quantum.parameters import ParameterExpression

SYMMETRIC = {"CZ", "SWAP", "iSWAP", "SqrtSWAP", "fSWAP", "MS", "CP", "RXX", "RYY", "RZZ", "CCZ", "MCZ"}
MAX_OPERATIONS = 100_000

# ------------------------------------------------------------------ rules
CATALOGUE = """
# one-qubit gates that cancel or join
X 0; X 0 ->
Y 0; Y 0 ->
Z 0; Z 0 ->
H 0; H 0 ->
S 0; Sdg 0 ->
Sdg 0; S 0 ->
T 0; Tdg 0 ->
Tdg 0; T 0 ->
SX 0; SXdg 0 ->
SXdg 0; SX 0 ->
S 0; S 0 -> Z 0
Sdg 0; Sdg 0 -> Z 0
T 0; T 0 -> S 0
Tdg 0; Tdg 0 -> Sdg 0
SX 0; SX 0 -> X 0
S 0; Z 0 -> Sdg 0
Sdg 0; Z 0 -> S 0
S 0; Tdg 0 -> T 0
Sdg 0; T 0 -> Tdg 0
Rx(a) 0; Rx(b) 0 -> Rx(a+b) 0
Ry(a) 0; Ry(b) 0 -> Ry(a+b) 0
Rz(a) 0; Rz(b) 0 -> Rz(a+b) 0
Phase(a) 0; Phase(b) 0 -> Phase(a+b) 0
Rz(a) 0; Phase(b) 0 -> Rz(a+b) 0
Rz(a) 0; Z 0 -> Rz(a+pi) 0
Rz(a) 0; S 0 -> Rz(a+pi/2) 0
Rz(a) 0; Sdg 0 -> Rz(a-pi/2) 0
Rz(a) 0; T 0 -> Rz(a+pi/4) 0
Rz(a) 0; Tdg 0 -> Rz(a-pi/4) 0
Rx(a) 0; X 0 -> Rx(a+pi) 0
Ry(a) 0; Y 0 -> Ry(a+pi) 0
# change of basis
H 0; X 0; H 0 -> Z 0
H 0; Z 0; H 0 -> X 0
H 0; Y 0; H 0 -> Y 0
H 0; Rx(a) 0; H 0 -> Rz(a) 0
H 0; Rz(a) 0; H 0 -> Rx(a) 0
H 0; Ry(a) 0; H 0 -> Ry(-a) 0
H 0; S 0; H 0 -> SX 0
H 0; SX 0; H 0 -> S 0
H 0; Sdg 0; H 0 -> SXdg 0
S 0; H 0; S 0 -> SXdg 0
Sdg 0; H 0; Sdg 0 -> SX 0
X 0; Rz(a) 0; X 0 -> Rz(-a) 0
X 0; Ry(a) 0; X 0 -> Ry(-a) 0
Z 0; Rx(a) 0; Z 0 -> Rx(-a) 0
Z 0; Ry(a) 0; Z 0 -> Ry(-a) 0
X 0; T 0; X 0 -> Tdg 0
X 0; S 0; X 0 -> Sdg 0
Z 0; X 0 -> Y 0
X 0; Z 0 -> Y 0
# two-qubit gates that cancel or join
CNOT 0 1; CNOT 0 1 ->
CZ 0 1; CZ 0 1 ->
CY 0 1; CY 0 1 ->
CH 0 1; CH 0 1 ->
SWAP 0 1; SWAP 0 1 ->
ECR 0 1; ECR 0 1 ->
iSWAP 0 1; iSWAP 0 1 -> Z 0; Z 1
RZZ(a) 0 1; RZZ(b) 0 1 -> RZZ(a+b) 0 1
RXX(a) 0 1; RXX(b) 0 1 -> RXX(a+b) 0 1
RYY(a) 0 1; RYY(b) 0 1 -> RYY(a+b) 0 1
RZX(a) 0 1; RZX(b) 0 1 -> RZX(a+b) 0 1
CP(a) 0 1; CP(b) 0 1 -> CP(a+b) 0 1
CRx(a) 0 1; CRx(b) 0 1 -> CRx(a+b) 0 1
CRy(a) 0 1; CRy(b) 0 1 -> CRy(a+b) 0 1
CRz(a) 0 1; CRz(b) 0 1 -> CRz(a+b) 0 1
CP(a) 0 1; CZ 0 1 -> CP(a+pi) 0 1
# templates
CNOT 0 1; CNOT 1 0; CNOT 0 1 -> SWAP 0 1
SWAP 0 1; CNOT 0 1 -> CNOT 0 1; CNOT 1 0
CNOT 0 1; SWAP 0 1 -> CNOT 1 0; CNOT 0 1
H 1; CNOT 0 1; H 1 -> CZ 0 1
H 1; CZ 0 1; H 1 -> CNOT 0 1
H 0; H 1; CNOT 0 1; H 0; H 1 -> CNOT 1 0
CNOT 0 1; Rz(a) 1; CNOT 0 1 -> RZZ(a) 0 1
CNOT 0 1; Rx(a) 0; CNOT 0 1 -> RXX(a) 0 1
CNOT 0 1; X 0; CNOT 0 1 -> X 0; X 1
CNOT 0 1; Z 1; CNOT 0 1 -> Z 0; Z 1
CZ 0 1; X 0; CZ 0 1 -> X 0; Z 1
CNOT 0 1; T 1; CNOT 0 1; Tdg 1 -> Tdg 1; CNOT 0 1; T 1; CNOT 0 1
CNOT 0 1; CNOT 1 2; CNOT 0 1 -> CNOT 1 2; CNOT 0 2
CNOT 1 2; CNOT 0 1; CNOT 1 2 -> CNOT 0 1; CNOT 0 2
CNOT 0 2; CNOT 1 2; CNOT 0 1 -> CNOT 0 1; CNOT 1 2
H 0; H 1; RZZ(a) 0 1; H 0; H 1 -> RXX(a) 0 1
H 0; H 1; RXX(a) 0 1; H 0; H 1 -> RZZ(a) 0 1
# three-qubit gates
Toffoli 0 1 2; Toffoli 0 1 2 ->
CCZ 0 1 2; CCZ 0 1 2 ->
Fredkin 0 1 2; Fredkin 0 1 2 ->
H 2; Toffoli 0 1 2; H 2 -> CCZ 0 1 2
H 2; CCZ 0 1 2; H 2 -> Toffoli 0 1 2
Toffoli 0 1 2; X 0; Toffoli 0 1 2 -> X 0; CNOT 1 2
Toffoli 0 1 2; CNOT 0 1; Toffoli 0 1 2 -> CNOT 0 1; CNOT 0 2
"""


@dataclass(frozen=True)
class Gate:
    name: str
    wires: tuple[int, ...]
    angles: tuple[tuple[tuple[tuple[str, float], ...], float], ...] = ()  # each angle: factors of variables, and a constant

    def values(self, known: Mapping[str, Any]) -> list[Any]:
        out = []
        for factors, constant in self.angles:
            total: Any = constant
            for name, factor in factors:
                total = known[name] * factor + total
            out.append(total)
        return out


def _angle(text: str) -> tuple[tuple[tuple[str, float], ...], float]:
    factors: dict[str, float] = {}
    constant = 0.0
    if not text or not re.fullmatch(r"\s*[+-]?\s*(?:[a-z]|pi(?:/\d+)?|\d+(?:\.\d+)?)(?:\s*[+-]\s*(?:[a-z]|pi(?:/\d+)?|\d+(?:\.\d+)?))*\s*", text):
        raise ValidationError(f"an angle is a sum of one-letter variables, numbers and pi/n, not {text!r}")
    for sign, term in re.findall(r"([+-]?)\s*(pi(?:/\d+)?|[a-z]|\d+(?:\.\d+)?)", text):
        s = -1.0 if sign == "-" else 1.0
        if term.startswith("pi"):
            constant += s * math.pi / int(term[3:] or 1)
        elif term.isalpha():
            factors[term] = factors.get(term, 0.0) + s
        else:
            constant += s * float(term)
    return tuple(sorted(factors.items())), constant


def _side(text: str) -> tuple[Gate, ...]:
    out = []
    for part in filter(None, (p.strip() for p in text.split(";"))):
        m = re.fullmatch(r"(\w+)(?:\(([^)]*)\))?((?:\s+\d)+)", part)
        if not m or m.group(1) not in INSTRUCTION_SET or INSTRUCTION_SET[m.group(1)][0] is None:
            raise ValidationError(f"cannot read {part!r} in a rule")
        k, p = INSTRUCTION_SET[m.group(1)]
        wires, angles = tuple(int(x) for x in m.group(3).split()), tuple(_angle(a) for a in m.group(2).split(",")) if m.group(2) else ()
        if len(wires) != k or len(set(wires)) != k or len(angles) != p:
            raise ValidationError(f"{part!r} has the wrong number of wires or angles")
        out.append(Gate(m.group(1), wires, angles))
    return tuple(out)


@dataclass(frozen=True)
class Rule:
    """``left`` equals ``right`` times exp(i phase), for all angles."""

    text: str
    left: tuple[Gate, ...]
    right: tuple[Gate, ...]
    phase: tuple[tuple[tuple[str, float], ...], float]

    @staticmethod
    def parse(text: str) -> "Rule":
        """Read a rule and prove it. A rule whose two sides differ is refused."""
        if not isinstance(text, str) or text.count("->") != 1:
            raise ValidationError("a rule has the form 'gates -> gates'")
        left, right = (_side(t) for t in text.split("->"))
        if not left:
            raise ValidationError("the left side of a rule must hold a gate")
        used = {w for g in left for w in g.wires}
        if used != set(range(len(used))) or len(used) > 4 or {w for g in right for w in g.wires} - used:
            raise ValidationError("wires are numbered from 0, at most 4, and the right side uses only wires of the left side")
        seen: set[str] = set()
        for g in left:
            for factors, constant in g.angles:
                if len(factors) != 1 or factors[0][1] != 1 or constant or factors[0][0] in seen:
                    raise ValidationError("on the left side every angle is a variable of its own")
                seen.add(factors[0][0])
        if {v for g in right for f, _ in g.angles for v, _ in f} - seen:
            raise ValidationError("the right side uses an angle that the left side does not have")
        return Rule(text.strip(), left, right, _prove(text, left, right, len(used), sorted(seen)))


def _matrix(gates: Sequence[Gate], n: int, known: Mapping[str, float]) -> np.ndarray:
    c = CircuitIR(n)
    for g in gates:
        c.append(g.name, g.wires, g.values(known))
    return c.unitary_matrix()


def _prove(text, left, right, n, names):
    """Entries are polynomials in cos(x/2) and sin(x/2) of each angle x, of degree at most the number of gates that use x (twice for
    U-type gates). Two such polynomials that agree on a full grid of 2 degree + 1 points per angle are equal. The phase may be
    linear in the angles with factors of 0, 1/2 or -1/2."""
    uses = lambda x: max(sum(any(v == x for f, _ in g.angles for v, _ in f) for g in side) for side in (left, right))
    degree = 2 * max(map(uses, names), default=1) + 1
    points = [4 * math.pi * k / (2 * degree + 1) + 0.1 for k in range(2 * degree + 1)]
    grid = np.array(np.meshgrid(*[points] * len(names))).reshape(len(names), -1).T if names else np.zeros((1, 0))
    if len(grid) > 5000:
        raise ResourceLimitExceeded("too many angles in one rule")

    def turn(values) -> complex:
        known = dict(zip(names, values))
        a, b = _matrix(left, n, known), _matrix(right, n, known)
        k = np.vdot(b, a) / len(a)
        if abs(abs(k) - 1) > 1e-9 or np.abs(a - k * b).max() > 1e-9:
            raise ValidationError(f"the two sides of {text.strip()!r} are not equal")
        return k
    start = turn([0.0] * len(names))
    constant, factors = float(np.angle(start)), []
    for j, name in enumerate(names):
        slope = float(np.angle(turn([0.5 * (i == j) for i in range(len(names))]) / start)) / 0.5
        if abs(slope) > 1e-9:
            factors.append((name, round(2 * slope) / 2))
    for values in grid:
        if abs(turn(values) - np.exp(1j * (constant + sum(f * values[names.index(v)] for v, f in factors)))) > 1e-9:
            raise ValidationError(f"the phase of {text.strip()!r} is not a sum of its angles")
    return tuple(factors), 0.0 if abs(constant) < 1e-12 else constant


@lru_cache(maxsize=1)
def catalogue() -> tuple[Rule, ...]:
    """The built-in rules, proven when they are loaded."""
    return tuple(Rule.parse(x) for x in CATALOGUE.splitlines() if x.strip() and not x.startswith("#"))


# ------------------------------------------------------------------ which operations may change places?
def _generic(p: Any) -> float:
    """A parameter stands for any value: the same expression always gets the same arbitrary number."""
    if not isinstance(p, ParameterExpression):
        return float(p)
    return p.evaluate({q: 0.37 + int(sha256(f"{q.name} {q.uid}".encode()).hexdigest()[:8], 16) / 2 ** 31 for q in p.parameters})


@lru_cache(maxsize=20_000)
def _small(name: str, params: tuple[float, ...], wires: tuple[int, ...], n: int) -> np.ndarray:
    return CircuitIR(n).append(name, wires, params).unitary_matrix()


@lru_cache(maxsize=50_000)
def _pair(a, b, n: int) -> bool:
    x, y = _small(*a, n), _small(*b, n)
    return bool(np.abs(x @ y - y @ x).max() < 1e-9)


def commute(a: Instruction, b: Instruction) -> bool:
    """May two neighbouring operations change places for every input and every value of their parameters?"""
    if a.name == "barrier" or b.name == "barrier":
        return False if not a.qubits or not b.qubits else not set(a.qubits) & set(b.qubits)
    if a.clbits or b.clbits:
        writes, reads = lambda i: set(i.clbits), lambda i: {i.condition[0]} if i.condition else set()
        if writes(a) & (writes(b) | reads(b)) or writes(b) & reads(a):
            return False
    shared = set(a.qubits) & set(b.qubits)
    if not shared:
        return True
    if not a.is_gate or not b.is_gate or a.matrix is not None or b.matrix is not None:
        return False
    wires = sorted({*a.qubits, *b.qubits})
    if len(wires) > 5:
        return False
    at = {q: k for k, q in enumerate(wires)}
    x, y = ((i.name, tuple(_generic(p) for p in i.params), tuple(at[q] for q in i.qubits)) for i in (a, b))
    return _pair(*sorted((x, y)), len(wires))


# ------------------------------------------------------------------ matching
def _wires_match(g: Gate, i: Instruction, bound: dict[int, int]) -> Iterable[dict[int, int]]:
    orders = [i.qubits, i.qubits[::-1]] if g.name in SYMMETRIC and len(i.qubits) == 2 else [i.qubits]
    if g.name in {"CCZ"}:
        from itertools import permutations
        orders = list(permutations(i.qubits))
    if g.name in {"Toffoli"}:
        orders = [i.qubits, (i.qubits[1], i.qubits[0], i.qubits[2])]
    if g.name == "Fredkin":
        orders = [i.qubits, (i.qubits[0], i.qubits[2], i.qubits[1])]
    for q in orders:
        new = dict(bound)
        if all(new.setdefault(w, x) == x for w, x in zip(g.wires, q)) and len(set(new.values())) == len(new):
            yield new


def _plan(left: Sequence[Gate]) -> tuple[int, ...]:
    """Order in which the gates of a pattern are looked for: the widest first, then always one that shares a wire with those found."""
    order = [max(range(len(left)), key=lambda k: (len(left[k].wires), -k))]
    known = set(left[order[0]].wires)
    while len(order) < len(left):
        rest = [k for k in range(len(left)) if k not in order]
        k = next((k for k in rest if set(left[k].wires) & known), None)
        if k is None:
            raise ValidationError("the gates of a pattern must be connected by wires")
        order.append(k)
        known |= set(left[k].wires)
    return tuple(order)


def _places(i: Instruction, n_qubits: int) -> tuple[Any, ...]:
    """Wires as numbers and classical bits as negative numbers. A barrier without wires stands on all of them."""
    return (tuple(range(n_qubits)) if i.name == "barrier" and not i.qubits else i.qubits) + tuple(~b for b in i.clbits) + ((~i.condition[0],) if i.condition else ())


class _Program:
    """Operations as a list with holes, and for each wire the positions of the operations on it."""

    def __init__(self, units):
        self.units = list(units)
        self.n_qubits = 1 + max((q for u in self.units for q in u[0].qubits), default=0)
        self.index()

    def index(self):
        self.on: dict[int, list[int]] = {}
        for k, u in enumerate(self.units):
            for q in u[0].qubits:
                self.on.setdefault(q, []).append(k)
        self.rank = {q: {k: j for j, k in enumerate(ks)} for q, ks in self.on.items()}
        self.places = [_places(u[0], self.n_qubits) for u in self.units]

    def find(self, rule: Rule, order: tuple[int, ...], first: int, reach: int):
        """Matches of ``rule`` whose first gate looked for is operation ``first``."""
        left = rule.left

        def extend(j, bound, chosen):
            if j == len(order):
                yield bound, chosen
                return
            g = left[order[j]]
            wire = next(w for w in g.wires if w in bound)
            q = bound[wire]
            line, rank = self.on[q], self.rank[q]
            near = [rank[k] for k in chosen.values() if k in rank]
            for r in range(max(0, min(near) - reach), min(len(line), max(near) + reach + 1)):
                k = line[r]
                i = self.units[k][0]
                if i.name != g.name or k in chosen.values() or i.matrix is not None or i.label is not None or i.condition != self.units[first][0].condition:
                    continue
                if any(set(left[p].wires) & set(g.wires) and (p < order[j]) != (c < k) for p, c in chosen.items()):
                    continue  # gates that share a wire must stand in the order of the pattern
                for new in _wires_match(g, i, bound):
                    yield from extend(j + 1, new, {**chosen, order[j]: k})
        g = left[order[0]]
        i = self.units[first][0]
        if i.name == g.name and i.matrix is None and i.label is None:
            for bound in _wires_match(g, i, {}):
                yield from extend(1, bound, {order[0]: first})

    def apart(self, chosen: Iterable[int]):
        """Split what stands between the chosen operations into what can go before and what can go after them; None if neither works."""
        inside, before, after = set(chosen), [], []
        on: dict[Any, list[int]] = {}  # wire or bit -> chosen and moved operations on it so far
        for k in range(min(inside), max(inside) + 1):
            i = self.units[k][0]
            places = self.places[k]
            near = {m for x in places for m in on.get(x, ())}
            if k in inside:
                if not all(m in inside or commute(self.units[m][0], i) for m in near):
                    return None
            elif all(commute(self.units[m][0], i) for m in near):
                before.append(k)
                continue
            else:
                after.append(k)
            for x in places:
                on.setdefault(x, []).append(k)
        return before, after


DEFAULT_COST = {"T": 10.0, "Tdg": 10.0, "Toffoli": 100.0, "CCZ": 100.0, "Fredkin": 110.0, "I": 0.0, "Rx": 1.0, "Ry": 1.0, "Rz": 1.0, "Phase": 1.0}


def gate_cost(prices: Mapping[str, float] | None = None):
    """Cost function: by name, otherwise 1 for one wire, 10 for two wires, 30 for a SWAP and 60 per further control."""
    table = {**DEFAULT_COST, "SWAP": 30.0, **(prices or {})}
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in table.values()):
        raise ValidationError("prices must be finite and not negative")

    def cost(i: Any) -> float:
        name, wires = (i.name, i.wires) if isinstance(i, Gate) else (i.name, i.qubits)
        return table[name] if name in table else 0.0 if name in {"barrier"} else {1: 1.0, 2: 10.0}.get(len(wires), 60.0 * (len(wires) - 2))
    return cost


def _nothing(i: Instruction) -> float | None:
    """The phase of a gate that is the identity up to a phase, otherwise None."""
    if not i.is_gate or i.condition is not None or i.matrix is not None or i.label is not None or any(isinstance(p, ParameterExpression) for p in i.params) or len(i.qubits) > 4:
        return None
    if i.name != "I" and not i.params:
        return None
    m = _small(i.name, tuple(float(p) for p in i.params), tuple(range(len(i.qubits))), len(i.qubits))
    return float(np.angle(m[0, 0])) if np.abs(m - m[0, 0] * np.eye(len(m))).max() < 1e-12 else None


def rewrite_units(units: Sequence[tuple[Instruction, frozenset]], *, rules: Sequence[Rule] | None = None, cost=None, reach: int = 6, max_rounds: int = 30,
                  seconds: float = 60.0) -> tuple[list[tuple[Instruction, frozenset]], float, dict[str, Any]]:
    """The engine behind :func:`rewrite`, on pairs of an operation and the set of source operations it comes from."""
    rules, cost, start = catalogue() if rules is None else tuple(rules), cost or gate_cost(), time.perf_counter()
    if len(units) > MAX_OPERATIONS:
        raise ResourceLimitExceeded(f"at most {MAX_OPERATIONS} operations")
    table: dict[str, list[tuple[Rule, tuple[int, ...], float]]] = {}
    for r in rules:
        saved = sum(map(cost, r.left)) - sum(map(cost, r.right))
        if saved > 1e-12:
            order = _plan(r.left)
            table.setdefault(r.left[order[0]].name, []).append((r, order, saved))
    for entries in table.values():
        entries.sort(key=lambda e: (-e[2], e[0].text))
    units, phase, used, rounds, stopped = list(units), 0.0, {}, 0, None
    length = 256  # long programs are treated in pieces whose borders move, because every change renumbers a piece
    quiet = 0
    while rounds < max_rounds and quiet < (2 if len(units) > length else 1) and not stopped:
        first, out, news = (length // 2 if rounds % 2 and len(units) > length else 0), [], sum(used.values())
        for a, b in zip([0, *range(first or length, len(units), length)], [*range(first or length, len(units), length), len(units)]):
            done, turn, stopped = _piece(units[a:b], table, used, reach, max_rounds, start + seconds) if stopped is None else (units[a:b], 0.0, stopped)
            out += done
            phase += turn
        units, rounds = out, rounds + 1
        quiet = quiet + 1 if sum(used.values()) == news else 0
    return units, phase, {"rules": dict(sorted(used.items(), key=lambda x: -x[1])), "rounds": rounds, "stopped": stopped, "seconds": time.perf_counter() - start}


def _piece(units, table, used, reach, max_rounds, end):
    p, phase, stopped = _Program(units), 0.0, None
    for _ in range(max_rounds):
        changed = False
        k = 0
        while k < len(p.units):
            i = p.units[k][0]
            turn = _nothing(i)
            if turn is not None:
                phase += turn
                p.units.pop(k)
                p.index()
                used["identity"] = used.get("identity", 0) + 1
                changed = True
                continue
            done = False
            for rule, order, _ in table.get(i.name, ()):
                for bound, chosen in p.find(rule, order, k, reach):
                    if i.condition is not None and (rule.phase[0] or rule.phase[1]):
                        continue  # a phase that depends on a measured bit cannot be written down
                    split = p.apart(chosen.values())
                    if split is None:
                        continue
                    known = {}
                    for j, g in enumerate(rule.left):
                        for (factors, _c), value in zip(g.angles, p.units[chosen[j]][0].params):
                            known[factors[0][0]] = value
                    extra: Any = rule.phase[1]
                    for v, f in rule.phase[0]:
                        extra = known[v] * f + extra
                    if isinstance(extra, ParameterExpression):
                        continue  # the global phase of a circuit is a number
                    origin = frozenset().union(*(p.units[c][1] for c in chosen.values()))
                    new = [(Instruction(g.name, tuple(bound[w] for w in g.wires), tuple(g.values(known)), (), i.condition), origin) for g in rule.right]
                    a, b = min(chosen.values()), max(chosen.values())
                    p.units[a:b + 1] = [p.units[x] for x in split[0]] + new + [p.units[x] for x in split[1]]
                    p.index()
                    phase += float(extra)
                    used[rule.text] = used.get(rule.text, 0) + 1
                    k, done, changed = max(0, a - reach), True, True
                    break
                if done:
                    break
            if not done:
                k += 1
            if time.perf_counter() > end:
                stopped = "time limit"
                break
        if not changed or stopped:
            break
    return p.units, phase, stopped


def _build(like: CircuitIR, instructions: Iterable[Instruction], phase: float) -> CircuitIR:
    out = CircuitIR(like.n_qubits, like.n_clbits, name=like.name, metadata=dict(like.metadata), global_phase=phase)
    for i in instructions:
        out.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix, label=i.label)
    return out


def rewrite(circuit: CircuitIR, *, rules: Sequence[Rule | str] | None = None, prices: Mapping[str, float] | None = None, reach: int = 6, max_rounds: int = 30, seconds: float = 60.0,
            verify: bool | None = None) -> tuple[CircuitIR, dict[str, Any]]:
    """Apply rules as long as they lower the cost. ``rules`` replaces the catalogue; text is read and proven first.

    ``reach`` is how many operations on a wire may stand between two gates of a match. ``verify=None`` compares the result with the
    source for bound circuits of gates on up to 8 qubits; ``True`` insists on it.
    """
    if not isinstance(circuit, CircuitIR) or type(reach) is not int or not 1 <= reach <= 1000 or type(max_rounds) is not int or not 1 <= max_rounds <= 1000 or not seconds > 0:
        raise ValidationError("give a circuit, a reach from 1 to 1000 and positive limits")
    rules = None if rules is None else [r if isinstance(r, Rule) else Rule.parse(r) for r in rules]
    cost = gate_cost(prices)
    units, phase, report = rewrite_units([(i, frozenset([k])) for k, i in enumerate(circuit)], rules=rules, cost=cost, reach=reach, max_rounds=max_rounds, seconds=seconds)
    out = _build(circuit, (u[0] for u in units), circuit.global_phase + phase)
    small = circuit.is_bound() and circuit.n_qubits <= 8 and all(i.is_gate and i.condition is None or i.name == "barrier" for i in circuit)
    if verify and not small:
        raise ResourceLimitExceeded("only bound circuits of gates on at most 8 qubits can be compared here; use bridges_a29.check_equivalence")
    checked = None
    if small and verify is not False:
        checked = bool(np.abs(circuit.unitary_matrix() - out.unitary_matrix()).max() < 1e-7)
        if not checked:
            raise VerificationError("the rewritten circuit differs from its source; nothing was returned")
    count = lambda c: {"gates": sum(i.is_gate for i in c), "two_qubit_gates": sum(i.is_gate and len(i.qubits) > 1 for i in c), "depth": c.depth(), "cost": sum(cost(i) for i in c)}
    return out, {**report, "before": count(circuit), "after": count(out), "verified": checked, "source": [tuple(sorted(u[1])) for u in units]}


# ------------------------------------------------------------------ one form for circuits that differ only in order
def _tidy(i: Instruction) -> tuple[Instruction | None, float]:
    """One spelling per gate: names, sorted wires of symmetric gates and angles between 0 and 2 pi. Returns the phase set free."""
    if not i.is_gate or i.matrix is not None or i.label is not None:
        return i, 0.0
    turn = _nothing(i)
    if turn is not None:
        return None, turn
    name, params, phase = i.name, i.params, 0.0
    q = tuple(sorted(i.qubits)) if name in SYMMETRIC else tuple(sorted(i.qubits[:-1])) + i.qubits[-1:] if name in {"Toffoli", "MCX"} else i.qubits[:1] + tuple(sorted(i.qubits[1:])) if name == "Fredkin" else i.qubits
    if i.condition is not None:
        return Instruction(name, q, params, i.clbits, i.condition), 0.0
    fixed = {"Z": math.pi, "S": math.pi / 2, "Sdg": 3 * math.pi / 2, "T": math.pi / 4, "Tdg": 7 * math.pi / 4}
    if name in fixed:
        name, params = "Phase", (fixed[name],)
    elif name == "U1":
        name = "Phase"
    if name == "Rz" and not isinstance(params[0], ParameterExpression):
        name, phase = "Phase", -params[0] / 2
    if params and not any(isinstance(p, ParameterExpression) for p in params):
        full = 2 * math.pi if name in {"Phase", "CP"} else 4 * math.pi
        if len(params) == 1:
            x = math.remainder(params[0], full)
            x = 0.0 if abs(x) < 1e-12 else x
            if full > 7 and name in {"Rx", "Ry", "RXX", "RYY", "RZZ", "RZX"} and not -math.pi < x <= math.pi:
                x -= math.copysign(2 * math.pi, x)
                phase += math.pi
            elif full < 7 and x <= -math.pi + 1e-12:
                x += full
            params = (x,)
    return Instruction(name, q, params, i.clbits, i.condition), phase


def _key(i: Instruction) -> tuple:
    text = lambda p: repr(sorted(q.name for q in p.parameters)) + repr(p) if isinstance(p, ParameterExpression) else f"{p:.10g}"
    return (i.qubits or (-1,), i.name, tuple(map(text, i.params)), i.clbits, i.condition or (), b"" if i.matrix is None else np.round(np.asarray(i.matrix), 10).tobytes(), i.label or "")


def dependencies(todo: Sequence[Instruction], n_qubits: int) -> tuple[list[set[int]], list[list[int]]]:
    """For every operation the earlier ones that must stay before it because they do not commute, and the same the other way round."""
    before: list[set[int]] = [set() for _ in todo]
    after: list[list[int]] = [[] for _ in todo]
    last: dict[Any, list[int]] = {}
    for k, i in enumerate(todo):
        places = _places(i, n_qubits)
        for j in {j for x in places for j in last.get(x, ())}:
            if not commute(todo[j], i):
                before[k].add(j)
                after[j].append(k)
        for x in places:
            last.setdefault(x, []).append(k)
    return before, after


def normal_form(circuit: CircuitIR, *, max_operations: int = 5000) -> CircuitIR:
    """The same program in a fixed order and spelling.

    Of all orders that exchanging neighbours which commute can reach, the alphabetically first is taken. Two circuits that differ
    only by such exchanges, by the names of diagonal gates or by full turns therefore get the same form. Circuits that are equal
    for deeper reasons may still get different forms.
    """
    if len(circuit) > max_operations:
        raise ResourceLimitExceeded(f"at most {max_operations} operations")
    if len({p.name for p in circuit.parameters}) != circuit.num_parameters:
        raise ValidationError("two different parameters have the same name")
    phase, todo = circuit.global_phase, []
    for i in circuit:
        new, turn = _tidy(i)
        phase += turn
        if new is not None:
            todo.append(new)
    keys = [_key(i) for i in todo]
    before, after = dependencies(todo, circuit.n_qubits)
    ready = [(keys[k], k) for k in range(len(todo)) if not before[k]]
    heapq.heapify(ready)
    order = []
    while ready:
        _, k = heapq.heappop(ready)
        order.append(k)
        for j in after[k]:
            before[j].discard(k)
            if not before[j]:
                heapq.heappush(ready, (keys[j], j))
    phase = math.remainder(phase, 2 * math.pi)
    return _build(CircuitIR(circuit.n_qubits, circuit.n_clbits), (todo[k] for k in order), 0.0 if abs(phase) < 1e-12 else phase)


def form_key(circuit: CircuitIR) -> str:
    """Digest of the normal form; angles count to ten digits. Useful as a key for results that belong to a program."""
    c = normal_form(circuit)
    return sha256(repr((c.n_qubits, c.n_clbits, f"{c.global_phase:.9f}".replace("-0.000000000", "0.000000000"), [_key(i) for i in c])).encode()).hexdigest()


__all__ = ["Rule", "catalogue", "commute", "rewrite", "gate_cost", "dependencies", "normal_form", "form_key"]
