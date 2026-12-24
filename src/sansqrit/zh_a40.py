"""ZH-calculus: diagrams in which a Toffoli gate is as simple as a CNOT gate.

    d = ZHDiagram.of(circuit)
    d.simplify()                                  # {"constraint": 12, "average": 5}
    ZHDiagram.of(circuit).amplitude("000000")     # exact, without a vector of 2^n numbers

A diagram has spiders, which copy a bit, and H-boxes. A box with the label a on some spiders contributes the factor a if all of them
are 1, and 1 otherwise. So a phase gate is a box on one spider, CZ, CCZ and larger ones are one box with -1 each, and a Hadamard gate
is a box with -1 on two spiders. Two boxes on the same spiders are one box with the product of the labels.

Two rules remove a spider that is on no border. If all its boxes have the label -1, the sum over it says that other spiders have an
even parity, and one of those is replaced. Otherwise the boxes around it are averaged: they become boxes on its neighbours, 2^k at
most for k neighbours. What is left for an amplitude is split into cases; ``Contraction`` says how many there were.

Labels are floating point numbers here; ``pathsum_a40`` and ``zx_a40`` keep exact phases. Reference: https://arxiv.org/abs/1805.02175
"""
from __future__ import annotations

import cmath
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Iterable

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

NEAR = 1e-12
Wires = frozenset


@dataclass
class ZHDiagram:
    """``boxes`` maps sets of spiders to labels. ``inputs`` and ``outputs`` name the spider at each border."""

    boxes: dict[Wires, complex] = field(default_factory=dict)
    at: dict[int, set[Wires]] = field(default_factory=dict)  # the boxes at each spider
    inputs: list[int] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)
    scalar: complex = 1.0
    next: int = 0

    # ------------------------------------------------------------- building
    def spider(self) -> int:
        self.at[self.next] = set()
        self.next += 1
        return self.next - 1

    def box(self, wires: Iterable[int], label: complex) -> None:
        """Add a box; one that is there already gets the product of the labels."""
        s = Wires(wires)
        if not s:
            self.scalar *= label
            return
        label *= self.boxes.get(s, 1.0)
        if abs(label - 1) < NEAR:
            if s in self.boxes:
                self._take(s)
            return
        if s not in self.boxes:
            for v in s:
                self.at[v].add(s)
        self.boxes[s] = -1.0 if abs(label + 1) < NEAR else complex(label)

    def _take(self, s: Wires) -> complex:
        for v in s:
            self.at[v].discard(s)
        return self.boxes.pop(s)

    @classmethod
    def of(cls, circuit: Any) -> "ZHDiagram":
        """The diagram of a circuit of unitary gates. All angles must have values."""
        from .interop import as_ir
        from .zx_a40 import _basic
        c, d = as_ir(circuit), cls()
        if c.parameters:
            raise FeatureNotAvailableError("give the named angles values first", remediation="ZXGraph and PathSum keep names.")
        d.scalar = cmath.exp(1j * float(c.global_phase))
        d.inputs = [d.spider() for _ in range(c.n_qubits)]
        w = list(d.inputs)

        def hadamard(q: int) -> None:
            v = d.spider()
            d.box((w[q], v), -1)
            d.scalar /= math.sqrt(2)
            w[q] = v
        fixed = {"Z": -1, "S": 1j, "Sdg": -1j, "T": cmath.exp(0.25j * math.pi), "Tdg": cmath.exp(-0.25j * math.pi), "CZ": -1, "CCZ": -1, "MCZ": -1}
        for k, i in enumerate(c):
            q = tuple(i.qubits)
            if i.name in ("I", "barrier"):
                continue
            if not i.is_gate or i.condition is not None:
                raise FeatureNotAvailableError(f"instruction {k} ({i.name}): only gates without conditions have a diagram here")
            if i.name == "H":
                hadamard(q[0])
            elif i.name in fixed:
                d.box((w[x] for x in q), fixed[i.name])
            elif i.name in ("X", "CNOT", "Toffoli", "MCX"):
                hadamard(q[-1])
                d.box((w[x] for x in q), -1)
                hadamard(q[-1])
            elif i.name in ("Phase", "U1", "CP"):
                d.box((w[x] for x in q), cmath.exp(1j * float(i.params[0])))
            elif i.name == "Rz":
                d.box((w[q[0]],), cmath.exp(1j * float(i.params[0])))
                d.scalar *= cmath.exp(-0.5j * float(i.params[0]))
            elif i.name == "SWAP":
                w[q[0]], w[q[1]] = w[q[1]], w[q[0]]
            elif i.name == "Fredkin":
                for t, more in ((1, (2,)), (2, (0, 1)), (1, (2,))):  # CNOT, Toffoli, CNOT
                    hadamard(q[t])
                    d.box((w[q[x]] for x in (t, *more)), -1)
                    hadamard(q[t])
            else:
                piece = CircuitIR(c.n_qubits).append(i.name, q, i.params, matrix=i.matrix)
                small = []
                for name, r, a in _basic(piece):
                    small.append((name, r, a))
                    if name == "H":
                        hadamard(r[0])
                    elif name == "SWAP":
                        w[r[0]], w[r[1]] = w[r[1]], w[r[0]]
                    else:
                        d.box((w[x] for x in r), -1 if name == "CZ" else cmath.exp(2j * math.pi * float(a.get("", 0))))
                d.scalar *= _phase_of(i, small)
        d.outputs = w
        return d

    def copy(self) -> "ZHDiagram":
        return ZHDiagram(dict(self.boxes), {v: set(s) for v, s in self.at.items()}, list(self.inputs), list(self.outputs), self.scalar, self.next)

    # ------------------------------------------------------------- rules
    def fix(self, v: int, bit: int) -> None:
        """Give a spider a value and remove it."""
        for s in list(self.at[v]):
            label = self._take(s)
            if bit:
                self.box(s - {v}, label)
        del self.at[v]

    def _border(self) -> set[int]:
        return {*self.inputs, *self.outputs}

    def constraint(self, v: int, border: set[int]) -> bool:
        """All boxes at the inner spider v have -1: replace a spider u by the parity of the others, or v by the factor 2."""
        if v in border or any(self.boxes[s] != -1 for s in self.at[v]):
            return False
        parity = {s - {v} for s in self.at[v]}
        if Wires() in parity and len(parity) == 1:
            self.fix(v, 0)
            self.scalar = 0.0
            return True
        if not parity:
            del self.at[v]
            self.scalar *= 2
            return True
        single = [next(iter(p)) for p in parity if len(p) == 1]
        single = [u for u in single if sum(u in p for p in parity) == 1]
        best = None
        for u in single:
            others = parity - {Wires((u,))}
            if u in border:
                if not (len(others) == 1 and len(next(iter(others))) == 1):
                    continue
                cost = 0
            else:
                rough = sum(self.boxes[s] != -1 for s in self.at[u] if v not in s)
                if rough and len(others) > 3 or any(abs(self.boxes[s]) < NEAR for s in self.at[u] if len(others) > 1):
                    continue
                cost = (len(self.at[u]) - 1) * (len(others) - 1) + rough * (2 ** len(others) - 1 - len(others))
            if best is None or cost < best[0]:
                best = cost, u, others
        if best is None:
            return False
        _, u, others = best
        for s in list(self.at[v]):
            self._take(s)
        del self.at[v]
        self.scalar *= 2  # the sum over v; the sum over u then has one term
        for s in list(self.at[u]):
            label, rest = self._take(s), s - {u}
            for size in range(1, len(others) + 1):  # a^(p xor q) = a^(p + q - 2 p q)
                power = (-2) ** (size - 1)
                if label == -1 and size > 1:
                    break
                for some in combinations(others, size):
                    self.box(rest.union(*some), label ** power)
        if u in border:
            ((w,),) = others
            self.inputs = [w if x == u else x for x in self.inputs]
            self.outputs = [w if x == u else x for x in self.outputs]
        del self.at[u]
        return True

    def average(self, v: int, border: set[int], *, max_neighbours: int = 4, growth: int | None = 0) -> bool:
        """Sum over the inner spider v; its boxes become boxes on its neighbours. Not possible if some sum is 0."""
        if v in border:
            return False
        near = sorted(set().union(*self.at[v]) - {v})
        if len(near) > max_neighbours:
            return False
        parts = [(s - {v}, self.boxes[s]) for s in self.at[v]]
        value = {}
        for size in range(len(near) + 1):
            for some in map(Wires, combinations(near, size)):
                product = 1.0
                for s, label in parts:
                    if s <= some:
                        product *= label
                if abs(1 + product) < 1e-9:
                    return False
                value[some] = 1 + product
        labels = dict(value)
        for w in near:  # from products over subsets to the factors
            for some in labels:
                if w in some:
                    labels[some] /= labels[some - {w}]
        # the loop above needs the old values of the smaller sets; those do not contain w, so they are unchanged
        new = {s: a for s, a in labels.items() if s and abs(a - 1) > NEAR}
        if growth is not None and sum(s not in self.boxes for s in new) > len(parts) + growth:
            return False
        for s, _ in parts:
            self._take(s | {v})
        del self.at[v]
        self.scalar *= labels[Wires()]
        for s, a in new.items():
            self.box(s, a)
        return True

    def simplify(self, *, max_neighbours: int = 4, growth: int | None = 0, end: float = math.inf) -> dict[str, int]:
        """Remove inner spiders until no rule fits. ``growth`` is how many boxes more than before an average may leave."""
        used: Counter[str] = Counter()
        again = True
        while again and self.scalar != 0:
            again, border = False, self._border()
            for name, rule in (("constraint", self.constraint), ("average", lambda v, b: self.average(v, b, max_neighbours=max_neighbours, growth=growth))):
                for v in sorted(self.at, key=lambda v: len(self.at[v])):
                    if v in self.at and rule(v, border):
                        used[name] += 1
                        again = True
                        border = self._border()
                        if self.scalar == 0:
                            break
                        if time.monotonic() > end:
                            raise ResourceLimitExceeded("the time for this diagram has run out")
                if again:
                    break
        return dict(used)

    # ------------------------------------------------------------- numbers
    def counts(self) -> dict[str, int]:
        return {"spiders": len(self.at), "boxes": len(self.boxes), "legs": sum(map(len, self.boxes))}

    def matrix(self, *, max_spiders: int = 18) -> np.ndarray:
        """The map from inputs to outputs, for small diagrams: the sum over all spiders. Here nothing is left out, also no factor."""
        order = list(self.at)
        if len(order) > max_spiders or len(self.inputs) + len(self.outputs) > 12:
            raise ResourceLimitExceeded(f"a diagram with {len(order)} spiders is too large to be added up")
        x, place = np.arange(1 << len(order)), {v: k for k, v in enumerate(order)}
        amp = np.full(len(x), self.scalar, complex)
        for s, a in self.boxes.items():
            m = sum(1 << place[v] for v in s)
            amp[x & m == m] *= a
        row, col = (sum((x >> place[v] & 1) << q for q, v in enumerate(side)) if side else np.zeros(len(x), int) for side in (self.outputs, self.inputs))
        out = np.zeros((1 << len(self.outputs), 1 << len(self.inputs)), complex)
        np.add.at(out, (row, col), amp)
        return out

    def contract(self, output: int | str, input: int | str = 0, *, max_neighbours: int = 10, max_cases: int = 100_000, seconds: float = 60.0) -> "Contraction":
        """<output| C |input>, with what it cost."""
        begin, d, bits = time.perf_counter(), self.copy(), {}
        for side, word in ((d.outputs, output), (d.inputs, input)):
            if isinstance(word, str):
                if len(word) != len(side) or set(word) - {"0", "1"}:
                    raise ValidationError("a bit pattern has the wrong length")
                word = int(word or "0", 2)
            if not 0 <= word < 1 << len(side):
                raise ValidationError("a bit pattern has the wrong length")
            for q, v in enumerate(side):
                if bits.setdefault(v, word >> q & 1) != word >> q & 1:
                    return Contraction(0j, 0, 0, len(d.boxes), time.perf_counter() - begin)
        for v, b in bits.items():
            d.fix(v, b)
        d.inputs = d.outputs = []
        end, total, cases, largest, rules = time.monotonic() + seconds, 0j, 0, len(d.boxes), 0
        todo = [d]
        while todo:
            d = todo.pop()
            cases += 1
            if cases > max_cases:
                raise ResourceLimitExceeded(f"more than {max_cases} cases")
            for limit, growth in ((3, 0), (max_neighbours, 8), (max_neighbours, None)):
                rules += sum(d.simplify(max_neighbours=limit, growth=growth, end=end).values())
                largest = max(largest, len(d.boxes))
                if not d.at or d.scalar == 0:
                    break
            if not d.at or d.scalar == 0:
                total += d.scalar
                continue
            v = max(d.at, key=lambda v: len(d.at[v]))
            other = d.copy()
            d.fix(v, 0)
            other.fix(v, 1)
            todo += [d, other]
        return Contraction(complex(total), cases, rules, largest, time.perf_counter() - begin)

    def amplitude(self, output: int | str, input: int | str = 0, **limits: Any) -> complex:
        return self.contract(output, input, **limits).value


def _phase_of(i: Any, small: list) -> complex:
    """The global phase that was left out when a gate was taken apart: compare one entry of the small matrices."""
    from .quantum.simulator import circuit_unitary
    q = sorted(set(i.qubits))
    place = {w: k for k, w in enumerate(q)}
    exact = circuit_unitary(CircuitIR(len(q)).append(i.name, [place[w] for w in i.qubits], i.params, matrix=i.matrix))
    piece = CircuitIR(len(q))
    for name, r, a in small:
        if name == "phase":
            piece.p(2 * math.pi * float(a.get("", 0)), place[r[0]])
        else:
            piece.append(name, [place[w] for w in r])
    made = circuit_unitary(piece)
    k = np.unravel_index(abs(exact).argmax(), exact.shape)
    return complex(exact[k] / made[k])


@dataclass(frozen=True)
class Contraction:
    """An amplitude, the number of cases it was split into, of rules used, and the largest number of boxes."""

    value: complex
    cases: int
    rules: int
    largest: int
    seconds: float


__all__ = ["Contraction", "ZHDiagram"]
