"""ZX-calculus on graphs: circuits become diagrams, diagrams become smaller, and small diagrams become circuits again.

    d = ZXGraph.of(circuit)
    d.simplify()                       # {"local complementation": 4, "pivot": 7, "gadget": 3, ...}
    better = d.to_circuit()            # up to a global phase
    r = zx_optimize(circuit)           # the same, with a proof of equality and the costs before and after

A diagram has Z spiders with phases, and all edges between spiders carry a Hadamard gate. Phases are exact fractions of a turn, and
named angles stay names, so a circuit with parameters is simplified once for all values. A phase that sits between other spiders and
cannot be removed is moved to a "gadget", a spider with one leg; gadgets on the same wires add up. This is what saves T gates.

The way back to a circuit works because every rule used here keeps a property called gflow. It may need more CNOT gates than before;
``zx_optimize`` reports that and keeps the first circuit if the result is not better by the measure that was asked for.

References: https://arxiv.org/abs/1902.03178 (rules), https://arxiv.org/abs/1903.10477 (gadgets), https://arxiv.org/abs/2003.01664 (way back)
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Iterable, Mapping

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .pathsum_a40 import EqualityProof, prove_equal, turns
from .quantum.circuit_ir import CircuitIR
from .quantum.parameters import Parameter

HALF = Fraction(1, 2)
Phase = dict  # {"": fraction of a turn, "name#uid": factor of that parameter}


def _add(a: Mapping[str, Fraction], b: Mapping[str, Fraction], sign: int = 1) -> Phase:
    out = {k: a.get(k, 0) + sign * b.get(k, 0) for k in {*a, *b}}
    if "" in out:
        out[""] %= 1
    return {k: v for k, v in out.items() if v}


def _pauli(p: Mapping[str, Fraction]) -> bool:
    return not p or set(p) == {""} and p[""] == HALF


def _quarter(p: Mapping[str, Fraction]) -> bool:
    return set(p) == {""} and p[""].denominator == 4


@dataclass
class ZXGraph:
    """Spiders and boundaries by number. ``edges[v][w]`` is True for an edge with a Hadamard gate; only boundaries have plain ones."""

    phase: dict[int, Phase] = field(default_factory=dict)  # of spiders; a boundary has none
    edges: dict[int, dict[int, bool]] = field(default_factory=dict)
    inputs: list[int] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)
    names: dict[str, Any] = field(default_factory=dict)  # the parameters behind the names
    next: int = 0

    # ------------------------------------------------------------- building
    def spider(self, phase: Mapping[str, Fraction] | None = None) -> int:
        v, self.next = self.next, self.next + 1
        self.phase[v], self.edges[v] = dict(phase or {}), {}
        return v

    def _boundary(self) -> int:
        v, self.next = self.next, self.next + 1
        self.edges[v] = {}
        return v

    def _join(self, a: int, b: int, hadamard: bool) -> None:
        self.edges[a][b] = self.edges[b][a] = hadamard

    def _toggle(self, a: int, b: int) -> None:
        """An H edge between two spiders; two of them cancel, and a loop is a phase of half a turn."""
        if a == b:
            self.phase[a] = _add(self.phase[a], {"": HALF})
        elif b in self.edges[a]:
            del self.edges[a][b], self.edges[b][a]
        else:
            self._join(a, b, True)

    def _remove(self, v: int) -> None:
        for w in self.edges.pop(v):
            del self.edges[w][v]
        self.phase.pop(v, None)

    @classmethod
    def of(cls, circuit: Any) -> "ZXGraph":
        """The diagram of a circuit of unitary gates."""
        from .interop import as_ir
        c, g = as_ir(circuit), cls()
        g.names = {f"{p.name}#{p.uid}": p for p in c.parameters}
        g.inputs = [g._boundary() for _ in range(c.n_qubits)]
        last, turned = [], [False] * c.n_qubits  # the last spider of each wire, and whether a Hadamard gate follows it
        for b in g.inputs:
            last.append(g.spider())
            g._join(b, last[-1], False)

        def here(q: int) -> int:
            if turned[q]:
                v = g.spider()
                g._join(last[q], v, True)
                last[q], turned[q] = v, False
            return last[q]
        for name, q, angle in _basic(c):
            if name == "H":
                turned[q[0]] = not turned[q[0]]
            elif name == "phase":
                v = here(q[0])
                g.phase[v] = _add(g.phase[v], angle)
            elif name == "CZ":
                g._toggle(here(q[0]), here(q[1]))
            else:  # SWAP
                a, b = q
                last[a], last[b], turned[a], turned[b] = last[b], last[a], turned[b], turned[a]
        g.outputs = [g._boundary() for _ in range(c.n_qubits)]
        for q, b in enumerate(g.outputs):
            g._join(last[q], b, turned[q])
        return g

    def copy(self) -> "ZXGraph":
        return ZXGraph({v: dict(p) for v, p in self.phase.items()}, {v: dict(e) for v, e in self.edges.items()}, list(self.inputs), list(self.outputs), dict(self.names), self.next)

    # ------------------------------------------------------------- rules
    def _inner(self, v: int) -> bool:
        return v in self.phase and all(w in self.phase for w in self.edges[v])

    def fuse_identity(self, v: int) -> bool:
        """A spider without phase on a wire does nothing."""
        if v not in self.phase or self.phase[v] or len(self.edges[v]) != 2:
            return False
        a, b = sorted(self.edges[v], key=lambda w: w in self.phase)  # a boundary first
        ha, hb = self.edges[v][a], self.edges[v][b]
        if b not in self.phase:
            return False  # every wire keeps one spider
        if a not in self.phase:
            if a in self.edges[b]:
                return False  # cannot happen in a circuit, but a graph could be made by hand
            self._remove(v)
            self._join(a, b, ha ^ hb)
            return True
        self._remove(v)  # H H = 1, so a and b become one spider
        self.phase[b] = _add(self.phase[b], self.phase[a])
        for w, h in list(self.edges[a].items()):
            if w == b:
                self._toggle(b, b)
            elif w in self.phase:
                self._toggle(b, w)
            elif w in self.edges[b]:
                raise AssertionError("a boundary has two edges")
            else:
                self._join(b, w, h)
        self._remove(a)
        return True

    def local_complement(self, v: int) -> bool:
        """Remove an inner spider with a quarter turn: its neighbours are joined with each other."""
        if not self._inner(v) or not _quarter(self.phase[v]):
            return False
        near, p = list(self.edges[v]), self.phase[v]
        self._remove(v)
        for i, a in enumerate(near):
            self.phase[a] = _add(self.phase[a], p, -1)
            for b in near[:i]:
                self._toggle(a, b)
        return True

    def pivot(self, u: int, v: int) -> bool:
        """Remove two joined inner spiders whose phases are 0 or half a turn."""
        if not self._inner(u) or not self._inner(v) or v not in self.edges[u] or not _pauli(self.phase[u]) or not _pauli(self.phase[v]):
            return False
        pu, pv = self.phase[u], self.phase[v]
        nu, nv = set(self.edges[u]) - {v}, set(self.edges[v]) - {u}
        both = nu & nv
        only_u, only_v = nu - both, nv - both
        self._remove(u)
        self._remove(v)
        for a, bs in ((only_u, only_v), (only_u, both), (only_v, both)):
            for x in a:
                for y in bs:
                    self._toggle(x, y)
        for x in only_u:
            self.phase[x] = _add(self.phase[x], pv)
        for x in only_v:
            self.phase[x] = _add(self.phase[x], pu)
        for x in both:
            self.phase[x] = _add(_add(self.phase[x], _add(pu, pv)), {"": HALF})
        return True

    def _free(self, v: int) -> None:
        """Put a new spider between v and each of its boundaries."""
        for b, h in [(b, h) for b, h in self.edges[v].items() if b not in self.phase]:
            z = self.spider()
            del self.edges[v][b], self.edges[b][v]
            self._join(v, z, True)
            self._join(z, b, not h)

    def _gadget(self, v: int) -> None:
        """Move the phase of v to a leaf: v - hub - leaf."""
        hub, leaf = self.spider(), self.spider(self.phase[v])
        self.phase[v] = {}
        self._join(v, hub, True)
        self._join(hub, leaf, True)

    def _is_hub(self, v: int) -> bool:
        return any(len(self.edges[w]) == 1 for w in self.edges[v] if w in self.phase)

    def _tidy_gadgets(self) -> int:
        """Gadgets without a sign at the hub, and one for each set of wires."""
        by, count = {}, 0
        for leaf in [v for v in self.phase if len(self.edges[v]) == 1]:
            (hub,) = self.edges[leaf]
            if hub not in self.phase or not self._inner(hub) or not _pauli(self.phase[hub]) or len(self.edges[hub]) < 2:
                continue
            if self.phase[hub]:  # half a turn at the hub turns the sign of the leaf
                self.phase[hub], self.phase[leaf] = {}, _add({}, self.phase[leaf], -1)
            wires = frozenset(self.edges[hub]) - {leaf}
            if wires in by and by[wires][0] != hub:
                first = by[wires][1]
                self.phase[first] = _add(self.phase[first], self.phase[leaf])
                self._remove(leaf)
                self._remove(hub)
                count += 1
            else:
                by[wires] = (hub, leaf)
        for wires, (hub, leaf) in by.items():
            if leaf in self.phase and hub in self.phase and not self.phase[leaf]:  # an empty gadget
                self._remove(leaf)
                self._remove(hub)
                count += 1
        return count

    def simplify(self, *, gadgets: bool = True, max_steps: int = 1_000_000) -> dict[str, int]:
        """Use the rules until none fits. Returns how often each was used."""
        used: Counter[str] = Counter()

        def clifford() -> None:
            again = True
            while again:
                again = False
                for v in list(self.phase):
                    if v not in self.phase:
                        continue
                    if self.fuse_identity(v):
                        used["identity"] += 1
                    elif self.local_complement(v):
                        used["local complementation"] += 1
                    elif _pauli(self.phase[v]) and self._inner(v):
                        w = next((w for w in self.edges[v] if _pauli(self.phase[w]) and self._inner(w)), None)
                        if w is None:
                            continue
                        self.pivot(v, w)
                        used["pivot"] += 1
                    else:
                        continue
                    again = True
                    if used.total() > max_steps:
                        raise ResourceLimitExceeded(f"more than {max_steps} rewriting steps")
        clifford()
        while gadgets:
            found = None
            for u in self.phase:
                if _pauli(self.phase[u]) and self._inner(u) and len(self.edges[u]) > 1 and not self._is_hub(u):
                    # first a neighbour inside the diagram, then one at its border; the one with the fewest edges
                    options = [w for w in self.edges[u] if not self._is_hub(w) and len(self.edges[w]) > 1]
                    if options:
                        found = u, min(options, key=lambda w: (not self._inner(w), len(self.edges[w]), w))
                        if self._inner(found[1]):
                            break
            if found:
                u, v = found
                self._free(v)
                if _quarter(self.phase[v]):  # at the border; now u gets a quarter turn and goes as well
                    self.local_complement(v)
                    self.local_complement(u)
                    used["local complementation"] += 2
                else:
                    used["pivot" if _pauli(self.phase[v]) else "gadget"] += 1
                    if not _pauli(self.phase[v]):
                        self._gadget(v)
                    self.pivot(u, v)
            merged = self._tidy_gadgets()
            used["fused gadgets"] += merged
            clifford()
            if not found and not merged:
                break
        return {k: n for k, n in used.items() if n}

    # ------------------------------------------------------------- numbers
    def counts(self) -> dict[str, int]:
        """Spiders, edges and phases that are no multiple of a quarter turn."""
        return {"spiders": len(self.phase), "edges": sum(map(len, self.edges.values())) // 2, "non_clifford": sum(not _pauli(p) and not _quarter(p) for p in self.phase.values())}

    def matrix(self, values: Mapping[Any, float] | None = None, *, max_spiders: int = 18) -> np.ndarray:
        """The map from inputs to outputs up to a factor, for small diagrams: the sum over all spiders."""
        order = list(self.phase)
        if len(order) > max_spiders or len(self.inputs) + len(self.outputs) > 12:
            raise ResourceLimitExceeded(f"a diagram with {len(order)} spiders is too large to be added up")
        given = {f"{k.name}#{k.uid}" if hasattr(k, "uid") else str(k): float(v) for k, v in (values or {}).items()}
        x, place = np.arange(1 << len(order)), {v: k for k, v in enumerate(order)}
        amp = np.ones(len(x), complex)
        for v, p in self.phase.items():
            angle = sum(float(a) * 2 * math.pi if not k else float(a) * given[k if k in given else k.split("#")[0]] for k, a in p.items())
            amp *= np.where(x >> place[v] & 1, np.exp(1j * angle), 1)
            for w, h in self.edges[v].items():
                if w in self.phase and w < v:
                    amp *= np.where(x >> place[v] & x >> place[w] & 1, -1, 1)
        out = np.zeros((1 << len(self.outputs), 1 << len(self.inputs)), complex)
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                part = amp.copy()
                for side, bits in ((self.outputs, i), (self.inputs, j)):
                    for q, b in enumerate(side):
                        ((v, h),) = self.edges[b].items()
                        bit, s = bits >> q & 1, x >> place[v] & 1
                        part *= np.where(s & bit, -1, 1) if h else s == bit
                out[i, j] = part.sum()
        return out

    # ------------------------------------------------------------- way back
    def to_circuit(self) -> CircuitIR:
        """A circuit with the same effect up to a factor. Works for diagrams made by ``of`` and ``simplify``."""
        g, n, gates = self.copy(), len(self.outputs), []  # from the end of the circuit to its beginning
        front: list[int] = []
        for b in g.outputs:
            ((v, h),) = g.edges[b].items()
            if v not in g.phase or v in front:  # a spider with two outputs is split
                z = g.spider()
                del g.edges[b][v], g.edges[v][b]
                g._join(v, z, True)
                g._join(z, b, not h)
                v = z
            front.append(v)
        while True:
            for q, v in enumerate(front):
                b = g.outputs[q]
                if g.edges[b][v]:
                    gates.append(("H", (q,), None))
                    g._join(b, v, False)
                if g.phase[v]:
                    gates.append(("phase", (q,), g.phase[v]))
                    g.phase[v] = {}
            for q, v in enumerate(front):
                for r in range(q):
                    if front[r] in g.edges[v]:
                        gates.append(("CZ", (r, q), None))
                        g._toggle(v, front[r])
            at, rows = set(front), []
            for q, v in enumerate(front):
                entry = [w for w in g.edges[v] if w in g.inputs]
                inner = [w for w in g.edges[v] if w in g.phase]
                if entry and (inner or len(entry) > 1):  # give the input a spider of its own
                    for w in entry:
                        z, h = g.spider(), g.edges[v][w]
                        del g.edges[v][w], g.edges[w][v]
                        g._join(v, z, True)
                        g._join(z, w, not h)
                        inner.append(z)
                rows.append(set(inner))
            if not any(rows):
                break
            hubs = [(q, w) for q in range(n) for w in rows[q] if g._is_hub(w) and w not in at]
            if hubs:
                q, w = hubs[0]
                v, b = front[q], g.outputs[q]
                if g.phase[w] and not _pauli(g.phase[w]):
                    raise FeatureNotAvailableError("this diagram has no circuit that this method finds")
                g._free(v)
                front[q] = next(iter(g.edges[b]))
                g.pivot(v, w)
                continue
            # sums of rows with one entry left
            work = [(set(r), {q}) for q, r in enumerate(rows) if r]
            done: list[tuple[int, set, set]] = []
            for k in range(len(work)):
                row, made = work[k]
                for p, r, m in done:
                    if p in row:
                        row, made = row ^ r, made ^ m
                if row:
                    p = min(row)
                    done = [(a, r ^ row, m ^ made) if p in r else (a, r, m) for a, r, m in done] + [(p, row, made)]
            single = [(len(made), sorted(made), row) for _, row, made in done if len(row) == 1]
            if not single:
                raise FeatureNotAvailableError("this diagram has no circuit that this method finds")
            _, made, row = min(single, key=lambda t: t[:2])
            keep = min(made, key=lambda q: len(rows[q]))
            for q in made:
                if q != keep:  # row keep += row q
                    gates.append(("CNOT", (keep, q), None))
                    for w in rows[q]:
                        g._toggle(front[keep], w)
            (w,), v, b = row, front[keep], g.outputs[keep]
            g._remove(v)
            g._join(w, b, True)
            front[keep] = w
        # what is left are wires from inputs to outputs
        start = []
        for q, v in enumerate(front):
            ((b, h),) = [(w, h) for w, h in g.edges[v].items() if w in g.inputs] or [(None, False)]
            if b is None:
                raise FeatureNotAvailableError("this diagram has no circuit that this method finds")
            start.append(g.inputs.index(b))
            if h:
                gates.append(("H", (q,), None))
        for q in range(n):  # output q comes from input start[q]
            while start[q] != q:
                r = start[q]
                gates.append(("SWAP", (q, r), None))
                start[q], start[r] = start[r], start[q]
        if len(g.phase) > n:
            raise FeatureNotAvailableError("this diagram has no circuit that this method finds")
        return _assemble(n, gates[::-1], self.names)


def _basic(c: CircuitIR) -> Iterable[tuple[str, tuple[int, ...], Phase | None]]:
    """The circuit in H, CZ, SWAP and phases."""
    z = {"Z": Fraction(1, 2), "S": Fraction(1, 4), "Sdg": Fraction(3, 4), "T": Fraction(1, 8), "Tdg": Fraction(7, 8)}

    def turn(q, a):
        return ("phase", (q,), a)

    def cx(a, b):
        return [("H", (b,), None), ("CZ", (a, b), None), ("H", (b,), None)]

    def part(a: Phase, f: Fraction) -> Phase:
        return {k: v * f for k, v in a.items()}

    def cp(a: Phase, u: int, v: int):  # the phase of u v is (u + v - (u xor v)) / 2
        return [turn(u, part(a, HALF)), turn(v, part(a, HALF)), *cx(u, v), turn(v, part(a, -HALF)), *cx(u, v)]

    def ccz(u, v, w):
        e, f = {"": Fraction(1, 8)}, {"": Fraction(7, 8)}
        return [*cx(v, w), turn(w, f), *cx(u, w), turn(w, e), *cx(v, w), turn(w, f), *cx(u, w), turn(w, e), turn(v, e), *cx(u, v), turn(v, f), *cx(u, v), turn(u, e)]

    def one(name: str, q: tuple[int, ...], params: tuple[Any, ...], i: Any) -> list:
        h = lambda w: ("H", (w,), None)  # noqa: E731
        if name in ("I", "barrier"):
            return []
        if name == "H":
            return [h(q[0])]
        if name in z:
            return [turn(q[0], {"": z[name]})]
        if name in ("Rz", "Phase", "U1"):
            return [turn(q[0], turns(params[0]))]
        if name in ("X", "SX", "SXdg", "Rx"):
            a = turns(params[0]) if name == "Rx" else {"": {"X": HALF, "SX": HALF / 2, "SXdg": 3 * HALF / 2}[name]}
            return [h(q[0]), turn(q[0], a), h(q[0])]
        if name in ("Y", "Ry"):
            a = turns(params[0]) if name == "Ry" else {"": HALF}
            return [turn(q[0], {"": Fraction(3, 4)}), h(q[0]), turn(q[0], a), h(q[0]), turn(q[0], {"": Fraction(1, 4)})]
        if name == "CZ":
            return [("CZ", q, None)]
        if name == "CNOT":
            return cx(*q)
        if name == "CY":
            return [turn(q[1], {"": Fraction(3, 4)}), *cx(*q), turn(q[1], {"": Fraction(1, 4)})]
        if name == "SWAP":
            return [("SWAP", q, None)]
        if name == "DCX":
            return [*cx(*q), *cx(q[1], q[0])]
        if name in ("iSWAP", "fSWAP"):
            return [*(turn(w, {"": Fraction(1, 4)}) for w in q if name == "iSWAP"), ("CZ", q, None), ("SWAP", q, None)]
        if name == "CP":
            return cp(turns(params[0]), *q)
        if name in ("RZZ", "CRz"):
            a = turns(params[0])
            return [*cx(*q), turn(q[1], a if name == "RZZ" else part(a, -HALF)), *cx(*q), *([turn(q[1], part(a, HALF))] if name == "CRz" else [])]
        if name in ("RXX", "RYY"):
            before = [x for w in q for x in ([turn(w, {"": Fraction(3, 4)})] if name == "RYY" else []) + [h(w)]]
            after = [x for w in q for x in [h(w)] + ([turn(w, {"": Fraction(1, 4)})] if name == "RYY" else [])]
            return before + one("RZZ", q, params, i) + after
        if name == "RZX":
            return [h(q[1]), *one("RZZ", q, params, i), h(q[1])]
        if name == "CRx":
            return [h(q[1]), *one("CRz", q, params, i), h(q[1])]
        if name == "CRy":
            return [turn(q[1], {"": Fraction(3, 4)}), *one("CRx", q, params, i), turn(q[1], {"": Fraction(1, 4)})]
        if name in ("CCZ", "Toffoli"):
            return ccz(*q) if name == "CCZ" else [h(q[2]), *ccz(*q), h(q[2])]
        if name == "Fredkin":
            return [*cx(q[2], q[1]), h(q[2]), *ccz(*q), h(q[2]), *cx(q[2], q[1])]
        if name == "U3":
            return [turn(q[0], turns(params[2])), *one("Ry", q, params[:1], i), turn(q[0], turns(params[1]))]
        if name in ("CH",):
            back = one("Ry", q[1:], (-math.pi / 4,), i)
            return [*back, ("CZ", q, None), *one("Ry", q[1:], (math.pi / 4,), i)]
        if any(set(turns(p)) - {""} for p in params):
            raise FeatureNotAvailableError(f"{name} with named angles has no diagram here; give the parameters values")
        from .qir_a29 import lower_gates
        small = lower_gates(CircuitIR(len(q)).append(name, range(len(q)), i.numeric_params(), matrix=i.matrix), {"Ry", "Rz", "CNOT", "X", "H", "S", "T"})
        return [x for s in small for x in one(s.name, tuple(q[k] for k in s.qubits), tuple(s.params), s)]
    for k, i in enumerate(c):
        if not i.is_gate and i.name != "barrier" or i.condition is not None:
            raise FeatureNotAvailableError(f"instruction {k} ({i.name}): only gates without conditions have a diagram here")
        yield from one(i.name, tuple(i.qubits), tuple(i.params), i)


def _assemble(n: int, gates: list, names: Mapping[str, Any]) -> CircuitIR:
    """Join what stands next to each other, and write a circuit."""
    out: list = []  # entries become None when they cancel
    for name, q, a in gates:
        k = len(out) - 1
        while k >= 0 and (out[k] is None or not set(out[k][1]) & set(q) or _commute(out[k], (name, q, a))):
            if out[k] is not None and out[k][0] == name and (out[k][1] == q or name in ("CZ", "SWAP") and set(out[k][1]) == set(q)):
                break
            k -= 1
        if k >= 0 and out[k][0] == name and (out[k][1] == q or name in ("CZ", "SWAP") and set(out[k][1]) == set(q)):
            if name == "phase":
                p = _add(out[k][2], a)
                out[k] = (name, q, p) if p else None
            else:
                out[k] = None
        else:
            out.append((name, q, a))
    c, fixed = CircuitIR(n), {Fraction(1, 2): "Z", Fraction(1, 4): "S", Fraction(3, 4): "Sdg", Fraction(1, 8): "T", Fraction(7, 8): "Tdg"}
    for name, q, a in filter(None, out):
        if name != "phase":
            c.append(name, q)
        elif set(a) == {""} and a[""] in fixed:
            c.append(fixed[a[""]], q)
        else:
            t = a.get("", Fraction(0))
            angle: Any = float(t if t <= HALF else t - 1) * 2 * math.pi
            for k, f in a.items():
                if k:
                    angle = names[k] * float(f) + angle
            c.p(angle, q[0])
    return c


def _commute(a: tuple, b: tuple) -> bool:
    """Both diagonal, or CNOT gates that share only controls or only targets, or a diagonal gate on a control."""
    diagonal = ("phase", "CZ")
    if a[0] in diagonal and b[0] in diagonal:
        return True
    if a[0] == b[0] == "CNOT":
        return a[1][0] != b[1][1] and a[1][1] != b[1][0]
    if b[0] == "CNOT":
        a, b = b, a
    return a[0] == "CNOT" and b[0] in diagonal and a[1][1] not in b[1]


def costs(circuit: Any) -> dict[str, int]:
    """Gates, those on two or more qubits, phases that are no Clifford gates, and depth, all in H, CZ, CNOT and phases."""
    from .interop import as_ir
    c = as_ir(circuit)
    pieces = list(_basic(c))
    odd = sum(name == "phase" and not _pauli(a) and not _quarter(a) for name, _, a in pieces)
    level = [0] * c.n_qubits
    for i in c:
        if i.is_gate:
            top = 1 + max(level[q] for q in i.qubits)
            for q in i.qubits:
                level[q] = top
    return {"gates": sum(i.is_gate for i in c), "two_qubit": sum(name == "CZ" for name, _, _ in pieces) + 3 * sum(name == "SWAP" for name, _, _ in pieces), "non_clifford": odd, "depth": max(level, default=0)}


def zx_equal(a: Any, b: Any) -> EqualityProof:
    """Simplify the diagram of ``a`` followed by the inverse of ``b``. If only wires are left, the circuits are equal up to a phase.

    Otherwise the status is "unknown": this does not show a difference. The phase itself is not worked out.
    """
    from .interop import as_ir
    a, b, start = as_ir(a), as_ir(b), time.perf_counter()
    if a.n_qubits != b.n_qubits:
        raise ValidationError(f"the circuits have {a.n_qubits} and {b.n_qubits} qubits")
    g = ZXGraph.of(a.copy().compose(b.inverse()))
    first = g.counts()["spiders"]
    rules = g.simplify()
    same = len(g.phase) == a.n_qubits
    for i, o in zip(g.inputs, g.outputs):
        ((v, h),) = g.edges[i].items()
        same = same and v in g.phase and not g.phase[v] and g.edges[v] == {i: h, o: h}
    return EqualityProof("equal" if same else "unknown", "diagrams" if same else "", None, None, 0 if same else len(g.phase) - a.n_qubits, 0.0,
                         {"spiders": first, "rules": rules, "seconds": time.perf_counter() - start, "qubits": a.n_qubits})


@dataclass(frozen=True)
class ZXResult:
    """``circuit`` is never worse than the given one by the chosen measure. ``proof`` compares it with the given one.

    If ``proof.phase`` is None, the global phase between them is not known; it matters only when the circuit gets a control.
    """

    circuit: CircuitIR
    proof: EqualityProof
    before: dict[str, int]
    after: dict[str, int]
    found: dict[str, int]
    rules: dict[str, int]
    sizes: tuple[dict[str, int], dict[str, int]]
    seconds: float


def zx_optimize(circuit: Any, *, goal: str = "non_clifford", gadgets: bool = True) -> ZXResult:
    """Simplify a circuit through its diagram. ``goal`` is "non_clifford", "two_qubit", "gates" or "depth".

    ``found`` has the costs of the circuit made from the diagram, also if it was not better. The given circuit comes back then, and
    also if equality could not be proved. The proof is tried with sums over paths first, because they are other code than the
    rules used here, and then with ``zx_equal``.
    """
    from .interop import as_ir
    c, start = as_ir(circuit), time.perf_counter()
    before = costs(c)
    if goal not in before:
        raise ValidationError(f"goal must be one of {sorted(before)}")
    g = ZXGraph.of(c)
    first = g.counts()
    rules = g.simplify(gadgets=gadgets)
    out = g.to_circuit()
    after = costs(out)
    proof = prove_equal(c, out, max_terms=5000, seconds=5.0)
    if proof.status == "unknown":
        proof = zx_equal(c, out)
    rest = [k for k in ("non_clifford", "two_qubit", "gates", "depth") if k != goal]
    better = [after[k] for k in (goal, *rest)] < [before[k] for k in (goal, *rest)]
    if proof and better:
        if proof.phase is not None:
            out.global_phase = proof.phase
        best = out
    else:
        best = c.copy()
    return ZXResult(best, proof, before, after if best is out else before, after, rules, (first, g.counts()), time.perf_counter() - start)


__all__ = ["ZXGraph", "ZXResult", "costs", "zx_equal", "zx_optimize"]
