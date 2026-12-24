"""Equality saturation for circuits (roadmap AR-005).

A run of gates is stored as a linked list inside an e-graph: a node is (first gate, class of the rest), and all lists of one
class are the same operator. Rules add further lists to a class without removing any, so the order in which they are tried does
not matter. At the end the cheapest list of the whole circuit is read back. See Willsey et al., "egg" (arXiv 2004.03082).

    result = saturate_optimize(circuit)
    result.circuit, result.report["after"], result.report["peak_bytes"]

Every rewrite that enters the graph is first compared as a matrix, so a wrong rule raises instead of changing a circuit. The
search stops at its limits: it finds the cheapest list it has seen, not the cheapest that exists. Measurements, resets,
conditions, barriers and custom matrices are walls that no rule crosses.
"""
from __future__ import annotations

import math
import time
import tracemalloc
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

import numpy as np

from .errors import ResourceLimitExceeded, UnboundParameterError, ValidationError, VerificationError
from .interop import as_ir
from .quantum.circuit_ir import CircuitIR

__all__ = ["SaturationResult", "circuit_metrics", "commute", "default_cost", "rewrite", "saturate_optimize", "window_distance"]

_DIAGONAL = frozenset({"Z", "S", "Sdg", "T", "Tdg", "Rz", "Phase", "CZ", "CCZ", "CP", "RZZ", "CRz"})
_PHASE = {"Z": math.pi, "S": math.pi / 2, "Sdg": -math.pi / 2, "T": math.pi / 4, "Tdg": -math.pi / 4}
_SELF_INVERSE = frozenset({"X", "Y", "Z", "H", "CNOT", "CZ", "SWAP", "Toffoli", "CCZ", "CY", "CH"})
_SYMMETRIC = frozenset({"CZ", "SWAP", "CCZ", "CP", "RZZ", "RXX", "RYY"})
_PERIOD = {**dict.fromkeys(("Rx", "Ry", "Rz", "RXX", "RYY", "RZZ"), 4 * math.pi), "CP": 2 * math.pi}

# A gate here is (name, qubits, angles), all of them tuples.


def _matrix(gates, wires) -> np.ndarray:
    c = CircuitIR(len(wires))
    for name, qubits, params in gates:
        c.append(name, [wires.index(q) for q in qubits], params)
    return c.unitary_matrix(max_qubits=len(wires))


@lru_cache(maxsize=1 << 16)
def _distance(a: tuple, b: tuple, width: int) -> float:
    wires = list(range(width))
    return float(np.abs(_matrix(a, wires) - _matrix(b, wires)).max())


def window_distance(a, b) -> float:
    """Largest difference between the matrices of two short gate lists, global phase included."""
    wires: dict[int, int] = {}
    for gate in (*a, *b):
        for q in gate[1]:
            wires.setdefault(q, len(wires))
    if len(wires) > 8:
        raise ResourceLimitExceeded("a window is limited to 8 qubits")
    local = [tuple((n, tuple(wires[q] for q in qs), tuple(ps)) for n, qs, ps in gates) for gates in (a, b)]
    return _distance(local[0], local[1], max(1, len(wires)))


@lru_cache(maxsize=1 << 16)
def _verify_rewrite(old: tuple, new: tuple) -> None:
    off = window_distance(old, new)
    if off > 1e-9:
        raise VerificationError(f"a rewrite rule is wrong: {old} -> {new} differs by {off:.3g}")


def commute(a, b) -> bool:
    """A sufficient rule, not a necessary one: ``False`` only means that no rule here swaps them."""
    if not set(a[1]) & set(b[1]):
        return True
    if a[0] in _DIAGONAL and b[0] in _DIAGONAL:
        return True
    for x, y in ((a, b), (b, a)):
        if x[0] == "CNOT":
            control, target = x[1]
            if y[0] in _DIAGONAL and target not in y[1]:
                return True
            if y[0] in ("X", "Rx", "SX") and y[1] == (target,):
                return True
            if y[0] == "CNOT":
                return control != y[1][1] and target != y[1][0]
    return False


def _same_wires(name, a, b) -> bool:
    if name == "Toffoli":
        return set(a[:2]) == set(b[:2]) and a[2] == b[2]
    return set(a) == set(b) if name in _SYMMETRIC else a == b


def _phase_gate(qubits, angle) -> list:
    if abs(math.remainder(angle, 2 * math.pi)) < 1e-12:
        return []
    for name, value in _PHASE.items():
        if abs(math.remainder(angle - value, 2 * math.pi)) < 1e-12:
            return [(name, qubits, ())]
    return [("Phase", qubits, (math.remainder(angle, 2 * math.pi),))]


def _pair(a, b):
    n1, q1, p1 = a
    n2, q2, p2 = b
    if n1 == n2 and n1 in _SELF_INVERSE and _same_wires(n1, q1, q2):
        return []
    if q1 == q2 and (n1 in _PHASE or n1 == "Phase") and (n2 in _PHASE or n2 == "Phase"):
        return _phase_gate(q1, (p1[0] if p1 else _PHASE[n1]) + (p2[0] if p2 else _PHASE[n2]))
    if n1 == n2 and n1 in _PERIOD and _same_wires(n1, q1, q2):
        total = math.remainder(p1[0] + p2[0], _PERIOD[n1])
        return [] if abs(total) < 1e-12 else [(n1, q1, (total,))]
    return None


def rewrite(window):
    """The shorter or turned form of exactly this window of 2, 3 or 5 gates, or ``None``."""
    if len(window) == 2:
        return _pair(*window)
    if len(window) == 3:
        a, b, c = window
        if a[0] == c[0] == "H" and a[1] == c[1]:
            h = a[1][0]
            if b[1] == a[1] and b[0] in ("X", "Z"):
                return [("Z" if b[0] == "X" else "X", a[1], ())]
            if b[0] == "CZ" and h in b[1]:
                other = b[1][0] if b[1][1] == h else b[1][1]
                return [("CNOT", (other, h), ())]
            if b[0] == "CNOT" and b[1][1] == h:
                return [("CZ", b[1], ())]
        if a == c and a[0] == b[0] == "CNOT":
            (x, y), (u, z) = a[1], b[1]
            if u == y and z not in (x, y):
                return [b, ("CNOT", (x, z), ())]
    if len(window) == 5:
        middle = window[2]
        if middle[0] == "CNOT":
            wires = set(middle[1])
            sides = (window[:2], window[3:])
            if all(g[0] == "H" for side in sides for g in side) and all({g[1][0] for g in side} == wires for side in sides):
                return [("CNOT", (middle[1][1], middle[1][0]), ())]
    return None


def default_cost(name: str, qubits) -> float:
    """1 for a gate on one qubit, 10 on two, 60 on more."""
    return (1.0, 10.0, 60.0)[min(len(qubits), 3) - 1]


class _EGraph:
    """Class 0 is the end of the list."""

    def __init__(self) -> None:
        self.parent = [0]
        self.memo: dict[tuple, int] = {}
        self.classes: dict[int, list] = {}

    def find(self, c: int) -> int:
        p = self.parent
        while p[c] != c:
            p[c] = p[p[c]]
            c = p[c]
        return c

    def add(self, gate, child: int) -> int:
        key = (gate, self.find(child))
        found = self.memo.get(key)
        if found is not None:
            return self.find(found)
        new = len(self.parent)
        self.parent.append(new)
        self.memo[key] = new
        return new

    def union(self, a: int, b: int) -> bool:
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        self.parent[max(a, b)] = min(a, b)
        return True

    def rebuild(self) -> None:
        """Equal nodes must be in one class (congruence)."""
        changed = True
        while changed:
            changed, memo = False, {}
            for (gate, child), c in self.memo.items():
                key = (gate, self.find(child))
                if key in memo:
                    changed |= self.union(memo[key], c)
                memo[key] = self.find(c)
            self.memo = memo
        self.classes = {}
        for key, c in self.memo.items():
            self.classes.setdefault(self.find(c), []).append(key)

    def prefixes(self, c: int, cap: int):
        """Gate lists of up to 5 gates that start in class ``c``, shortest first, with the class that follows."""
        queue, out, at = [((), c)], [], 0
        while at < len(queue) and len(out) < cap:
            gates, k = queue[at]
            at += 1
            for gate, child in self.classes.get(self.find(k), ()):
                seq = (*gates, gate)
                out.append((seq, child))
                if len(seq) < 5:
                    queue.append((seq, child))
        return out

    def cheapest(self, root: int, cost) -> list:
        best, pick = {self.find(0): 0.0}, {}
        changed = True
        while changed:
            changed = False
            for (gate, child), c in self.memo.items():
                c, child = self.find(c), self.find(child)
                if child in best:
                    total = cost(gate[0], gate[1]) + best[child]
                    if total < best.get(c, math.inf) - 1e-12:
                        best[c], pick[c], changed = total, (gate, child), True
        out, c = [], self.find(root)
        while c != self.find(0):
            gate, c = pick[c]
            out.append(gate)
        return out


def _saturate(gates, cost, max_nodes, max_iterations, deadline, history, tag):
    graph = _EGraph()
    root = 0
    for gate in reversed(gates):
        root = graph.add(gate, root)
    graph.rebuild()
    stop = "iteration limit"
    done: set[tuple] = set()  # rewrites already in the graph
    for iteration in range(max_iterations):
        start, before = time.perf_counter(), (len(graph.memo), len(graph.classes))
        matches = []
        for c in list(graph.classes):
            for seq, tail in graph.prefixes(c, 48):
                if (seq, tail) in done:
                    continue
                done.add((seq, tail))
                if len(seq) == 2 and seq[0] != seq[1] and commute(*seq):
                    matches.append((c, seq, (seq[1], seq[0]), tail))
                if len(seq) in (2, 3, 5):
                    rhs = rewrite(seq)
                    if rhs is not None:
                        matches.append((c, seq, tuple(rhs), tail))
            if time.perf_counter() > deadline:
                break
        # shortening rules first: they must not be lost when the node limit is reached
        matches.sort(key=lambda m: len(m[2]) - len(m[1]))
        merged, full = 0, False
        for number, (c, seq, rhs, tail) in enumerate(matches):
            if number % 64 == 63 and time.perf_counter() > deadline:
                break
            if len(graph.memo) >= max_nodes:
                full = True
                break
            _verify_rewrite(seq, rhs)
            new = tail
            for gate in reversed(rhs):
                new = graph.add(gate, new)
            merged += graph.union(c, new)
        graph.rebuild()
        history.append({**tag, "iteration": iteration, "nodes": len(graph.memo), "classes": len(graph.classes), "matches": len(matches),
                        "merged": merged, "seconds": time.perf_counter() - start})
        if full:
            stop = "node limit"
            break
        if time.perf_counter() > deadline:
            stop = "time limit"
            break
        if (len(graph.memo), len(graph.classes)) == before:
            stop = "saturated"
            break
    return graph.cheapest(root, cost), stop


def circuit_metrics(circuit: CircuitIR) -> dict[str, int]:
    gates = [i for i in circuit if i.is_gate]
    return {"gates": len(gates), "two_qubit_gates": sum(len(i.qubits) > 1 for i in gates), "depth": circuit.depth()}


def _plain(instruction):
    """The gate tuple, or ``None`` for anything a rule may not touch."""
    i = instruction
    if not i.is_gate or i.condition is not None or i.matrix is not None:
        return None
    return (i.name, tuple(i.qubits), tuple(float(p) for p in i.numeric_params()))


@dataclass
class SaturationResult:
    circuit: CircuitIR
    report: dict[str, Any] = field(default_factory=dict)


def saturate_optimize(source, *, cost: Callable[[str, tuple], float] | None = None, max_nodes: int = 5000, max_iterations: int = 10,
                      max_rounds: int = 4, window: int = 24, max_seconds: float = 30.0, max_gates: int = 2000) -> SaturationResult:
    """Rewrite every run of gates to the cheapest form that equality saturation finds. ``cost(name, qubits)`` must be positive."""
    c = as_ir(source)
    if not c.is_bound():
        raise UnboundParameterError("give every parameter a value first")
    for value, label in ((max_nodes, "max_nodes"), (max_iterations, "max_iterations"), (max_rounds, "max_rounds"), (window, "window"), (max_gates, "max_gates")):
        if type(value) is not int or value < 1:
            raise ValidationError(f"{label} must be a positive whole number")
    if window < 6:
        raise ValidationError("window must be at least 6 gates")
    if not max_seconds > 0:
        raise ValidationError("max_seconds must be positive")
    if len(c) > max_gates:
        raise ResourceLimitExceeded(f"the circuit has {len(c)} instructions, {max_gates} are allowed")
    weigh = cost or default_cost

    def checked(name, qubits):
        value = weigh(name, qubits)
        if not (value > 0 and math.isfinite(value)):
            raise ValidationError(f"the cost of {name} must be positive and finite")
        return float(value)

    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    started = time.perf_counter()
    deadline = started + max_seconds
    out = CircuitIR(c.n_qubits, c.n_clbits, name=c.name, metadata=dict(c.metadata), global_phase=c.global_phase)
    history: list[dict[str, Any]] = []
    stops: list[str] = []
    checks: list[float | None] = []
    run: list[tuple] = []

    def flush() -> None:
        if not run:
            return
        best = list(run)
        stop = "saturated"

        def total(gates):
            return sum(checked(g[0], g[1]) for g in gates)

        # long runs are searched in overlapping windows: a small graph gets further before it reaches its limits
        for turn in range(max_rounds):
            improved = False
            at = 0
            while at < len(best) and time.perf_counter() <= deadline:
                part = best[at:at + window]
                found, stop = _saturate(part, checked, max_nodes, max_iterations, deadline, history,
                                        {"segment": len(stops), "round": turn, "at": at})
                if total(found) < total(part) - 1e-12:
                    best[at:at + window] = found
                    improved = True
                if at + window >= len(best):
                    break
                at += window // 2
            if time.perf_counter() > deadline:
                stop = "time limit"
            if not improved or stop == "time limit":
                break
        stops.append(stop)
        wires = sorted({q for g in run for q in g[1]})
        if len(wires) > 8:  # larger matrices cost more than the search itself
            checks.append(None)
        else:
            off = float(np.abs(_matrix(run, wires) - _matrix(best, wires)).max())
            if off > 1e-8:
                raise VerificationError(f"the rewritten gates differ from the source by {off:.3g}")
            checks.append(off)
        for name, qubits, params in best:
            out.append(name, qubits, params)
        run.clear()

    try:
        for i in c:
            gate = _plain(i)
            if gate is None:
                flush()
                out.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix, label=i.label if i.is_gate else None)
            else:
                run.append(gate)
        flush()
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        if not tracing:
            tracemalloc.stop()
    report = {"before": circuit_metrics(c), "after": circuit_metrics(out), "seconds": time.perf_counter() - started, "peak_bytes": max(0, peak),
              "dense_state_bytes": 16 << c.n_qubits, "growth": history, "stopped_by": stops,
              "max_difference": None if any(x is None for x in checks) else max(checks, default=0.0),
              "equivalence": "every rewrite compared as a matrix" + ("; each run of gates compared as a whole" if all(x is not None for x in checks) else "; runs on more than 8 qubits not compared as a whole")}
    return SaturationResult(out, report)
