"""Reversible circuits from Boolean logic: uncomputation, ancilla recycling and pebbling.

    f = Logic(3); a, b, c = f.inputs
    f.output(f.xor(f.and_(a, b), c))
    plan = compile_logic(f, max_ancillas=1)

Every intermediate value lives on an ancilla while a "pebble" lies on it. A step computes or uncomputes one value and needs the
values it is made from. All ancillas return to zero, so they can be used again, also inside the same program.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

MAX_SEARCH_NODES = 18


class Logic:
    """A Boolean network of XOR, AND and NOT. Values are integers; equal expressions are stored once."""

    def __init__(self, n_inputs: int):
        if type(n_inputs) is not int or not 1 <= n_inputs <= 256:
            raise ValidationError("between 1 and 256 inputs")
        self.n_inputs, self.inputs = n_inputs, tuple(range(n_inputs))
        self.nodes: list[tuple[str, tuple[int, ...]]] = []
        self.outputs: list[int] = []
        self._known: dict[tuple, int] = {}

    def _node(self, kind: str, args) -> int:
        if any(type(a) is not int or not 0 <= a < self.n_inputs + len(self.nodes) for a in args):
            raise ValidationError("unknown value")
        args = tuple(sorted(args))
        if len(set(args)) != len(args):
            raise ValidationError("the operands must differ")
        if (kind, args) not in self._known:
            self._known[kind, args] = self.n_inputs + len(self.nodes)
            self.nodes.append((kind, args))
        return self._known[kind, args]

    def and_(self, a: int, b: int) -> int:
        return self._node("and", (a, b))

    def xor(self, *args: int) -> int:
        if len(args) < 2:
            raise ValidationError("xor needs at least two operands")
        return self._node("xor", args)

    def not_(self, a: int) -> int:
        return self._node("not", (a,))

    def or_(self, a: int, b: int) -> int:
        return self.not_(self.and_(self.not_(a), self.not_(b)))

    def output(self, value: int) -> None:
        if type(value) is not int or not 0 <= value < self.n_inputs + len(self.nodes):
            raise ValidationError("unknown value")
        self.outputs.append(value)

    def evaluate(self, columns: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Outputs for arrays of input bits, without any circuit."""
        v = [np.asarray(c, dtype=bool) for c in columns]
        for kind, args in self.nodes:
            v.append(v[args[0]] & v[args[1]] if kind == "and" else ~v[args[0]] if kind == "not" else np.logical_xor.reduce([v[a] for a in args]))
        return [v[o] for o in self.outputs]


@dataclass(frozen=True)
class ReversiblePlan:
    """``circuit`` maps inputs to themselves and XORs the outputs onto ``output_wires``; all other wires start and end at zero."""

    logic: Logic
    circuit: CircuitIR
    output_wires: tuple[int, ...]
    ancilla_wires: tuple[int, ...]
    steps: tuple[tuple[str, int], ...]
    report: dict[str, Any]

    def verify(self, *, samples: int = 4096, seed: int = 0) -> dict[str, Any]:
        """Run the gates on bits: all inputs and both output values if there are at most 14 of them, otherwise random ones."""
        n, m = self.logic.n_inputs, len(self.output_wires)
        exhaustive = n + m <= 14
        if exhaustive:
            bits = [(np.arange(1 << (n + m)) >> k & 1).astype(bool) for k in range(n + m)]
        else:
            bits = list(np.random.default_rng(seed).integers(0, 2, (n + m, samples)).astype(bool))
        wires = [np.zeros(len(bits[0]), dtype=bool) for _ in range(self.circuit.n_qubits)]
        for q in range(n):
            wires[q] = bits[q].copy()
        for k, w in enumerate(self.output_wires):
            wires[w] = bits[n + k].copy()
        for i in self.circuit:
            *controls, target = i.qubits
            if i.name not in {"X", "CNOT", "Toffoli"}:
                raise ValidationError("only X, CNOT and Toffoli gates are expected")
            wires[target] ^= np.logical_and.reduce([wires[c] for c in controls]) if controls else True
        want = self.logic.evaluate(bits[:n])
        good = all(np.array_equal(wires[q], bits[q]) for q in range(n)) and all(np.array_equal(wires[w], bits[n + k] ^ want[k]) for k, w in enumerate(self.output_wires)) \
            and not any(wires[w].any() for w in self.ancilla_wires)
        return {"correct": bool(good), "exhaustive": exhaustive, "cases": len(bits[0])}


def _children(f: Logic, k: int) -> list[int]:
    return [a - f.n_inputs for a in f.nodes[k][1] if a >= f.n_inputs]


def _bennett(f: Logic, used: set[int], goal: list[int]) -> list[tuple[str, int]]:
    order = sorted(used)
    return [("compute", k) for k in order] + [("copy", o) for o in range(len(f.outputs))] + [("uncompute", k) for k in reversed(order)]


def _eager(f: Logic, used: set[int], goal: list[int]) -> list[tuple[str, int]]:
    """Each output in turn, clearing the values below a node as soon as the node is known."""
    steps: list[tuple[str, int]] = []
    live: set[int] = set()

    def toggle(k: int, how: str) -> None:
        made = []
        for c in _children(f, k):
            if c not in live:
                toggle(c, "compute"); made.append(c)
        steps.append((how, k))
        live.add(k) if how == "compute" else live.discard(k)
        for c in reversed(made):
            toggle(c, "uncompute")
        if len(steps) > 200_000:
            raise ResourceLimitExceeded("this order would need more than 200,000 steps; allow more ancillas")
    for o, value in enumerate(f.outputs):
        k = value - f.n_inputs
        if k >= 0:
            toggle(k, "compute")
        steps.append(("copy", o))
        if k >= 0:
            toggle(k, "uncompute")
    return steps


def _search(f: Logic, used: set[int], goal: list[int], limit: int) -> list[tuple[str, int]] | None:
    """Fewest steps with at most ``limit`` values stored at a time (breadth-first search over all sets of stored values)."""
    order = sorted(used)
    if len(order) + len(goal) > MAX_SEARCH_NODES:
        raise ResourceLimitExceeded(f"the exact search handles at most {MAX_SEARCH_NODES} values and outputs together")
    at = {k: j for j, k in enumerate(order)}
    need = [sum(1 << at[c] for c in set(_children(f, k))) for k in order]
    n = len(order)
    copies = [(1 << at[f.outputs[o] - f.n_inputs] if f.outputs[o] >= f.n_inputs else 0, 1 << (n + o)) for o in goal]
    end = sum(b for _, b in copies)
    before = {0: None}
    queue = deque([0])
    values = (1 << n) - 1
    while queue:
        s = queue.popleft()
        if s == end:
            steps = []
            while before[s] is not None:
                p, move = before[s]
                steps.append(move); s = p
            return steps[::-1]
        room = (s & values).bit_count() < limit
        for j in range(n):
            bit = 1 << j
            if s & need[j] == need[j] and (s & bit or room) and s ^ bit not in before:
                before[s ^ bit] = (s, ("uncompute" if s & bit else "compute", order[j]))
                queue.append(s ^ bit)
        for o, (source, bit) in zip(goal, copies):
            if not s & bit and s & source == source and s | bit not in before:
                before[s | bit] = (s, ("copy", o))
                queue.append(s | bit)
    return None


def compile_logic(logic: Logic, *, strategy: str = "auto", max_ancillas: int | None = None) -> ReversiblePlan:
    """Reversible circuit for a network.

    ``bennett`` stores every value, ``eager`` clears values early and repeats work, ``pebble`` finds the fewest steps within
    ``max_ancillas`` by exact search. ``auto`` takes the smallest circuit among those that fit.
    """
    start = time.perf_counter()
    f = logic
    if not f.outputs:
        raise ValidationError("the network has no output")
    if strategy not in {"auto", "bennett", "eager", "pebble"} or max_ancillas is not None and (type(max_ancillas) is not int or max_ancillas < 0):
        raise ValidationError("strategy must be auto, bennett, eager or pebble, and max_ancillas a non-negative integer")
    used, todo = set(), [o - f.n_inputs for o in f.outputs if o >= f.n_inputs]
    while todo:
        k = todo.pop()
        if k not in used:
            used.add(k); todo += _children(f, k)
    goal = list(range(len(f.outputs)))
    limit = len(used) if max_ancillas is None else max_ancillas
    options: dict[str, list] = {}
    for name in ("bennett", "eager", "pebble") if strategy == "auto" else (strategy,):
        try:
            steps = _search(f, used, goal, limit) if name == "pebble" else (_bennett if name == "bennett" else _eager)(f, used, goal)
        except ResourceLimitExceeded:
            if strategy != "auto":
                raise
            continue
        if steps is not None and _peak(steps) <= limit:
            options[name] = steps
    if not options:
        raise ResourceLimitExceeded(f"no order found that stores at most {limit} values at a time")
    built = {name: _emit(f, steps) for name, steps in options.items()}
    rank = lambda name: (_t_like(built[name][0]), len(built[name][0]), built[name][0].n_qubits)
    best = min(built, key=rank)
    circuit, outputs, ancillas = built[best]
    ops = circuit.count_ops()
    return ReversiblePlan(f, circuit, outputs, ancillas, tuple(options[best]), {
        "strategy": best, "ancillas": len(ancillas), "stored_values": len(used), "toffoli": ops.get("Toffoli", 0), "cnot": ops.get("CNOT", 0), "x": ops.get("X", 0), "gates": len(circuit), "depth": circuit.depth(),
        "compared": {name: {"ancillas": len(b[2]), "toffoli": _t_like(b[0]), "gates": len(b[0]), "depth": b[0].depth()} for name, b in built.items()}, "seconds": time.perf_counter() - start})


def _peak(steps) -> int:
    live = peak = 0
    for how, _ in steps:
        live += {"compute": 1, "uncompute": -1, "copy": 0}[how]
        peak = max(peak, live)
    return peak


def _t_like(c: CircuitIR) -> int:
    return c.count_ops().get("Toffoli", 0)


def _emit(f: Logic, steps):
    """Give each stored value a free ancilla and return it afterwards."""
    n, m, width = f.n_inputs, len(f.outputs), _peak(steps)
    c = CircuitIR(n + m + width)
    free, wire = list(range(n + m + width - 1, n + m - 1, -1)), {}
    place = lambda a: a if a < n else wire[a - n]
    for how, k in steps:
        if how == "copy":
            c.cx(place(f.outputs[k]), n + k)
            continue
        if how == "compute":
            wire[k] = free.pop()
        kind, args = f.nodes[k]
        q = [place(a) for a in args]
        if kind == "and":
            c.ccx(q[0], q[1], wire[k])
        else:
            for x in q:
                c.cx(x, wire[k])
            if kind == "not":
                c.x(wire[k])
        if how == "uncompute":
            free.append(wire.pop(k))
    return c, tuple(range(n, n + m)), tuple(range(n + m, n + m + width))


__all__ = ["Logic", "ReversiblePlan", "compile_logic"]
