"""Circuits as blocks and as steps between basis states: the structure is prepared once and used for all angles.

    run = Blocks()                        # keeps prepared blocks between circuits
    run.state(circuit)                    # same numbers as circuit.statevector()
    run.state(circuit_with_other_angles)  # nothing is prepared again

    t = Transitions.of(circuit)           # which basis states lead to which
    t.state(angles)                       # amplitudes for these angles, for many rows at once
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .cache_a31 import WorkCache
from .errors import ResourceLimitExceeded, ValidationError
from .exactforms_a35 import AngleMatrix
from .quantum.circuit_ir import CircuitIR
from .quantum.parameters import Parameter

VERSION = "sansqrit.blocks/1"  # part of every key: a new way of preparing never meets old results
_TURNS = ("Rx", "Ry", "Rz", "Phase", "RXX", "RYY", "RZZ")


def _gates(circuit: CircuitIR) -> list:
    out = [x for x in circuit if x.name != "barrier"]
    if circuit.parameters or any(x.condition is not None or x.name in ("measure", "reset") for x in out):
        raise ValidationError("gates with numbers as angles are needed; no measurements")
    return out


@dataclass(frozen=True)
class Plan:
    """Which gates form a block: qubits of each block (first is the most significant bit), its structure and the places of its angles in the list of all angles."""

    n: int
    blocks: tuple[tuple[tuple[int, ...], str, tuple[int, ...]], ...]
    angles: int


class Blocks:
    """Joins neighbouring gates to blocks of up to ``width`` qubits with up to ``turns`` angles and keeps the blocks as functions of their angles.

    Two caches: plans by the structure of the whole circuit, and blocks by their own structure, wherever they are in a circuit. Which blocks are kept is
    decided by the rules of :class:`~sansqrit.cache_a31.WorkCache` (``policy``, ``max_bytes``). Keys contain the version of this method and the number type."""

    def __init__(self, *, width: int = 3, turns: int = 4, dtype: Any = np.complex128, max_bytes: int = 32 << 20, policy: str = "value"):
        if not 1 <= width <= 5 or not 0 <= turns <= 8 or np.dtype(dtype) not in (np.complex64, np.complex128):
            raise ValidationError("blocks of 1 to 5 qubits with 0 to 8 angles in complex64 or complex128")
        self.width, self.turns, self.dtype = width, turns, np.dtype(dtype)
        self.kept, self.plans = WorkCache(max_bytes=max_bytes, policy=policy), WorkCache(max_entries=256, max_bytes=8 << 20, policy="none" if policy == "none" else "recent")
        self.prepared = 0

    # -- preparation
    def _shape(self, gates: list) -> str:
        rows = [(x.name, x.qubits, None if x.name in _TURNS else [float(p) for p in x.params]) for x in gates]
        return hashlib.sha256(json.dumps([VERSION, self.dtype.str, self.width, self.turns, rows]).encode()).hexdigest()

    def plan(self, circuit: CircuitIR) -> Plan:
        gates = _gates(circuit)
        return self.plans.get((circuit.n_qubits, self._shape(gates)), lambda: self._plan(circuit.n_qubits, gates))

    def _plan(self, n: int, gates: list) -> Plan:
        open_: list[dict[str, Any]] = []
        last = [-1] * n  # the last block that touches a qubit
        slot = 0
        for x in gates:
            own = (slot,) if x.name in _TURNS else ()
            slot += len(own)
            k = max(last[q] for q in x.qubits)
            # block k is the last one that touches the qubits, so the gate commutes with everything after it
            home = k if k >= 0 and len(open_[k]["qubits"] | set(x.qubits)) <= max(self.width, len(x.qubits)) and len(open_[k]["angles"]) + len(own) <= max(self.turns, 1) else -1
            if home < 0:
                home = len(open_)
                open_.append({"qubits": set(), "gates": [], "angles": []})
            b = open_[home]
            b["qubits"] |= set(x.qubits)
            b["gates"].append(x)
            b["angles"] += own
            for q in x.qubits:
                last[q] = home
        out = []
        for b in open_:
            order = sorted(b["qubits"])
            at = {q: k for k, q in enumerate(order)}
            rows = [[x.name, [at[q] for q in x.qubits], None if x.name in _TURNS else [float(p) for p in x.params]] for x in b["gates"]]
            out.append((tuple(reversed(order)), json.dumps([VERSION, self.dtype.str, len(order), rows]), tuple(b["angles"])))
        return Plan(n, tuple(out), slot)

    def _block(self, structure: str) -> tuple[np.ndarray, np.ndarray]:
        """Rows of halves of angles and one matrix per row: block = sum of exp(i rows.angles) matrix."""
        def make():
            self.prepared += 1
            _, _, k, rows = json.loads(structure)
            c, names = CircuitIR(k), 0
            for name, qubits, params in rows:
                if params is None:
                    params, names = [Parameter(f"a{names:03d}")], names + 1
                c.append(name, qubits, params)
            m = AngleMatrix.of(c)
            order = [m.names.index(f"a{j:03d}") for j in range(names)]
            keys = sorted(m.terms)
            return np.array([[key[j] / 2 for j in order] for key in keys]).reshape(len(keys), names), np.stack([m.terms[key] for key in keys]).astype(self.dtype)
        return self.kept.get(structure, make)

    # -- use
    def matrices(self, circuit: CircuitIR) -> list[tuple[tuple[int, ...], np.ndarray]]:
        """The blocks of a circuit as numbers. Equal structures are evaluated together."""
        plan = self.plan(circuit)
        angles = np.array([float(x.params[0]) for x in circuit if x.name in _TURNS])
        groups: dict[str, list[int]] = {}
        for k, (_, structure, _) in enumerate(plan.blocks):
            groups.setdefault(structure, []).append(k)
        out: list[Any] = [None] * len(plan.blocks)
        for structure, members in groups.items():
            rows, terms = self._block(structure)
            values = np.array([angles[list(plan.blocks[k][2])] for k in members]).reshape(len(members), rows.shape[1])
            waves = np.exp(1j * values @ rows.T).astype(self.dtype)
            for k, m in zip(members, np.tensordot(waves, terms, axes=1)):
                out[k] = (plan.blocks[k][0], m)
        return out

    def state(self, circuit: CircuitIR) -> np.ndarray:
        n = circuit.n_qubits
        if n > 26:
            raise ResourceLimitExceeded("more than 26 qubits do not fit in memory")
        v = np.zeros((2,) * n, self.dtype)
        v[(0,) * n] = np.exp(1j * circuit.global_phase)
        for qubits, m in self.matrices(circuit):
            k, axes = len(qubits), [n - 1 - q for q in qubits]
            v = np.moveaxis(np.tensordot(m.reshape((2,) * 2 * k), v, axes=(range(k, 2 * k), axes)), range(k), axes)
        return v.reshape(-1)


def block_study(circuits: Sequence[CircuitIR], *, max_bytes: int = 32 << 20, repeats: int = 3) -> dict[str, dict[str, float]]:
    """The same circuits one after the other with each rule for keeping blocks, and gate by gate. First pass with empty caches, second with filled ones; all states are compared."""
    from .quantum.simulator import apply_matrix, instruction_matrix

    def plain(c):
        v = np.zeros(1 << c.n_qubits, complex)
        v[0] = np.exp(1j * c.global_phase)
        for x in _gates(c):
            v = apply_matrix(v, c.n_qubits, instruction_matrix(x), x.qubits)
        return v
    want = [plain(c) for c in circuits]
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        for c in circuits:
            plain(c)
        best = min(best, time.perf_counter() - t)
    out: dict[str, dict[str, float]] = {"gate by gate": {"cold_seconds": best, "warm_seconds": best, "largest_difference": 0.0, "prepared": 0, "bytes": 0}}
    for policy in ("value", "recent", "none"):
        cold = warm = float("inf")
        for _ in range(repeats):
            run = Blocks(policy=policy, max_bytes=max_bytes)
            t = time.perf_counter()
            got = [run.state(c) for c in circuits]
            cold = min(cold, time.perf_counter() - t)
            prepared = run.prepared
            t = time.perf_counter()
            for c in circuits:
                run.state(c)
            warm = min(warm, time.perf_counter() - t)
        out[policy] = {"cold_seconds": cold, "warm_seconds": warm, "largest_difference": max(float(abs(a - b).max()) for a, b in zip(got, want)), "prepared": prepared, "prepared_again": run.prepared - prepared, "bytes": run.kept.bytes}
    return out


# ------------------------------------------------------------------ steps between basis states
class Transitions:
    """A circuit as a graph: a node is a basis state after a gate, an edge an entry of a gate. Only states that can be reached from ``start`` are there.

    Entries are kept as "row and column of gate k", not as numbers, so one graph serves all angles. Steps with the same pattern on the same set of states exist once."""

    def __init__(self, n: int, gates: list, start: int, states: list[np.ndarray], steps: list[tuple], shared: int):
        self.n, self._gates, self.start, self.states, self._steps, self.shared = n, gates, start, states, steps, shared
        self.angles = sum(x.name in _TURNS for x in gates)

    @classmethod
    def of(cls, circuit: CircuitIR, *, start: int = 0, max_states: int = 1 << 18) -> "Transitions":
        from .quantum.simulator import instruction_matrix
        n, gates = circuit.n_qubits, _gates(circuit)
        if n > 62 or not 0 <= start < 1 << n:
            raise ValidationError("up to 62 qubits and a start among the basis states")
        now, states, steps, known, shared = np.array([start], np.int64), [np.array([start], np.int64)], [], {}, 0
        for x in gates:
            if x.name in _TURNS:  # which entries can be different from zero for some angle
                probe = CircuitIR(n)
                probe.append(x.name, x.qubits, [1.2345])
                m = instruction_matrix(probe.instructions[0])
            else:
                m = instruction_matrix(x)
            pattern = abs(m) > 1e-15
            key = (pattern.tobytes(), x.qubits, hashlib.sha256(now.tobytes()).digest())
            if key in known:
                step, new = known[key]
                shared += 1
            else:
                k = len(x.qubits)
                column = sum((now >> q & 1) << (k - 1 - i) for i, q in enumerate(x.qubits))
                rest = now & ~np.int64(sum(1 << q for q in x.qubits))
                source, target, entry = [], [], []
                for r in range(1 << k):
                    at = np.flatnonzero(pattern[r, column])
                    put = sum(((r >> (k - 1 - i)) & 1) << q for i, q in enumerate(x.qubits))
                    source.append(at)
                    target.append(rest[at] | put)
                    entry.append((r << k) + column[at])
                source, target, entry = (np.concatenate(a) for a in (source, target, entry))
                new, where = np.unique(target, return_inverse=True)
                if len(new) > max_states:
                    raise ResourceLimitExceeded(f"more than {max_states} basis states are reached")
                step = (source.astype(np.int32), where.reshape(-1).astype(np.int32), entry.astype(np.int32), len(new))
                known[key] = step, new
            steps.append(step)
            states.append(new)
            now = new
        return cls(n, gates, start, states, steps, shared)

    @property
    def report(self) -> dict[str, Any]:
        """Size: states after each gate, all edges, and bytes of the steps that are really stored."""
        distinct = {id(s): s for s in self._steps}.values()
        return {"states": [len(s) for s in self.states], "edges": sum(len(s[0]) for s in self._steps), "stored_edges": sum(len(s[0]) for s in distinct), "shared_steps": self.shared, "bytes": sum(a.nbytes for s in distinct for a in s[:3])}

    def state(self, angles: Any = None) -> np.ndarray:
        """Amplitudes of ``states[-1]`` for one row of angles or for many rows (one row of amplitudes each). Without angles those of the circuit are used."""
        from .quantum.simulator import instruction_matrix
        if angles is None:
            angles = [float(x.params[0]) for x in self._gates if x.name in _TURNS]
        rows = np.atleast_2d(np.asarray(angles, float))
        if rows.shape[1] != self.angles:
            raise ValidationError(f"{self.angles} angles are needed")
        v, k = np.ones((len(rows), 1), complex), 0
        for x, (source, target, entry, size) in zip(self._gates, self._steps):
            if x.name in _TURNS:
                c = CircuitIR(self.n)
                for a in rows[:, k]:
                    c.append(x.name, x.qubits, [float(a)])
                m = np.stack([instruction_matrix(i) for i in c]).reshape(len(rows), -1)
                k += 1
            else:
                m = instruction_matrix(x).reshape(1, -1)
            part = v[:, source] * m[:, entry]
            new = np.zeros((len(rows), size), complex)
            for j in range(len(rows)):
                new[j] = np.bincount(target, part[j].real, size) + 1j * np.bincount(target, part[j].imag, size)
            v = new
        return v[0] if np.ndim(angles) == 1 else v

    def ways(self, state: int) -> int:
        """How many paths lead from the start to this basis state."""
        at = np.searchsorted(self.states[-1], state)
        if at == len(self.states[-1]) or self.states[-1][at] != state:
            return 0
        count = [1]
        for source, target, _, size in self._steps:
            new = [0] * size
            for s, t in zip(source.tolist(), target.tolist()):
                new[t] += count[s]
            count = new
        return count[at]


__all__ = ["VERSION", "Plan", "Blocks", "block_study", "Transitions"]
