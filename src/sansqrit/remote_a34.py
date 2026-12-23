"""One circuit on several machines that share entangled pairs.

A qubit is lent to another machine by one pair, one measurement at each end and two corrections. While it is lent, any number of gates can use
the copy, as long as they only read the qubit in the 0/1 basis (controls, phases). ``distribute`` finds the fewest pairs possible for a given
placement and this way of sharing; ``place`` looks for a good placement; ``schedule`` gives times when pairs are slow to make.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .errors import ResourceLimitExceeded, ValidationError
from .links_a34 import Link, Memory, _pair, connect, first_all_ready
from .qec_a22 import DetectorModel, UnionFindDecoder, logical_error_rate, phenomenological_model, rotated_surface
from .quantum.circuit_ir import CircuitIR, Instruction
from .quantum.simulator import apply_matrix, instruction_matrix
from .synthesis_a22 import two_qubit_circuit


# ------------------------------------------------------------------ which gates only read a qubit
@dataclass
class _Gate:
    ins: Instruction
    reads: tuple[bool, ...]  # per qubit: the gate is block diagonal in it
    parts: list["_Gate"] | None = None  # the same gate from CNOTs, for gates that change both qubits


def _gate(ins: Instruction) -> _Gate:
    k = len(ins.qubits)
    if not ins.is_gate:
        return _Gate(ins, (False,) * k)
    m = instruction_matrix(ins)
    r, c = np.nonzero(abs(m) > 1e-12)
    g = _Gate(ins, tuple(not ((r ^ c) >> (k - 1 - j) & 1).any() for j in range(k)))
    if k == 2 and not any(g.reads):
        small, _ = two_qubit_circuit(m)
        # the synthesis numbers its qubits from the least significant one
        g.parts = [_gate(Instruction(x.name, tuple(ins.qubits[1 - q] for q in x.qubits), x.params, x.clbits, ins.condition, x.matrix, x.label)) for x in small]
    return g


def _gates(circuit: CircuitIR) -> list[_Gate]:
    if not circuit.is_bound():
        raise ValidationError("give every angle a value first")
    return [_gate(x) for x in circuit if x.name != "barrier"]


def _spread(gates: list[_Gate], where: Sequence[int]) -> list[_Gate]:
    out = []
    for g in gates:
        machines = {where[q] for q in g.ins.qubits}
        if len(machines) == 1 or g.ins.name == "measure":
            out.append(g)
        elif len(g.ins.qubits) != 2:
            raise ValidationError(f"{g.ins.name} acts on {len(g.ins.qubits)} qubits of different machines; write it with one- and two-qubit gates first")
        else:
            out += g.parts or [g]
    return out


def _loans(gates: list[_Gate], where: Sequence[int]) -> tuple[set, list]:
    """The fewest loans (qubit, stretch, machine) that serve every gate between machines, and the loan used by each gate."""
    stretch = [0] * len(where)
    need: list = []
    for g in gates:
        q = g.ins.qubits
        crossing = len(q) == 2 and g.ins.is_gate and where[q[0]] != where[q[1]]
        need.append(tuple((q[j], stretch[q[j]], where[q[1 - j]]) if g.reads[j] else None for j in range(2)) if crossing else None)
        for x, reads in zip(q, g.reads):
            if not reads:
                stretch[x] += 1
    chosen = {n for pair in need if pair and None in pair for n in pair if n}
    edges = {tuple(sorted(p, key=lambda n: where[n[0]])) for p in need if p and None not in p and not chosen & set(p)}
    left, right = sorted({a for a, _ in edges}), sorted({b for _, b in edges})
    if edges:
        li, ri = {a: k for k, a in enumerate(left)}, {b: k for k, b in enumerate(right)}
        near: list[list[int]] = [[] for _ in left]
        for a, b in edges:
            near[li[a]].append(ri[b])
        rows = [k for k, x in enumerate(near) for _ in x]
        match = maximum_bipartite_matching(csr_matrix((np.ones(len(rows)), (rows, [y for x in near for y in x])), shape=(len(left), len(right))), perm_type="column")
        back = {int(b): a for a, b in enumerate(match) if b >= 0}
        # smallest cover from the largest matching (Koenig)
        seen_l, seen_r = {a for a in range(len(left)) if match[a] < 0}, set()
        stack = list(seen_l)
        while stack:
            for b in near[stack.pop()]:
                if b not in seen_r:
                    seen_r.add(b)
                    if back[b] not in seen_l:
                        seen_l.add(back[b])
                        stack.append(back[b])
        chosen |= {left[a] for a in range(len(left)) if a not in seen_l} | {right[b] for b in seen_r}
    return chosen, [next(n for n in p if n in chosen) if p else None for p in need]


@dataclass
class Split:
    """``circuit`` on data qubits (first) and helper qubits; ``machine[q]`` says where a qubit is. Only gates labelled "pair" connect machines."""

    circuit: CircuitIR
    machine: tuple[int, ...]
    data: int
    loans: list[dict[str, Any]] = field(default_factory=list)

    @property
    def pairs(self) -> int:
        return len(self.loans)

    def report(self) -> dict[str, Any]:
        helpers = self.machine[self.data:]
        return {"pairs": self.pairs, "classical_bits": 2 * self.pairs, "helpers": {m: helpers.count(m) for m in sorted(set(self.machine))}, "gates_served": sum(x["uses"] for x in self.loans), "gates": len(self.circuit)}


def distribute(circuit: CircuitIR, where: Sequence[int], *, reuse: bool = True) -> Split:
    """The circuit with qubit ``q`` on machine ``where[q]``, with the fewest loans for this placement.

    ``reuse`` keeps the number of helper qubits small, but then loans that share a helper have to follow each other. Without it ``schedule`` is free to reorder them."""
    where = tuple(int(x) for x in where)
    if len(where) != circuit.n_qubits or min(where) < 0:
        raise ValidationError("one machine number per qubit is needed")
    gates = _spread(_gates(circuit), where)
    _, serves = _loans(gates, where)
    last = {n: k for k, n in enumerate(serves) if n}
    machine, free, out, bits, loans, open_ = list(where), {}, [], circuit.n_clbits, [], {}
    used: set[int] = set()

    def helper(m):
        if reuse and free.get(m):
            q = heapq.heappop(free[m])
        else:
            q = len(machine)
            machine.append(m)
        if q in used:
            out.append(("reset", (q,), {}))
        used.add(q)
        return q
    for k, (g, n) in enumerate(zip(gates, serves)):
        x = g.ins
        qubits = x.qubits
        if n:
            if n not in open_:
                a, b = helper(where[n[0]]), helper(n[2])
                out += [("H", (a,), {"label": "pair"}), ("CNOT", (a, b), {"label": "pair"}), ("CNOT", (n[0], a), {}), ("measure", (a,), {"clbits": (bits,)}), ("X", (b,), {"condition": (bits, 1)})]
                heapq.heappush(free.setdefault(where[n[0]], []), a)
                open_[n] = b, bits + 1, len(loans)
                loans.append({"qubit": n[0], "from": where[n[0]], "to": n[2], "uses": 0})
                bits += 2
            b, bit, j = open_[n]
            loans[j]["uses"] += 1
            qubits = tuple(b if q == n[0] else q for q in qubits)
        out.append((x.name, qubits, {"params": x.params, "clbits": x.clbits, "condition": x.condition, "matrix": x.matrix if x.name == "unitary" else None, "label": x.label}))
        if n and last[n] == k:
            out += [("H", (b,), {}), ("measure", (b,), {"clbits": (bit,)}), ("Z", (n[0],), {"condition": (bit, 1)})]
            heapq.heappush(free.setdefault(n[2], []), b)
            del open_[n]
    c = CircuitIR(len(machine), bits, name=circuit.name)
    for name, qubits, kw in out:
        c.append(name, qubits, **kw)
    return Split(c, tuple(machine), circuit.n_qubits, loans)


def place(circuit: CircuitIR, room: Sequence[int], *, tries: int = 6, exact_limit: int = 20_000, seed: int = 0) -> dict[str, Any]:
    """Put the qubits on machines with ``room[m]`` places so that few pairs are needed. Small cases try every placement (``proven``)."""
    n, k = circuit.n_qubits, len(room)
    if k < 1 or min(room) < 0 or sum(room) < n:
        raise ValidationError("the machines do not have enough places")
    gates = _gates(circuit)

    def cost(where):
        return len(_loans(_spread(gates, where), where)[0])
    start = [m for m in range(k) for _ in range(room[m])][:n]
    in_order = cost(start)

    def every(q, where, left):
        if q == n:
            yield tuple(where)
            return
        for m in range(k):
            if left[m]:
                left[m] -= 1
                where.append(m)
                yield from every(q + 1, where, left)
                where.pop()
                left[m] += 1
    ways = {(0,) * k: 1}  # number of placements, by counts per machine
    for _ in range(n):
        new: dict = {}
        for c, w in ways.items():
            for m in range(k):
                if c[m] < room[m]:
                    d = (*c[:m], c[m] + 1, *c[m + 1:])
                    new[d] = new.get(d, 0) + w
        ways = new
        if len(ways) > 200_000:
            raise ResourceLimitExceeded("too many machines")
    total = sum(ways.values())
    if total <= exact_limit:
        best = min(every(0, [], list(room)), key=cost)
        return {"where": best, "pairs": cost(best), "in_order": in_order, "proven": True, "looked_at": total}
    rng, looked = np.random.default_rng(seed), 0
    best, value = tuple(start), in_order
    for t in range(tries):
        seats = [m for m in range(k) for _ in range(room[m])]
        spare = seats[n:]
        now = seats[:n]
        if t:
            seats = [seats[j] for j in rng.permutation(len(seats))]
            now, spare = seats[:n], seats[n:]
        here, better = cost(now), True
        while better:
            better = False
            for a in rng.permutation(n):
                for b in range(n + len(spare)):  # change places with another qubit or move to an empty one
                    old = now[a]
                    other = now[b] if b < n else spare[b - n]
                    if other == old:
                        continue
                    now[a] = other
                    if b < n:
                        now[b] = old
                    else:
                        spare[b - n] = old
                    looked += 1
                    c = cost(now)
                    if c < here:
                        here, better = c, True
                        continue
                    now[a] = old
                    if b < n:
                        now[b] = other
                    else:
                        spare[b - n] = other
        if here < value:
            best, value = tuple(now), here
    return {"where": best, "pairs": value, "in_order": in_order, "proven": False, "looked_at": looked}


# ------------------------------------------------------------------ running
_ERRORS = {1: ("X",), 2: ("Z",), 3: ("X", "Z")}


def run_split(split: Split, state: Any, *, pair: Any = None, seed: int | np.random.Generator = 0) -> np.ndarray:
    """One run from a state of the data qubits: random measurement results and, with ``pair``, random errors of every pair. Returns the state of the data qubits."""
    c, n = split.circuit, split.circuit.n_qubits
    if n > 20:
        raise ResourceLimitExceeded(f"{n} qubits with the helpers; at most 20 can be simulated here")
    v = np.asarray(state, complex)
    if v.shape != (1 << split.data,) or abs(np.linalg.norm(v) - 1) > 1e-9:
        raise ValidationError("a normalized state of the data qubits is needed")
    rng, chances = np.random.default_rng(seed), None if pair is None else _pair(pair)
    v, bits, index = np.concatenate([v, np.zeros((1 << n) - len(v))]), {}, np.arange(1 << n)
    for x in c:
        if x.condition and bits.get(x.condition[0], 0) != x.condition[1]:
            continue
        if x.name in ("measure", "reset"):
            for j, q in enumerate(x.qubits):
                one = (index >> q & 1).astype(bool)
                hit = rng.random() < np.sum(abs(v[one]) ** 2)
                v = np.where(one == hit, v, 0)
                v = v / np.linalg.norm(v)
                if x.name == "measure":
                    bits[x.clbits[j]] = int(hit)
                elif hit:
                    v = v[index ^ 1 << q]
            continue
        v = apply_matrix(v, n, instruction_matrix(x), x.qubits)
        if chances is not None and x.label == "pair" and x.name == "CNOT":
            for name in _ERRORS.get(int(rng.choice(4, p=chances)), ()):
                v = apply_matrix(v, n, instruction_matrix(Instruction(name, (x.qubits[1],))), (x.qubits[1],))
    # helpers are left in known states; read the data from the largest part
    m = v.reshape(-1, 1 << split.data)
    out = m[np.argmax((abs(m) ** 2).sum(axis=1))]
    if abs(np.linalg.norm(out) - 1) > 1e-7:
        raise ValidationError("a helper qubit is still entangled with the data")
    return out


def compare_split(circuit: CircuitIR, split: Split, *, pair: Any = None, runs: int = 20, seed: int = 0) -> dict[str, float]:
    """Fidelity of the split circuit with the original for random input states and measurement results.

    ``at_least`` is the chance that no pair has an error; the mean cannot be below it."""
    if any(not x.is_gate and x.name != "barrier" or x.condition for x in circuit):
        raise ValidationError("the comparison needs a circuit without measurements")
    rng, f = np.random.default_rng(seed), []
    for _ in range(runs):
        v = rng.normal(size=1 << circuit.n_qubits) + 1j * rng.normal(size=1 << circuit.n_qubits)
        v /= np.linalg.norm(v)
        want = v
        for x in circuit:
            if x.is_gate:
                want = apply_matrix(want, circuit.n_qubits, instruction_matrix(x), x.qubits)
        f.append(abs(np.vdot(want, run_split(split, v, pair=pair, seed=rng))) ** 2)
    return {"mean": float(np.mean(f)), "lowest": float(min(f)), "error": float(np.std(f) / math.sqrt(max(runs - 1, 1))), "at_least": 1.0 if pair is None else float(_pair(pair)[0] ** split.pairs), "runs": runs}


# ------------------------------------------------------------------ time
@dataclass(frozen=True)
class Times:
    """Durations of one-qubit gates, two-qubit gates, measurements and resets, and of a message between machines."""

    one: float = 1.0
    two: float = 5.0
    measure: float = 10.0
    reset: float = 10.0
    message: float = 5.0


def schedule(split: Split, link: Link | Mapping[tuple[int, int], Link], *, times: Times = Times(), buffer: int = 1, memory: Memory = Memory(), order: str = "longest", seed: int | None = None) -> dict[str, Any]:
    """Start times of all steps when every two machines make one pair after the other and keep up to ``buffer`` finished ones.

    ``order``: which waiting loan gets the next pair, the one with the longest work after it or the first in the "program". It matters only for
    loans that do not share a helper (``distribute(..., reuse=False)``), and the longest work first is a rule of thumb, not always the best.
    Without ``seed`` every pair takes its mean time; with it the time is drawn. ``fidelity_at_least`` counts only errors of pairs, from the moment they are made until a qubit is lent with them."""
    if order not in ("longest", "program") or buffer < 1:
        raise ValidationError("order is 'longest' or 'program'; at least one pair is kept")
    rng = None if seed is None else np.random.default_rng(seed)
    steps, kind = [x for x in split.circuit if x.name != "barrier"], []
    prev: list[list[tuple[int, float]]] = []
    last_q, last_b = {}, {}
    for k, x in enumerate(steps):
        a = [(last_q[q], 0.0) for q in x.qubits if q in last_q]
        if x.condition and x.condition[0] in last_b:
            j = last_b[x.condition[0]]
            far = split.machine[steps[j].qubits[0]] != split.machine[x.qubits[0]]
            a.append((j, times.message if far else 0.0))
        a += [(last_b[b], 0.0) for b in x.clbits if b in last_b]
        prev.append(a)
        kind.append("pair" if x.label == "pair" and x.name == "CNOT" else "none" if x.label == "pair" else "step")
        last_q.update(dict.fromkeys(x.qubits, k))
        last_b.update(dict.fromkeys(x.clbits, k))
    length = [0.0 if kd != "step" else {"measure": times.measure, "reset": times.reset}.get(x.name, times.one if len(x.qubits) == 1 else times.two) for x, kd in zip(steps, kind)]
    after: list[list[tuple[int, float]]] = [[] for _ in steps]
    for k, a in enumerate(prev):
        for j, d in a:
            after[j].append((k, d))
    tail = [0.0] * len(steps)
    for k in reversed(range(len(steps))):
        tail[k] = length[k] + max((d + tail[j] for j, d in after[k]), default=0.0)
    waiting, ready = [len(a) for a in prev], [k for k, a in enumerate(prev) if not a]
    start, end = [0.0] * len(steps), [0.0] * len(steps)
    made: dict = {}  # per two machines: finishing time of the next pair, and times when pairs were taken

    def between(k):
        a, b = sorted(split.machine[q] for q in steps[k].qubits)
        x = link if isinstance(link, Link) else link.get((a, b), link.get((b, a)))
        if x is None:
            raise ValidationError(f"machines {a} and {b} have no link")
        return (a, b), x

    def make(key, x):
        s = made[key]
        begin = max(s["made"][-1] if s["made"] else 0.0, s["taken"][-buffer] if len(s["taken"]) >= buffer else 0.0)
        s["made"].append(begin + x.attempt_time * (1 / x.chance if rng is None else rng.geometric(x.chance)))
    ready_at, todo = {}, {}
    for k, kd in enumerate(kind):
        if kd == "pair":
            todo.setdefault(between(k)[0], []).append(k)
    while ready:
        best = None
        for k in ready:
            t = max((end[j] + d for j, d in prev[k]), default=0.0)
            if kind[k] == "pair":
                key, x = between(k)
                if order == "program" and todo[key][0] != k:
                    continue
                s = made.setdefault(key, {"made": [], "taken": []})
                if len(s["made"]) == len(s["taken"]):
                    make(key, x)
                t = max(t, s["made"][len(s["taken"])])
            c = (t, -tail[k], k)
            if best is None or c < best:
                best = c
        t, _, k = best
        ready.remove(k)
        start[k], end[k] = t, t + length[k]
        if kind[k] == "pair":
            key, _ = between(k)
            s = made[key]
            ready_at[k] = s["made"][len(s["taken"])]
            s["taken"].append(t)
            todo[key].remove(k)
        for j, _ in after[k]:
            waiting[j] -= 1
            if not waiting[j]:
                ready.append(j)
    quality, ages = 1.0, []
    for k, t in ready_at.items():  # a pair ages from the moment it is made until the qubit is lent with it
        use = next(j for j in range(k + 1, len(steps)) if steps[k].qubits[0] in steps[j].qubits)
        ages.append(start[use] - t)
        e = memory.errors(ages[-1])
        quality *= float(connect(connect(between(k)[1].pair, e), e)[0])
    return {"time": max(end, default=0.0), "start": start, "end": end, "steps": steps, "pairs": len(ages), "mean_wait_of_pairs": float(np.mean(ages)) if ages else 0.0, "fidelity_at_least": quality,
            "without_waiting_for_pairs": max(tail, default=0.0)}


# ------------------------------------------------------------------ error correction over a seam
def _seam(code, distance: int, kind: str) -> list[list[int]]:
    """Per check that lies on both machines: its qubits on the second one. The cut runs between two columns."""
    checks = code.hx if kind == "X" else code.hz
    out = []
    for row in checks:
        q = np.flatnonzero(row)
        far = [int(x) for x in q if x % distance >= (distance + 1) // 2]
        out.append(far if 0 < len(far) < len(q) else [])
    return out


def seam_model(distance: int, rounds: int, data_error: float, read_error: float, pair: Any, *, errors: str = "X") -> DetectorModel:
    """A rotated surface code on two machines. Every check across the cut uses one pair per round for its helper qubit.

    A bit error of the pair puts the check's own Pauli on its qubits of the second machine, a phase error flips the result of the check.
    ``errors`` are the data errors that are followed ("X" or "Z"). The cut lies along a logical Z: a wrong pair counts as two of its errors, so Z suffers more."""
    if errors not in ("X", "Z"):
        raise ValidationError("errors are 'X' or 'Z'")
    p, code = _pair(pair), rotated_surface(distance)
    base = phenomenological_model(code, rounds, data_error, read_error, errors=errors)
    checks, logical, other = (code.hz, code.lz, "X") if errors == "X" else (code.hx, code.lx, "Z")
    m, faults = len(checks), list(base.faults)
    for t in range(rounds):
        for i, far in enumerate(_seam(code, distance, "Z" if errors == "X" else "X")):
            if far:
                faults.append((float(p[2] + p[3]), (((i + t * m, i + (t + 1) * m), ()),)))
        for far in _seam(code, distance, other):
            if far:
                hit, flips = checks[:, far].sum(axis=1) % 2, logical[:, far].sum(axis=1) % 2
                faults.append((float(p[1] + p[3]), ((tuple((np.flatnonzero(hit) + t * m).tolist()), tuple(np.flatnonzero(flips).tolist())),)))
    return DetectorModel(base.detectors, base.observables, faults, base.coordinates)


def seam_study(distances: Sequence[int] = (3, 5), fidelities: Sequence[float] = (1.0, 0.95, 0.8), *, data_error: float = 0.01, read_error: float = 0.01, link: Link = Link(0.5), round_time: float = 10.0, shots: int = 2000, seed: int = 0) -> list[dict[str, Any]]:
    """Logical error of the split code against the same code on one machine (fidelity 1), with pairs and time per round."""
    out = []
    for d in distances:
        code = rotated_surface(d)
        seam = sum(bool(x) for kind in "XZ" for x in _seam(code, d, kind))
        wait = first_all_ready([link] * seam)
        for f in fidelities:
            row: dict[str, Any] = {"distance": d, "pair_fidelity": f, "pairs_per_round": seam, "round_time": max(round_time, wait), "round_time_one_machine": round_time}
            for kind in "XZ":
                model = seam_model(d, d, data_error, read_error, [f, *[(1 - f) / 3] * 3], errors=kind)
                r = logical_error_rate(model, UnionFindDecoder(model), shots=shots, seed=seed)
                row[kind] = {k: r[k] for k in ("logical_error_rate", "interval95", "median_latency_seconds")}
            out.append(row)
    return out


__all__ = ["Split", "distribute", "place", "run_split", "compare_split", "Times", "schedule", "seam_model", "seam_study"]
