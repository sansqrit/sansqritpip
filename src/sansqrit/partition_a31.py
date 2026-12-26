"""Circuits cut into groups of qubits (Schrödinger–Feynman): each group is a small vector, gates between groups become sums.

    p = plan_partition(circuit, max_group=16)       # groups, terms, bytes, before anything is calculated
    amplitudes(circuit, [0, 5, 77], plan=p).values
    mean(circuit, {0: "Z", 30: "X"}, plan=p).value

A gate between two groups is written as a sum of r products (r is at most 4 for two qubits). Every group keeps one index for each such
gate that touches it, so a group is calculated once for all terms that look the same from there. If the memory limit needs it, some of
these indices are not kept but gone through one value after the other; their number of values is ``slices``. Results are exact.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError


@dataclass(frozen=True)
class Cut:
    """One gate between groups: which instruction, its groups, and the number of terms of the sum."""

    instruction: int
    groups: tuple[int, ...]
    terms: int


@dataclass(frozen=True)
class PartitionPlan:
    groups: tuple[tuple[int, ...], ...]
    cuts: tuple[Cut, ...]
    sliced: tuple[int, ...]
    group_bytes: tuple[int, ...]
    joined_bytes: int
    max_bytes: int
    circuit_digest: str

    @property
    def slices(self) -> int:
        return math.prod(self.cuts[k].terms for k in self.sliced)

    @property
    def terms(self) -> int:
        """Number of products in the full sum, which a calculation term by term would have to add."""
        return math.prod(c.terms for c in self.cuts)


@dataclass(frozen=True)
class PartitionResult:
    values: Any
    plan: PartitionPlan
    seconds: float
    transferred_bytes: int
    updated_amplitudes: int

    @property
    def value(self) -> Any:
        return self.values


def _split_gate(m: np.ndarray, sizes: Sequence[int]) -> list[np.ndarray]:
    """Tensors T_g[bond..., row, column], one per group, whose sum over all bonds is the gate. Bits are ordered by group."""
    out, rest, left = [], m.reshape(1, *m.shape), 1
    for k in sizes[:-1]:
        d = 1 << k
        o = rest.shape[1] // d
        t = rest.reshape(left, d, o, d, o).transpose(0, 1, 3, 2, 4).reshape(left * d * d, o * o)
        u, s, v = np.linalg.svd(t, full_matrices=False)
        r = max(1, int(np.count_nonzero(s > s[0] * 1e-13)))
        out.append((u[:, :r] * np.sqrt(s[:r])).reshape(left, d, d, r))
        rest = (np.sqrt(s[:r])[:, None] * v[:r]).reshape(r, o, o)
        left = r
    out.append(rest.reshape(left, *rest.shape[1:], 1))
    return out


def _sorted_gate(m: np.ndarray, qubits: Sequence[int], home: Mapping[int, int]) -> tuple[np.ndarray, list[tuple[int, list[int]]]]:
    """The gate with its qubits ordered by group, and for each group the qubits in it, highest bit first."""
    groups = sorted({home[q] for q in qubits})
    order = [q for g in groups for q in qubits if home[q] == g]
    k = len(qubits)
    axes = [list(qubits).index(q) for q in order]
    t = m.reshape((2,) * 2 * k).transpose(axes + [k + a for a in axes]).reshape(1 << k, 1 << k)
    return t, [(g, [q for q in order if home[q] == g]) for g in groups]


def _static(circuit: Any):
    from .interop import as_ir
    c = as_ir(circuit)
    if not c.is_bound() or any(not i.is_gate and i.name != "barrier" or i.condition is not None for i in c):
        raise ValidationError("a circuit of gates with numbers for all angles is needed")
    return c


def _ranks(c: Any, home: Mapping[int, int]) -> list[tuple[int, tuple[int, ...], list[np.ndarray], list[list[int]]]]:
    from .quantum.simulator import instruction_matrix
    out = []
    for k, i in enumerate(c.instructions):
        if i.is_gate and len({home[q] for q in i.qubits}) > 1:
            m, places = _sorted_gate(np.asarray(instruction_matrix(i), complex), i.qubits, home)
            out.append((k, tuple(g for g, _ in places), _split_gate(m, [len(q) for _, q in places]), [q for _, q in places]))
    return out


def _choose_groups(c: Any, max_group: int, seed: int) -> list[list[int]]:
    """Few and light gates between the groups: grow from heavy connections, then exchange single qubits while that helps."""
    n = c.n_qubits
    weight = np.zeros((n, n))
    for i in c:
        if i.is_gate:
            for a in i.qubits:
                for b in i.qubits:
                    if a != b:
                        weight[a, b] += 2 if i.name == "SWAP" else 1
    count = -(-n // max_group)
    rng, best = np.random.default_rng(seed), None
    for attempt in range(8):
        home = np.full(n, -1)
        if attempt == 0:
            home = np.arange(n) // max_group
        else:
            for g in range(count):
                free = np.flatnonzero(home < 0)
                if not len(free):
                    break
                size = min(max_group, -(-len(free) // (count - g)))
                home[rng.choice(free)] = g
                while (home == g).sum() < size:
                    free = np.flatnonzero(home < 0)
                    pull = weight[free][:, home == g].sum(1) - 1e-3 * weight[free][:, home < 0].sum(1)
                    home[free[int(np.argmax(pull + 1e-9 * rng.random(len(free))))]] = g
        for _ in range(4 * n):
            pull = np.stack([weight[:, home == g].sum(1) for g in range(count)], 1)
            own = pull[np.arange(n), home]
            gain = pull[:, home] + pull[:, home].T - own[:, None] - own[None] - 2 * weight  # exchange of two qubits
            gain[home[:, None] == home[None]] = -1
            a, b = np.unravel_index(int(np.argmax(gain)), gain.shape)
            if gain[a, b] <= 1e-12:
                break
            home[a], home[b] = home[b], home[a]
        cost = weight[home[:, None] != home[None]].sum()
        if best is None or cost < best[0]:
            best = (cost, home.copy())
    return [np.flatnonzero(best[1] == g).tolist() for g in range(count) if (best[1] == g).any()]


def plan_partition(circuit: Any, groups: Sequence[Sequence[int]] | None = None, *, max_group: int = 20, max_bytes: int = 1 << 30, max_slices: int = 1 << 16, outputs: int = 1, observable: bool = False, seed: int = 0) -> PartitionPlan:
    """Groups can be given; otherwise they are searched. The plan is refused if it does not fit into ``max_bytes`` with ``max_slices``."""
    from .compiler_a10 import digest
    c = _static(circuit)
    if any(type(x) is not int or x < 1 for x in (max_group, max_bytes, max_slices, outputs)):
        raise ValidationError("limits are positive integers")
    if groups is None:
        groups = _choose_groups(c, max_group, seed)
    groups = tuple(tuple(sorted(g)) for g in groups)
    if sorted(q for g in groups for q in g) != list(range(c.n_qubits)) or not all(groups):
        raise ValidationError("the groups must contain every qubit once")
    if max(map(len, groups)) > 28:
        raise ResourceLimitExceeded("a group may have at most 28 qubits")
    home = {q: k for k, g in enumerate(groups) for q in g}
    cuts = []
    for k, touched, parts, _ in _ranks(c, home):
        bonds = [p.shape[3] for p in parts[:-1]]
        cuts.append(Cut(k, touched, math.prod(bonds)))
    sliced: list[int] = []

    def size(g: int, gone: Sequence[int]) -> int:  # one vector for each combination of the kept indices
        kept = math.prod(x.terms for j, x in enumerate(cuts) if g in x.groups and j not in gone)
        return 48 * (kept << len(groups[g])) + (16 * kept * kept if observable else 16 * kept * outputs)
    while True:
        need = [size(g, sliced) for g in range(len(groups))]
        joined = _joined_size([tuple(j for j, x in enumerate(cuts) if g in x.groups and j not in sliced) for g in range(len(groups))], [x.terms for x in cuts], outputs, observable)
        if max(need) + joined <= max_bytes:
            break
        g = int(np.argmax(need))
        rest = [j for j, x in enumerate(cuts) if j not in sliced and (g in x.groups or max(need) <= max_bytes // 2) and x.terms > 1]
        if not rest:
            raise ResourceLimitExceeded(f"a group needs {max(need):,} bytes, {max_bytes:,} are allowed; use smaller groups")
        sliced.append(max(rest, key=lambda j: cuts[j].terms))
        if math.prod(cuts[j].terms for j in sliced) > max_slices:
            raise ResourceLimitExceeded(f"more than {max_slices} slices would be needed; the groups are connected by {len(cuts)} gates")
    return PartitionPlan(groups, tuple(cuts), tuple(sorted(sliced)), tuple(need), joined, max_bytes, digest(c))


def _joined_size(index_sets: list[tuple[int, ...]], terms: Sequence[int], outputs: int, twice: bool) -> int:
    power = 2 if twice else 1
    sets, worst = [frozenset(x) for x in index_sets], 0
    for a, b in _order(sets, terms):
        kept = (sets[a] ^ sets[b]) | frozenset(j for j in sets[a] & sets[b] if any(j in s for k, s in enumerate(sets) if k not in (a, b)))
        worst = max(worst, 16 * outputs * math.prod(terms[j] ** power for j in kept))
        sets[a], sets[b] = kept, frozenset()
    return worst


def _order(sets: Sequence[frozenset], terms: Sequence[int]) -> list[tuple[int, int]]:
    """Pairs to join, the smallest result first."""
    sets, live, out = list(sets), list(range(len(sets))), []
    while len(live) > 1:
        def result(a, b):
            others = [sets[k] for k in live if k not in (a, b)]
            kept = [j for j in sets[a] | sets[b] if (j in sets[a]) != (j in sets[b]) or any(j in s for s in others)]
            return math.prod(terms[j] for j in kept), kept
        a, b = min(((a, b) for x, a in enumerate(live) for b in live[x + 1:]), key=lambda p: (result(*p)[0], p))
        sets[a] = frozenset(result(a, b)[1])
        live.remove(b)
        out.append((a, b))
    return out


class _Groups:
    """Vectors of all groups for one choice of the sliced indices."""

    def __init__(self, c: Any, plan: PartitionPlan):
        from .quantum.simulator import instruction_matrix
        self.c, self.plan = c, plan
        self.home = {q: k for k, g in enumerate(plan.groups) for q in g}
        self.place = {q: j for g in plan.groups for j, q in enumerate(g)}
        self.crossing = {k: (touched, parts, qubits) for k, touched, parts, qubits in _ranks(c, self.home)}
        self.local = {k: np.asarray(instruction_matrix(i), complex) for k, i in enumerate(c.instructions) if i.is_gate and k not in self.crossing}
        self.updates = 0

    def run(self, choice: Mapping[int, int]) -> list[tuple[list[int], np.ndarray]]:
        """For each group its kept cut numbers and an array [cut values..., amplitudes of the group]."""
        from .planner_a31 import enter
        from .quantum.simulator import apply_matrix
        number = {x.instruction: j for j, x in enumerate(self.plan.cuts)}
        out = []
        for g, qubits in enumerate(self.plan.groups):
            n = len(qubits)
            enter("dense", n, bytes_needed=self.plan.group_bytes[g])
            v, kept = np.zeros((1, 1 << n), complex), []
            v[0, 0] = 1
            for k, i in enumerate(self.c.instructions):
                if k in self.local and self.home[i.qubits[0]] == g:
                    v = np.stack([apply_matrix(x, n, self.local[k], tuple(self.place[q] for q in i.qubits)) for x in v])
                    self.updates += v.size
                elif k in self.crossing and g in self.crossing[k][0]:
                    touched, parts, places = self.crossing[k]
                    j, at = number[k], touched.index(g)
                    pieces = self._pieces(parts, at)  # one small matrix for each value of the cut
                    if j in choice:
                        pieces = pieces[choice[j]:choice[j] + 1]
                    else:
                        kept.append(j)
                    where = tuple(self.place[q] for q in places[at])
                    v = np.stack([apply_matrix(x, n, p, where) for x in v for p in pieces])
                    self.updates += v.size
            out.append((kept, v.reshape(*[self.plan.cuts[j].terms for j in kept], 1 << n)))
        return out

    @staticmethod
    def _pieces(parts: list[np.ndarray], at: int) -> np.ndarray:
        """The matrices of one group for each value of the joint index over all bonds of this gate."""
        bonds = [p.shape[3] for p in parts[:-1]]
        t = parts[at]
        out = []
        for value in np.ndindex(*bonds):
            left = value[at - 1] if at else 0
            right = value[at] if at < len(bonds) else 0
            out.append(t[left, :, :, right])
        return np.stack(out)


def _join(tensors: list[tuple[list[Any], np.ndarray]], terms: Sequence[int], last: bool) -> tuple[np.ndarray, int]:
    """Sum over all indices. ``last`` marks an additional axis that is the same in all tensors and is kept."""
    tensors, moved = [(list(k), t) for k, t in tensors], 0
    weights: dict[Any, int] = {j: t.shape[a] for k, t in tensors for a, j in enumerate(k)}
    for a, b in _order([frozenset(k) for k, _ in tensors], weights):  # type: ignore[arg-type]
        (ka, ta), (kb, tb) = tensors[a], tensors[b]
        moved += tb.nbytes
        others = {j for x, (k, _) in enumerate(tensors) if x not in (a, b) and k is not None for j in k}
        keep = [j for j in dict.fromkeys(ka + kb) if not (j in ka and j in kb) or j in others]
        name = {j: x for x, j in enumerate(dict.fromkeys(ka + kb))}
        tail = [len(name)] if last else []
        if len(name) + 1 > 50:
            raise ResourceLimitExceeded("two groups share too many gates; use smaller groups or fewer kept indices")
        tensors[a] = (keep, np.einsum(ta, [name[j] for j in ka] + tail, tb, [name[j] for j in kb] + tail, [name[j] for j in keep] + tail, optimize=True))
        tensors[b] = ([], np.zeros(0))
    k, t = tensors[0]
    return (t if not k else t.sum(axis=tuple(range(len(k))))), moved


def _prepare(circuit: Any, plan: PartitionPlan | None, options: Mapping[str, Any], **shape: Any):
    from .compiler_a10 import digest
    c = _static(circuit)
    plan = plan or plan_partition(c, **shape, **options)
    if plan.circuit_digest != digest(c):
        raise ValidationError("the plan belongs to another circuit")
    return c, plan


def amplitudes(circuit: Any, basis: Sequence[int], *, plan: PartitionPlan | None = None, **options: Any) -> PartitionResult:
    """Amplitudes of the named basis states."""
    basis = [basis] if type(basis) is int else list(basis)
    c, plan = _prepare(circuit, plan, options, outputs=max(1, len(basis)))
    if not basis or any(type(b) is not int or not 0 <= b < 1 << c.n_qubits for b in basis):
        raise ValidationError("numbers of basis states are needed")
    start, engine, total, moved = time.perf_counter(), _Groups(c, plan), np.zeros(len(basis), complex), 0
    pick = [np.array([sum((b >> q & 1) << j for j, q in enumerate(g)) for b in basis]) for g in plan.groups]
    terms = [x.terms for x in plan.cuts]
    for value in np.ndindex(*[plan.cuts[j].terms for j in plan.sliced]):
        parts = [(kept, v[..., at]) for (kept, v), at in zip(engine.run(dict(zip(plan.sliced, value))), pick)]
        out, sent = _join(parts, terms, True)
        total, moved = total + out, moved + sent
    return PartitionResult(total * np.exp(1j * c.global_phase), plan, time.perf_counter() - start, moved, engine.updates)


def mean(circuit: Any, pauli: Mapping[int, str], *, plan: PartitionPlan | None = None, **options: Any) -> PartitionResult:
    """Expectation value of a product of Pauli operators such as ``{0: "Z", 30: "X"}``."""
    from .quantum.matrices import gate_matrix
    from .quantum.simulator import apply_matrix
    c, plan = _prepare(circuit, plan, options, observable=True)
    if not isinstance(pauli, Mapping) or any(type(q) is not int or not 0 <= q < c.n_qubits or p not in {"I", "X", "Y", "Z"} for q, p in pauli.items()):
        raise ValidationError("expected qubit numbers with I, X, Y or Z")
    start, engine, moved = time.perf_counter(), _Groups(c, plan), 0
    terms = [x.terms for x in plan.cuts]
    choices = list(np.ndindex(*[plan.cuts[j].terms for j in plan.sliced]))
    if len(choices) ** 2 > 1 << 16:
        raise ResourceLimitExceeded(f"{len(choices)} slices need {len(choices) ** 2:,} pairs; allow more memory")

    def with_operator(state):
        out = []
        for (kept, v), qubits in zip(state, plan.groups):
            flat = v.reshape(-1, v.shape[-1])
            for j, q in enumerate(qubits):
                if pauli.get(q, "I") != "I":
                    flat = np.stack([apply_matrix(x, len(qubits), gate_matrix(pauli[q], (), 1), (j,)) for x in flat])
            out.append((kept, flat.reshape(v.shape)))
        return out
    total, kept_states = 0j, None
    if len(choices) * sum(plan.group_bytes) <= plan.max_bytes:  # all slices fit at once
        kept_states = [engine.run(dict(zip(plan.sliced, x))) for x in choices]
    for a, x in enumerate(choices):
        left = kept_states[a] if kept_states else engine.run(dict(zip(plan.sliced, x)))
        for b in range(a, len(choices)):
            right = with_operator(kept_states[b] if kept_states else engine.run(dict(zip(plan.sliced, choices[b]))))
            grams = []
            for (kept, u), (_, v) in zip(left, right):
                g = u.reshape(-1, u.shape[-1]).conj() @ v.reshape(-1, v.shape[-1]).T
                grams.append(([(j, 0) for j in kept] + [(j, 1) for j in kept], g.reshape(u.shape[:-1] + v.shape[:-1])))
            out, sent = _join(grams, terms, False)
            total += complex(out) * (1 if a == b else 2)  # the pair (b, a) gives the conjugate; only the real part counts
            moved += sent
    return PartitionResult(float(total.real), plan, time.perf_counter() - start, moved, engine.updates)


def partition_study(*, seed: int = 0) -> list[dict[str, Any]]:
    """Circuits on 16 qubits cut into 2, 3 and 4 groups against the whole vector: difference, memory, terms, slices and bytes sent."""
    from .quantum.circuit_ir import CircuitIR
    rng, out = np.random.default_rng(seed), []

    def bricks(n, layers, ring=False):
        c = CircuitIR(n)
        for k in range(layers):
            for q in range(n):
                c.append("U3", [q], rng.uniform(-3, 3, 3).tolist())
            for q in range(k % 2, n - 1, 2):
                c.append("CZ" if k % 3 else "RZZ", [q, q + 1], [] if k % 3 else [float(rng.uniform(0, 3))])
            if ring:
                c.append("iSWAP", [0, n - 1])
        return c
    for name, c in (("chain, 6 layers", bricks(16, 6)), ("ring, 4 layers", bricks(16, 4, True))):
        start = time.perf_counter()
        psi = c.statevector()
        whole = time.perf_counter() - start
        basis = rng.integers(1 << 16, size=32).tolist()
        index = np.arange(1 << 16)
        want = float(np.sum(np.abs(psi) ** 2 * (1 - 2 * ((index >> 3 ^ index >> 12) & 1))))
        for groups in (2, 3, 4):
            p = plan_partition(c, max_group=-(-16 // groups), outputs=32, observable=True, seed=seed)
            a, m = amplitudes(c, basis, plan=p), mean(c, {3: "Z", 12: "Z"}, plan=p)
            out.append({"circuit": name, "groups": len(p.groups), "gates_cut": len(p.cuts), "terms": p.terms, "slices": p.slices, "bytes": max(p.group_bytes) + p.joined_bytes, "whole_bytes": 48 << 16, "sent_bytes": a.transferred_bytes,
                        "amplitude_difference": float(np.abs(a.values - psi[basis]).max()), "mean_difference": abs(m.value - want), "seconds_amplitudes": a.seconds, "seconds_mean": m.seconds, "seconds_whole": whole})
    return out


__all__ = ["Cut", "PartitionPlan", "PartitionResult", "plan_partition", "amplitudes", "mean", "partition_study"]
