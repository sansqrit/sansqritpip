"""Quantum annealing: the evolution itself for small problems, and placing a problem on a machine whose qubits have few neighbours.

A problem is ``Ising(h, J)`` with energy  sum h_i s_i + sum J_ij s_i s_j,  s = -1 or +1. A qubit of the machine touches only a few others, so
one variable becomes a chain of qubits held together by a strong coupling. This module finds the chains, checks them, sets the
coupling, turns answers of the machine back into answers of the problem and says how often chains broke.

``quantum_anneal`` solves the Schroedinger equation for a closed system (up to 14 variables): no temperature and no noise.
``classical_samples`` is ordinary simulated annealing and is labelled as such. No machine is contacted.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError


@dataclass
class Ising:
    """Energy  offset + sum h_i s_i + sum J_ij s_i s_j  with s = -1 or +1. The keys of J are pairs of different variables."""

    h: Any
    J: Mapping[tuple[int, int], float]
    offset: float = 0.0

    def __post_init__(self):
        self.h = np.asarray(self.h, float)
        if self.h.ndim != 1 or not len(self.h) or not np.isfinite(self.h).all():
            raise ValidationError("h is a list of numbers")
        out: dict[tuple[int, int], float] = {}
        for (a, b), v in self.J.items():
            if a == b or not (0 <= a < self.n and 0 <= b < self.n) or not math.isfinite(v):
                raise ValidationError(f"J[{a}, {b}] is not a coupling of two of the {self.n} variables")
            key = (min(int(a), int(b)), max(int(a), int(b)))
            out[key] = out.get(key, 0.0) + float(v)
        self.J = {k: v for k, v in sorted(out.items()) if v}

    @property
    def n(self) -> int:
        return len(self.h)

    @classmethod
    def from_qubo(cls, q: Any) -> "Ising":
        """From x^T Q x with x = 0 or 1. Variable x = 1 becomes s = +1."""
        q = np.asarray(q, float)
        if q.ndim != 2 or q.shape[0] != q.shape[1]:
            raise ValidationError("Q is a square matrix")
        off = (q + q.T) / 2
        np.fill_diagonal(off, 0)
        n = len(q)
        return cls(np.diag(q) / 2 + off.sum(axis=1) / 2, {(a, b): off[a, b] / 2 for a in range(n) for b in range(a + 1, n) if off[a, b]}, float(np.trace(q) / 2 + off.sum() / 4))

    def energy(self, s: Any) -> np.ndarray:
        """Energy of one row of -1/+1 or of many."""
        s = np.asarray(s, float)
        e = self.offset + s @ self.h
        for (a, b), v in self.J.items():
            e = e + v * s[..., a] * s[..., b]
        return e

    def all_energies(self, *, max_variables: int = 22) -> np.ndarray:
        """Energies of all states; bit k of the index is 1 where s_k = +1."""
        if self.n > max_variables:
            raise ResourceLimitExceeded(f"{self.n} variables have too many states; the limit is {max_variables}")
        k = np.arange(1 << self.n)
        spin = [((k >> q & 1) * 2 - 1).astype(np.int8) for q in range(self.n)]
        e = np.full(len(k), self.offset)
        for q, v in enumerate(self.h):
            e += v * spin[q]
        for (a, b), v in self.J.items():
            e += v * (spin[a] * spin[b])
        return e

    def ground(self) -> tuple[float, np.ndarray]:
        """Lowest energy and all states that have it, by trying everything."""
        e = self.all_energies()
        best = e.min()
        at = np.flatnonzero(e <= best + 1e-9 * max(1.0, np.abs(e).max()))
        return float(best), ((at[:, None] >> np.arange(self.n)) & 1) * 2 - 1


# ------------------------------------------------------------------ the evolution
@dataclass(frozen=True)
class Schedule:
    """H(s) = -a(s) sum X + b(s) problem, with s from 0 to 1 in ``time``. The default changes both on straight lines."""

    time: float
    a: Callable[[float], float] = lambda s: 1 - s
    b: Callable[[float], float] = lambda s: s


def quantum_anneal(problem: Ising, schedule: Schedule, *, steps: int = 400, start: Any = None) -> dict[str, Any]:
    """Probability of every state after the anneal. Closed system, second-order splitting: the error falls with the square of ``steps``.

    Returns ``probabilities``, ``success`` (weight on the lowest states), ``mean_energy`` and ``norm_error``."""
    if problem.n > 14:
        raise ResourceLimitExceeded("the evolution covers at most 14 variables")
    if not schedule.time > 0 or type(steps) is not int or not 1 <= steps <= 1_000_000:
        raise ValidationError("time must be positive and steps between 1 and 1,000,000")
    e, n = problem.all_energies() - problem.offset, problem.n
    v = np.full(1 << n, 2 ** (-n / 2), complex) if start is None else np.array(start, complex)
    if v.shape != (1 << n,) or abs(np.linalg.norm(v) - 1) > 1e-9:
        raise ValidationError("start is a normalised state")
    dt = schedule.time / steps
    for k in range(steps):
        s = (k + 0.5) / steps
        half, turn = np.exp(-0.5j * dt * schedule.b(s) * e), dt * schedule.a(s)
        v = half * v
        c, i = math.cos(turn), 1j * math.sin(turn)
        for q in range(n):
            v = v.reshape(-1, 2, 1 << q)
            v = np.stack([c * v[:, 0] + i * v[:, 1], c * v[:, 1] + i * v[:, 0]], axis=1).reshape(-1)
        v = half * v
    p = np.abs(v) ** 2
    low = e <= e.min() + 1e-9 * max(1.0, np.abs(e).max())
    return {"probabilities": p, "success": float(p[low].sum()), "mean_energy": float(p @ e + problem.offset), "norm_error": abs(float(p.sum()) - 1), "state": v,
            "model": "closed system: no temperature, no noise, no control errors"}


def smallest_gap(problem: Ising, schedule: Schedule, *, points: int = 41) -> dict[str, float]:
    """Smallest distance between the lowest level and the first one above that ends higher. The time an anneal needs grows with 1/gap^2."""
    if problem.n > 10:
        raise ResourceLimitExceeded("levels are computed for at most 10 variables")
    e = problem.all_energies() - problem.offset
    size = len(e)
    count = int((e <= e.min() + 1e-9 * max(1.0, np.abs(e).max())).sum())
    if count == size:
        raise ValidationError("all states have the same energy")
    x = np.zeros((size, size))
    k = np.arange(size)
    for q in range(problem.n):
        x[k, k ^ (1 << q)] = 1

    def gap(s):
        w = np.linalg.eigvalsh(-schedule.a(s) * x + np.diag(schedule.b(s) * e))
        return w[count] - w[0]
    grid = np.linspace(0, 1, points)
    values = [gap(s) for s in grid]
    j = int(np.argmin(values))
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(gap, bounds=(grid[max(j - 1, 0)], grid[min(j + 1, points - 1)]), method="bounded", options={"xatol": 1e-6})
    return {"gap": float(min(r.fun, values[j])), "at": float(r.x if r.fun <= values[j] else grid[j]), "lowest_states": count}


# ------------------------------------------------------------------ machines
@dataclass(frozen=True)
class QubitGraph:
    """Which qubits of a machine touch. ``size`` counts all places, ``edges`` lists the couplers that work."""

    size: int
    edges: frozenset[tuple[int, int]]
    h_range: tuple[float, float] = (-4.0, 4.0)
    j_range: tuple[float, float] = (-1.0, 1.0)

    def __post_init__(self):
        clean = frozenset((min(a, b), max(a, b)) for a, b in self.edges)
        if any(a == b or a < 0 or b >= self.size for a, b in clean) or self.size < 1:
            raise ValidationError("edges connect two different places of the machine")
        object.__setattr__(self, "edges", clean)

    def neighbours(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in range(self.size)]
        for a, b in sorted(self.edges):
            out[a].append(b)
            out[b].append(a)
        return out

    def without(self, broken: Iterable[int]) -> "QubitGraph":
        """The machine without these qubits."""
        gone = set(broken)
        return QubitGraph(self.size, frozenset(e for e in self.edges if not gone & set(e)), self.h_range, self.j_range)


def chimera(rows: int, columns: int | None = None, shore: int = 4, **ranges: Any) -> QubitGraph:
    """Cells of 2 * shore qubits: every qubit of one side touches the other side, and its copies in the next cell. Numbered as in dwave-networkx."""
    columns = rows if columns is None else columns
    if min(rows, columns, shore) < 1 or rows * columns * shore > 20_000:
        raise ValidationError("rows, columns and shore are positive, with at most 40,000 qubits")

    def at(r, c, side, k):
        return ((r * columns + c) * 2 + side) * shore + k
    edges = set()
    for r in range(rows):
        for c in range(columns):
            edges |= {(at(r, c, 0, a), at(r, c, 1, b)) for a in range(shore) for b in range(shore)}
            if r + 1 < rows:
                edges |= {(at(r, c, 0, k), at(r + 1, c, 0, k)) for k in range(shore)}
            if c + 1 < columns:
                edges |= {(at(r, c, 1, k), at(r, c + 1, 1, k)) for k in range(shore)}
    return QubitGraph(rows * columns * 2 * shore, frozenset(edges), **ranges)


def clique_chains(rows: int, shore: int = 4) -> dict[int, list[int]]:
    """Chains of ``rows + 1`` qubits on ``chimera(rows)`` for a problem of ``rows * shore`` variables in which every pair is coupled."""
    def at(r, c, side, k):
        return ((r * rows + c) * 2 + side) * shore + k
    return {i * shore + k: [at(r, i, 0, k) for r in range(i, rows)] + [at(i, c, 1, k) for c in range(i + 1)] for i in range(rows) for k in range(shore)}


def _connected(chain: set[int], near: list[list[int]]) -> bool:
    todo, seen = [next(iter(chain))], set()
    while todo:
        q = todo.pop()
        if q not in seen:
            seen.add(q)
            todo += [p for p in near[q] if p in chain and p not in seen]
    return seen == chain


def embedding_report(pairs: Iterable[tuple[int, int]], variables: int, chains: Mapping[int, Sequence[int]], graph: QubitGraph) -> dict[str, Any]:
    """Every reason why these chains do not carry the problem (``problems``, empty if they do), and how much of the machine they need."""
    near, problems, owner = graph.neighbours(), [], {}
    for v in range(variables):
        chain = list(chains.get(v, ()))
        if not chain:
            problems.append(f"variable {v} has no qubits")
            continue
        if any(not 0 <= q < graph.size or not near[q] and (len(chain) > 1) for q in chain):
            problems.append(f"variable {v} uses a qubit the machine does not have")
            continue
        for q in chain:
            if owner.setdefault(q, v) != v:
                problems.append(f"qubit {q} belongs to variables {owner[q]} and {v}")
        if not _connected(set(chain), near):
            problems.append(f"the chain of variable {v} is not connected")
    links = {}
    for a, b in pairs:
        links[a, b] = sum(1 for q in chains.get(a, ()) if 0 <= q < graph.size for p in near[q] if p in set(chains.get(b, ())))
        if not links[a, b]:
            problems.append(f"no coupler between the chains of {a} and {b}")
    lengths = [len(chains.get(v, ())) for v in range(variables)]
    return {"problems": problems, "variables": variables, "qubits": sum(lengths), "longest_chain": max(lengths), "mean_chain": sum(lengths) / variables,
            "qubits_per_variable": sum(lengths) / variables, "fewest_couplers": min(links.values(), default=0), "share_of_machine": sum(lengths) / graph.size}


def find_chains(pairs: Iterable[tuple[int, int]], variables: int, graph: QubitGraph, *, tries: int = 10, rounds: int = 30, seed: int = 0) -> dict[int, list[int]]:
    """Chains for a problem graph by the shortest-path heuristic of Cai, Macready and Roy (https://arxiv.org/abs/1406.2741).

    Not finding chains does not prove that there are none; then ``ResourceLimitExceeded`` is raised. The result was checked."""
    pairs = {(min(a, b), max(a, b)) for a, b in pairs}
    if variables < 1 or any(a == b or not 0 <= a < variables or b >= variables for a, b in pairs):
        raise ValidationError("pairs are two different variables")
    near, usable = graph.neighbours(), sorted({q for e in graph.edges for q in e})
    if variables > len(usable):
        raise ResourceLimitExceeded(f"{variables} variables need at least as many qubits; the machine has {len(usable)}")
    friends: list[list[int]] = [[] for _ in range(variables)]
    for a, b in pairs:
        friends[a].append(b)
        friends[b].append(a)
    rng, best = np.random.default_rng(seed), None
    ends = np.array([(a, b) for a in range(graph.size) for b in near[a]], int)
    links = csr_matrix((np.ones(len(ends)), (ends[:, 0], ends[:, 1])), (graph.size,) * 2)
    links.sort_indices()

    def grow(v, chains, use, base):
        """The cheapest root and a path from it to the chain of every friend."""
        cost = base ** np.minimum(use, 20.0)
        total, roots, back = np.zeros(graph.size), [f for f in friends[v] if chains.get(f)], {}
        links.data = cost[links.indices]  # a step costs what the qubit it leads to costs
        for f in roots:
            dist, back[f], _ = dijkstra(links, indices=chains[f], min_only=True, return_predecessors=True)
            dist[chains[f]] = cost[chains[f]]
            total += dist
        # the cost of the root itself was counted once for every friend
        root = usable[int(np.argmin((total - (len(roots) - 1) * cost)[usable] + 1e-6 * rng.random(len(usable))))]
        if math.isinf(total[root]):
            return None
        chain = {root}
        for f in roots:
            inside, q = set(chains[f]), root
            while q not in inside:
                chain.add(q)
                q = int(back[f][q])
        return sorted(chain)

    for _ in range(tries):
        chains: dict[int, list[int]] = {}
        use = np.zeros(graph.size)
        order, stuck = list(rng.permutation(variables)), False
        for r in range(rounds):
            base = min(2.0 + 2.0 * r, 1e3) if r else 4.0
            for v in order:
                for q in chains.pop(v, ()):
                    use[q] -= 1
                new = grow(int(v), chains, use, base)
                if new is None:
                    stuck = True
                    break
                chains[int(v)] = new
                for q in new:
                    use[q] += 1
            if stuck:
                break
            size = sum(map(len, chains.values()))
            if use.max() <= 1 and (best is None or size < best[0]):
                best = (size, {v: list(c) for v, c in chains.items()})
            order = list(rng.permutation(variables))
            if best and r > 8:
                break
    if best is None:
        raise ResourceLimitExceeded(f"no chains found in {tries} tries; use a larger machine, a sparser problem or more tries")
    out = _trim(best[1], pairs, near)
    if embedding_report(pairs, variables, out, graph)["problems"]:
        raise ResourceLimitExceeded("no valid chains found")
    return dict(sorted(out.items()))


def _trim(chains, pairs, near):
    """Remove qubits that are not needed."""
    friends: dict[int, list[int]] = {v: [] for v in chains}
    for a, b in pairs:
        friends[a].append(b)
        friends[b].append(a)
    for v in chains:
        for q in sorted(chains[v], key=lambda q: sum(p in chains[v] for p in near[q])):
            rest = set(chains[v]) - {q}
            if rest and _connected(rest, near) and all(any(p in chains[f] for r in rest for p in near[r]) for f in friends[v]):
                chains[v] = sorted(rest)
    return chains


# ------------------------------------------------------------------ chain strength
def safe_strength(problem: Ising) -> float:
    """With a coupling larger than this no lowest state of the machine has a broken chain: breaking one can win at most this much."""
    load = np.abs(problem.h).copy()
    for (a, b), v in problem.J.items():
        load[a] += abs(v)
        load[b] += abs(v)
    return float(load.max())


def torque_strength(problem: Ising, factor: float = 1.414) -> float:
    """A smaller value used in practice: factor * root mean square of J * square root of the mean number of neighbours. It guarantees nothing."""
    if not problem.J:
        return float(max(np.abs(problem.h).max(), 1.0))
    return factor * math.sqrt(sum(v * v for v in problem.J.values()) / len(problem.J)) * math.sqrt(2 * len(problem.J) / problem.n)


@dataclass
class PlacedProblem:
    """A problem on the qubits of a machine. ``fields`` and ``couplings`` are already divided by ``scale`` so that they fit the ranges."""

    chains: dict[int, list[int]]
    fields: dict[int, float]
    couplings: dict[tuple[int, int], float]
    strength: float
    scale: float
    size: int

    def problems(self, graph: QubitGraph) -> list[str]:
        """Every reason why this machine cannot take the program."""
        out = [f"qubits {a} and {b} are not coupled" for a, b in self.couplings if (a, b) not in graph.edges]
        out += [f"the machine has no qubit {q}" for q in self.fields if not 0 <= q < graph.size]
        for name, values, (low, high) in (("field", self.fields, graph.h_range), ("coupling", self.couplings, graph.j_range)):
            out += [f"{name} {k} is {v:g}, allowed are {low:g} to {high:g}" for k, v in values.items() if not low - 1e-12 <= v <= high + 1e-12]
        return out

    def to_ising(self) -> tuple[Ising, list[int]]:
        """The program as a problem of its own, and the qubit of each of its variables."""
        qubits = sorted(self.fields)
        at = {q: k for k, q in enumerate(qubits)}
        return Ising([self.fields[q] for q in qubits], {(at[a], at[b]): v for (a, b), v in self.couplings.items()}), qubits

    def to_json(self) -> str:
        return json.dumps({"schema": "sansqrit.placed/1", "chains": [[v, c] for v, c in self.chains.items()], "fields": [[q, x] for q, x in self.fields.items()],
                           "couplings": [[a, b, x] for (a, b), x in self.couplings.items()], "strength": self.strength, "scale": self.scale, "size": self.size})

    @classmethod
    def from_json(cls, text: str) -> "PlacedProblem":
        try:
            d = json.loads(text)
            if d["schema"] != "sansqrit.placed/1":
                raise ValueError
            return cls({int(v): [int(q) for q in c] for v, c in d["chains"]}, {int(q): float(x) for q, x in d["fields"]}, {(int(a), int(b)): float(x) for a, b, x in d["couplings"]}, float(d["strength"]), float(d["scale"]), int(d["size"]))
        except (ValueError, TypeError, KeyError) as exc:
            raise ValidationError("this is not a placed problem") from exc


def place(problem: Ising, chains: Mapping[int, Sequence[int]], graph: QubitGraph, *, strength: float | None = None) -> PlacedProblem:
    """Spread fields over the qubits of a chain and couplings over all couplers between two chains, then shrink everything into the ranges."""
    report = embedding_report(problem.J, problem.n, chains, graph)
    if report["problems"]:
        raise ValidationError("; ".join(report["problems"][:5]))
    strength = torque_strength(problem) if strength is None else float(strength)
    if not strength > 0:
        raise ValidationError("the chain strength must be positive")
    fields = {int(q): problem.h[v] / len(chains[v]) for v in range(problem.n) for q in chains[v]}
    couplings: dict[tuple[int, int], float] = {}
    owner = {q: v for v in range(problem.n) for q in chains[v]}
    links: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for a, b in sorted(graph.edges):
        if a in owner and b in owner:
            u, v = owner[a], owner[b]
            if u == v:
                couplings[a, b] = -strength
            elif (min(u, v), max(u, v)) in problem.J:
                links.setdefault((min(u, v), max(u, v)), []).append((a, b))
    for pair, places in links.items():
        for e in places:
            couplings[e] = problem.J[pair] / len(places)
    scale = max([1e-300] + [x / (r[1] if x > 0 else r[0]) for values, r in ((fields, graph.h_range), (couplings, graph.j_range)) for x in values.values() if x])
    scale = max(scale, 1.0)
    return PlacedProblem({int(v): [int(q) for q in chains[v]] for v in range(problem.n)}, {q: x / scale for q, x in fields.items()}, {e: x / scale for e, x in couplings.items()}, strength, scale, graph.size)


def read_out(placed: PlacedProblem, samples: Any, qubits: Sequence[int], *, broken: str = "majority", seed: int = 0) -> dict[str, Any]:
    """Answers of the problem from answers of the machine (rows of -1/+1 in the order of ``qubits``).

    A chain whose qubits disagree is decided by ``majority`` (ties at random), or the whole row is dropped (``discard``). ``broken_chains`` is the
    share of chains that disagreed; ``kept`` tells which rows remain."""
    if broken not in ("majority", "discard"):
        raise ValidationError("broken must be 'majority' or 'discard'")
    s = np.asarray(samples)
    at = {q: k for k, q in enumerate(qubits)}
    if s.ndim != 2 or s.shape[1] != len(at) or not np.isin(s, (-1, 1)).all() or any(q not in at for c in placed.chains.values() for q in c):
        raise ValidationError("samples are rows of -1 and +1, one column for each qubit used")
    rng, columns, torn = np.random.default_rng(seed), [], []
    for v in range(len(placed.chains)):
        part = s[:, [at[q] for q in placed.chains[v]]]
        total = part.sum(axis=1)
        torn.append(np.abs(total) != part.shape[1])
        columns.append(np.where(total == 0, rng.integers(0, 2, len(s)) * 2 - 1, np.sign(total)))
    torn_ = np.array(torn).T
    kept = np.ones(len(s), bool) if broken == "majority" else ~torn_.any(axis=1)
    return {"samples": np.array(columns).T[kept].astype(np.int8), "broken_chains": float(torn_.mean()), "rows_with_breaks": float(torn_.any(axis=1).mean()), "per_variable": torn_.mean(axis=0), "kept": kept}


def classical_samples(problem: Ising, reads: int = 100, *, sweeps: int = 200, seed: int = 0) -> np.ndarray:
    """Rows of -1/+1 from ordinary simulated annealing on this computer. A stand-in for a machine, not a model of one."""
    from .industry_a25 import anneal
    if problem.n > 2000:
        raise ResourceLimitExceeded("at most 2000 variables")
    q = np.zeros((problem.n, problem.n))
    for (a, b), v in problem.J.items():
        q[a, b] = 4 * v
        q[a, a] -= 2 * v
        q[b, b] -= 2 * v
    q[np.diag_indices(problem.n)] += 2 * problem.h
    return (2 * anneal(q, sweeps=sweeps, replicas=reads, seed=seed) - 1).astype(np.int8)


def strength_study(problem: Ising, chains: Mapping[int, Sequence[int]], graph: QubitGraph, strengths: Sequence[float], *, reads: int = 200, sweeps: int = 100, precision: float = 0.0, seed: int = 0,
                   sampler: Callable[[Ising, int, int], Any] | None = None) -> list[dict[str, float]]:
    """For each chain strength: broken chains and how often the known lowest energy was reached.

    ``precision`` is the random error of every field and coupling on the machine (after scaling): too strong chains drown the problem in it.
    ``sampler(problem, reads, seed)`` returns rows of -1/+1; without one, simulated annealing is used."""
    best, _ = problem.ground()
    if sampler is None:
        def sampler(p, count, k):
            return classical_samples(p, count, sweeps=sweeps, seed=k)
    out = []
    for k, x in enumerate(strengths):
        placed = place(problem, chains, graph, strength=x)
        own, qubits = placed.to_ising()
        if precision:
            rng = np.random.default_rng([seed, k, 1])
            own = Ising(own.h + rng.normal(0, precision, own.n), {e: v + rng.normal(0, precision) for e, v in own.J.items()})
        r = read_out(placed, sampler(own, reads, seed + k), qubits, seed=seed)
        e = problem.energy(r["samples"])
        out.append({"strength": float(x), "scale": placed.scale, "broken_chains": r["broken_chains"], "success": float((e <= best + 1e-9 * max(1, abs(best))).mean()), "mean_energy": float(e.mean())})
    return out


def to_dwave(placed: PlacedProblem) -> Any:
    """The program as a ``dimod.BinaryQuadraticModel`` (needs ``pip install dimod``). Nothing is sent."""
    try:
        import dimod
    except ImportError as exc:
        raise FeatureNotAvailableError("this needs the package dimod") from exc
    return dimod.BinaryQuadraticModel.from_ising(placed.fields, placed.couplings)


__all__ = ["Ising", "Schedule", "quantum_anneal", "smallest_gap", "QubitGraph", "chimera", "clique_chains", "embedding_report", "find_chains", "safe_strength", "torque_strength", "PlacedProblem", "place", "read_out", "classical_samples", "strength_study", "to_dwave"]
