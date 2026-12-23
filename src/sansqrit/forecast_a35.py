"""Predictions of time, memory and error before a calculation starts, each checked on work that was not used to make it.

    f = Forecast.of("state_seconds").fit(training_circuits)
    f.predict(circuit)                 # value, range, time of the prediction
    f.check(other_circuits)            # how far off, how often inside the range

    p = LearnedPlanner().fit(training_circuits)
    p.compare(other_circuits)          # against the fixed rules of planner_a31

Numbers belong to the computer they were measured on. Save them with ``to_json``.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from .errors import ResourceLimitExceeded, SansqritError, ValidationError
from .quantum.circuit_ir import CircuitIR


# ------------------------------------------------------------------ structure of a circuit
# gates with two terms across every cut
_RANK_ONE = {"CNOT", "CZ", "CY", "CH", "CRx", "CRy", "CRz", "CP", "CU", "CSX", "RXX", "RYY", "RZZ", "RZX", "ECR", "Toffoli", "CCZ", "MCX", "MCZ"}


def cuts(circuit: CircuitIR) -> list[int]:
    """For the cut below each qubit 1 to n - 1: a limit for the logarithm (base 2) of the Schmidt rank after the whole circuit."""
    return _cut_history(circuit)[-1]


def _cut_history(circuit: CircuitIR) -> list[list[int]]:
    n = circuit.n_qubits
    now, out = [0] * (n - 1), []
    for x in circuit:
        if x.name != "barrier" and len(x.qubits) > 1:
            lo, hi = min(x.qubits), max(x.qubits)
            for k in range(lo, hi):
                below = sum(q <= k for q in x.qubits)
                now[k] = min(now[k] + (1 if x.name in _RANK_ONE else 2 * min(below, len(x.qubits) - below)), k + 1, n - 1 - k)
        out.append(list(now))
    return out or [now]


def schmidt_ranks(state: Any, *, cut: float = 1e-10) -> list[int]:
    """Numbers of singular values above ``cut`` times the largest, for the cut below each qubit 1 to n - 1."""
    return [int((s > cut * s[0]).sum()) for s in _singular(state)]


def entropies(state: Any) -> list[float]:
    """Entanglement entropy in bits at each cut."""
    out = []
    for s in _singular(state):
        p = s**2 / (s @ s)
        p = p[p > 1e-300]
        out.append(max(0.0, float(-(p @ np.log2(p)))))
    return out


def _singular(state):
    v = np.asarray(state, complex)
    n = v.size.bit_length() - 1
    if v.shape != (1 << n,) or n < 1:
        raise ValidationError("a state of whole qubits is needed")
    return [np.linalg.svd(v.reshape(-1, 1 << k), compute_uv=False) for k in range(1, n)]


# ------------------------------------------------------------------ width of a network
def interaction_graph(circuit: CircuitIR) -> dict[int, set[int]]:
    """The indices of the circuit as a network of tensors for one amplitude. Two are neighbours if they belong to one gate; diagonal gates make no new index."""
    from .quantum.simulator import instruction_matrix
    wire, following, graph = list(range(circuit.n_qubits)), circuit.n_qubits, {q: set() for q in range(circuit.n_qubits)}
    for x in circuit:
        if x.name == "barrier":
            continue
        old = [wire[q] for q in x.qubits]
        m = instruction_matrix(x)
        if np.any(m - np.diag(np.diag(m))):
            for q in x.qubits:
                wire[q], graph[following] = following, set()
                following += 1
        group = {*old, *(wire[q] for q in x.qubits)}
        for a in group:
            graph[a] |= group - {a}
    return graph


def treewidth(graph: Mapping[Hashable, Any]) -> dict[str, Any]:
    """Limits from both sides. ``upper`` comes with an order of elimination that reaches it (better of minimum fill and minimum degree),
    ``lower`` from contracting each vertex of smallest degree into its neighbour (minor-min-width). If both are equal the width is known."""
    def eliminate(score):
        g = {v: set(w) - {v} for v, w in graph.items()}
        order, width = [], 0
        while g:
            v = min(g, key=lambda v: (score(g, v), str(v)))
            near = g.pop(v)
            width = max(width, len(near))
            for a in near:
                g[a] |= near - {a}
                g[a].discard(v)
            order.append(v)
        return width, order
    if any(b not in graph or a not in graph[b] for a, w in graph.items() for b in w if a != b):
        raise ValidationError("the graph must name both directions of every edge")
    fill = lambda g, v: sum(b not in g[a] for a in g[v] for b in g[v] if a is not b) if len(g[v]) <= 60 else 10**6 + len(g[v])
    width, order = min((eliminate(s) for s in (fill, lambda g, v: len(g[v]))), key=lambda r: r[0])
    g, lower = {v: set(w) - {v} for v, w in graph.items()}, 0
    while len(g) > 1:
        v = min(g, key=lambda v: (len(g[v]), str(v)))
        near = g.pop(v)
        lower = max(lower, len(near))
        for a in near:
            g[a].discard(v)
        if near:
            u = min(near, key=lambda a: (len(g[a] & near), str(a)))
            g[u] |= near - {u}
            for a in near - {u}:
                g[a].add(u)
    return {"lower": lower, "upper": width, "order": order}


# ------------------------------------------------------------------ sparse products
def product_size(a: Any, b: Any, *, samples: int = 32, seed: int = 0) -> dict[str, float]:
    """Number of entries of a sparse product without calculating it (Cohen): the smallest of random numbers is passed along the pattern.

    ``entries`` has a relative standard error of up to ``1 / sqrt(samples - 2)``; ``work`` is the exact number of multiplications and a safe limit."""
    a, b = sparse.csr_matrix(a), sparse.csr_matrix(b)
    if a.shape[1] != b.shape[0] or samples < 3:
        raise ValidationError("the sizes do not fit, or fewer than 3 samples")
    work = float(np.diff(b.indptr)[a.indices].sum())

    def smallest(m, x):
        out = np.full((m.shape[0], samples), np.inf)
        rows = np.flatnonzero(np.diff(m.indptr))
        if len(rows):
            out[rows] = np.minimum.reduceat(x[m.indices], m.indptr[rows], axis=0)
        return out
    r = smallest(a, smallest(b, np.random.default_rng(seed).exponential(size=(b.shape[1], samples))))
    total = r.sum(axis=1)
    entries = float(((samples - 1) / total[np.isfinite(total)]).sum())
    return {"entries": min(entries, work), "work": work, "relative_error": 1 / math.sqrt(samples - 2)}


# ------------------------------------------------------------------ hits of a cache
def hit_rate(requests: Sequence[Hashable], capacity: int, *, ahead: int | None = None) -> float:
    """Predicted share of hits of a cache for ``capacity`` results that forgets the oldest, for ``ahead`` further requests like the ones given (Che's formula).

    Keys that were seen once are counted as rare: their share stands for keys that will come up for the first time (Good and Turing)."""
    if not requests or capacity < 1:
        raise ValidationError("requests and room for at least one result are needed")
    counts, total = Counter(requests), len(requests)
    once = sum(c == 1 for c in counts.values())
    unseen = once / total if once < total else 1.0
    p = np.array([c for c in counts.values() if c > 1], float)
    if not len(p):
        return 0.0
    p *= (1 - unseen) / p.sum()
    low, high = 0.0, 1.0
    held = lambda t: float((1 - np.exp(-p * t)).sum() + unseen * t)
    if held(1e18) <= capacity:
        return float(p.sum())
    while held(high) < capacity:
        high *= 2
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if held(mid) < capacity else (low, mid)
    return float((p * (1 - np.exp(-p * high))).sum())


def measured_hits(requests: Sequence[Hashable], capacity: int, *, warm: Sequence[Hashable] = ()) -> float:
    """The real share of hits of such a cache on these requests, after the requests ``warm``."""
    kept: OrderedDict = OrderedDict()
    hits = 0
    for k, x in enumerate([*warm, *requests]):
        if x in kept:
            kept.move_to_end(x)
            hits += k >= len(warm)
        else:
            kept[x] = None
            if len(kept) > capacity:
                kept.popitem(last=False)
    return hits / max(1, len(requests))


# ------------------------------------------------------------------ rounding
def _run_in(circuit: CircuitIR, kind: Any) -> np.ndarray:
    from .quantum.simulator import instruction_matrix
    n = circuit.n_qubits
    v = np.zeros((2,) * n, kind)
    v[(0,) * n] = 1
    for x in circuit:
        if x.name == "barrier":
            continue
        k = len(x.qubits)
        axes = [n - 1 - q for q in x.qubits]
        m = instruction_matrix(x).astype(kind).reshape((2,) * 2 * k)
        v = np.moveaxis(np.tensordot(m, v, axes=(range(k, 2 * k), axes)), range(k), axes)
    return v.reshape(-1)


def rounding(circuit: CircuitIR, *, measure: bool = False) -> dict[str, float]:
    """Limit for the distance between the exact state and one calculated in single precision, and with ``measure`` the real distance to double precision.

    Limit per gate on k qubits: entries of the matrix and of every sum have a relative error of at most (2^k + 3) u in each complex operation, and the lengths of the rows add at most a factor sqrt(2^k)."""
    u, bound = float(np.finfo(np.float32).eps) / 2, 1.0
    for x in circuit:
        if x.name != "barrier":
            d = 2 ** len(x.qubits)
            bound *= 1 + 2 * math.sqrt(2) * (d + 3) * math.sqrt(d) * u
    out = {"limit": bound - 1}
    if measure:
        out["measured"] = float(np.linalg.norm(_run_in(circuit, np.complex64).astype(complex) - _run_in(circuit, complex)))
    return out


# ------------------------------------------------------------------ what can be predicted
def _clock(f: Callable[[], Any], repeats: int = 3) -> float:
    best = math.inf
    for _ in range(repeats):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best


def _state_work(c):
    return [1.0, len(c), len(c) * 2.0**c.n_qubits, c.depth() * 1.0]


def _train_work(c):
    small = big = 0.0
    n = c.n_qubits
    for x, cut in zip(c, _cut_history(c)):
        if x.name != "barrier" and len(x.qubits) > 1:
            for k in range(min(x.qubits), max(x.qubits)):
                small += 1
                big += 8.0 ** min(cut[k], 12)
    return [1.0, len(c), small, big, float(n)]


def _structure_of(c):
    h = cuts(c) or [0]
    return [1.0, 2.0 ** max(h), float(sum(2.0**k for k in h)), len(c) / c.n_qubits, 2.0 ** min(sum(len(x.qubits) > 1 for x in c) / c.n_qubits, 30)]


def _diagram_nodes(c):
    from .diagrams_a35 import run_diagram
    return float(run_diagram(c, max_nodes=20_000).peak)


def _hard(c) -> int:
    """Gates that are not Clifford gates: T gates and angles that are not multiples of a quarter turn."""
    def hard(x):
        if x.name in ("T", "Tdg", "Toffoli", "Fredkin", "CCZ", "CH", "CSX", "SqrtSWAP", "CU", "unitary") or (x.name in ("MCX", "MCZ") and len(x.qubits) > 2):
            return True
        step = math.pi if x.name[0] == "C" else math.pi / 2
        return any(abs(float(p) / step - round(float(p) / step)) > 1e-9 for p in x.params)
    return sum(hard(x) for x in c)


def _parts(c) -> list[float]:
    """Limits for the number of different parts of the state: for Clifford circuits, and for any circuit."""
    n, h = c.n_qubits, [*cuts(c), 0]
    return [sum(2.0 ** min(n - 1 - j, h[j]) for j in range(n)), sum(2.0 ** (n - 1 - j) if h[j] else 1.0 for j in range(n))]


def _entropy_features(c):
    """The entropy also depends on how often a cut was crossed: a few weak gates give a high rank and little entropy."""
    crossed = max((sum(len(x.qubits) > 1 and min(x.qubits) <= k < max(x.qubits) for x in c) for k in range(c.n_qubits - 1)), default=0)
    return [1.0, 2.0 ** max(cuts(c), default=0), 1.0 + crossed, 1.0 + _hard(c) / c.n_qubits, 2.0 ** (c.n_qubits // 2)]


def _diagram_features(c):
    return [1.0, *_parts(c), 1.0 + _hard(c)]


def _plan_of(c):
    from .tensor_a9 import plan
    from .tensor_a15 import optimize_plan
    return optimize_plan(c, trials=2)["plan"] if 2 * c.n_qubits + len(c) <= 96 else plan(c)


def _rounding_features(c):
    """Rounding of the matrices themselves is known before the run; gates that only move entries add nothing."""
    from .quantum.simulator import instruction_matrix
    gaps, busy = [0.0], 0
    for x in c:
        m = instruction_matrix(x)
        gaps.append(float(np.linalg.norm(m - m.astype(np.complex64), 2)))
        busy += bool(((m != 0) & (m != 1)).any())
    return [1.0, math.sqrt(sum(g * g for g in gaps)) + 1e-9, 1.0 + busy]


def _contract(c):
    from .tensor_a9 import execute
    p = _plan_of(c)
    return _clock(lambda: execute(c, 0, contraction_plan=p))


def _contract_work(c):
    p = _plan_of(c)
    return [1.0, float(p.work), len(c) + 2.0 * c.n_qubits]


def _magic_seconds(c):
    from .magic_a33 import amplitudes
    return _clock(lambda: amplitudes(c, [0]), 2)


def _magic_work(c):
    from .magic_a33 import MagicPlanner, rank_terms
    r = rank_terms(c)
    layers = sum(any(x.name in ("T", "Tdg") for x in layer) for layer in _layers(c))
    return [1.0, *MagicPlanner._work(c)[0].tolist(), layers * r["terms"]]


def _layers(c):
    out, at = [], [0] * c.n_qubits
    for x in c:
        k = max(at[q] for q in x.qubits)
        if k == len(out):
            out.append([])
        out[k].append(x)
        for q in x.qubits:
            at[q] = k + 1
    return out


def _train_seconds(c):
    from .structures_a29 import Train
    return _clock(lambda: Train.from_circuit(c, max_bond=4096), 2)


QUANTITIES: dict[str, tuple[str, Callable[[Any], Sequence[float]], Callable[[Any], float]]] = {
    # name: (kind of model, features, measurement)
    "state_seconds": ("sum", _state_work, lambda c: _clock(c.statevector)),
    "magic_seconds": ("sum", _magic_work, _magic_seconds),
    "train_seconds": ("sum", _train_work, _train_seconds),
    "effective_rank": ("power", _entropy_features, lambda c: 2 ** max(entropies(c.statevector()), default=0.0)),
    "schmidt_rank": ("power", _structure_of, lambda c: float(max(schmidt_ranks(c.statevector()), default=1))),
    "diagram_nodes": ("power", _diagram_features, _diagram_nodes),
    "contraction_peak": ("power", lambda c: [1.0, 2.0 ** treewidth(interaction_graph(c))["upper"]], lambda c: float(_plan_of(c).peak)),
    "contraction_seconds": ("sum", _contract_work, _contract),
    "sparse_product_seconds": ("sum", lambda p: [1.0, (s := product_size(*p, samples=8))["work"], s["entries"], p[0].shape[0]], lambda p: _clock(lambda: p[0] @ p[1])),
    "diagram_bytes": ("power", lambda c: _prefix(c, "diagram"), lambda c: _peak(c, "diagram")),
    "sparse_bytes": ("power", lambda c: _prefix(c, "sparse"), lambda c: _peak(c, "sparse")),
    "single_precision_error": ("power", _rounding_features, lambda c: max(rounding(c, measure=True)["measured"], 1e-9)),
}


@dataclass(frozen=True)
class Prediction:
    value: float
    low: float
    high: float
    planning_seconds: float


class Forecast:
    """A model for one quantity.

    ``sum``: a sum of kinds of work with factors that are not negative, fitted for small relative errors. ``power``: a product of powers.
    The range comes from predicting each training case without it; it is meant to contain ``coverage`` of the new cases of the same sort."""

    def __init__(self, features: Callable[[Any], Sequence[float]], measure: Callable[[Any], float], *, kind: str = "sum", coverage: float = 0.9, name: str = ""):
        if kind not in ("sum", "power") or not 0 < coverage < 1:
            raise ValidationError("the kind is sum or power and the coverage between 0 and 1")
        self.features, self.measure, self.kind, self.coverage, self.name = features, measure, kind, coverage, name
        self.weights: np.ndarray | None = None
        self.factor = math.inf

    @classmethod
    def of(cls, quantity: str, *, coverage: float = 0.9) -> "Forecast":
        if quantity not in QUANTITIES:
            raise ValidationError(f"the quantities are {', '.join(QUANTITIES)}")
        kind, features, measure = QUANTITIES[quantity]
        return cls(features, measure, kind=kind, coverage=coverage, name=quantity)

    def _solve(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.kind == "sum":
            from scipy.optimize import nnls
            scale = np.maximum(abs(x).max(axis=0), 1e-300)
            return nnls(x / scale / y[:, None], np.ones(len(y)))[0] / scale
        a = np.log(np.maximum(x, 1e-12))
        a[:, 0] = 1
        mild = 1e-2 * len(y) * np.eye(a.shape[1])
        mild[0, 0] = 1e-9
        return np.linalg.solve(a.T @ a + mild, a.T @ np.log(y))

    def _value(self, x: np.ndarray, w: np.ndarray) -> float:
        if self.kind == "sum":
            return max(float(x @ w), 1e-12)
        a = np.log(np.maximum(x, 1e-12))
        a[0] = 1
        return math.exp(min(float(a @ w), 700.0))

    def fit(self, items: Sequence[Any], values: Sequence[float] | None = None) -> "Forecast":
        """Measure the items (or take ``values``) and adjust the model."""
        if len(items) < 6:
            raise ValidationError("at least 6 training cases are needed")
        x = np.array([self.features(c) for c in items], float)
        y = np.array([self.measure(c) for c in items] if values is None else values, float)
        if y.shape != (len(items),) or not (y > 0).all() or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValidationError("measured values must be positive")
        off = []
        for k in range(len(y)):
            keep = np.arange(len(y)) != k
            off.append(abs(math.log(self._value(x[k], self._solve(x[keep], y[keep])) / y[k])))
        rank = min(len(off) - 1, math.ceil((len(off) + 1) * self.coverage) - 1)
        self.factor, self.weights = math.exp(sorted(off)[rank]), self._solve(x, y)
        return self

    def predict(self, item: Any) -> Prediction:
        if self.weights is None:
            raise ValidationError("call fit first")
        t = time.perf_counter()
        v = self._value(np.array(self.features(item), float), self.weights)
        return Prediction(v, v / self.factor, v * self.factor, time.perf_counter() - t)

    def check(self, items: Sequence[Any]) -> dict[str, float]:
        """Predict first, then measure. ``guess_factor`` is the median error of always answering the middle of these cases, for comparison;
        ``planning_share`` is the time of the prediction divided by the time of the measurement."""
        rows, true = [], []
        for c in items:
            p = self.predict(c)
            t = time.perf_counter()
            y = self.measure(c)
            spent = time.perf_counter() - t
            true.append(y)
            rows.append((math.exp(abs(math.log(p.value / y))), p.low <= y <= p.high, p.planning_seconds, spent))
        middle = math.exp(float(np.median(np.log(true))))
        return {"cases": len(rows), "median_factor": float(np.median([r[0] for r in rows])), "worst_factor": max(r[0] for r in rows), "inside": float(np.mean([r[1] for r in rows])), "range_factor": self.factor,
                "guess_factor": float(np.median([math.exp(abs(math.log(middle / y))) for y in true])), "planning_seconds": float(np.median([r[2] for r in rows])), "planning_share": float(np.median([r[2] / max(r[3], 1e-9) for r in rows]))}

    def to_json(self) -> str:
        if self.weights is None or self.name not in QUANTITIES:
            raise ValidationError("only fitted models of a named quantity can be saved")
        return json.dumps({"schema": "sansqrit.forecast/1", "quantity": self.name, "weights": self.weights.tolist(), "factor": self.factor, "coverage": self.coverage})

    @classmethod
    def from_json(cls, text: str) -> "Forecast":
        try:
            d = json.loads(text)
            out = cls.of(d["quantity"], coverage=float(d["coverage"]))
            out.weights, out.factor = np.array([float(w) for w in d["weights"]]), float(d["factor"])
            if d["schema"] != "sansqrit.forecast/1" or not np.isfinite(out.weights).all() or not out.factor >= 1:
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError("this is not a saved forecast") from exc
        return out


# ------------------------------------------------------------------ memory of a run
def _prefix(circuit: CircuitIR, form: str, share: float = 0.4) -> list[float]:
    """Largest size during the first part of a circuit, and how much more the rest can make of it."""
    from .diagrams_a35 import StateDiagram
    from .quantum.simulator import instruction_matrix
    n, gates = circuit.n_qubits, [x for x in circuit if x.name != "barrier"]
    if not gates:
        raise ValidationError("the circuit has no gates")
    stop, spread = max(1, int(share * len(gates))), _spread_history(gates, n)
    seen, d, state = 1, StateDiagram(n, max_nodes=50_000), {0: 1 + 0j}
    for x in gates[:stop]:
        if form == "diagram":
            seen = max(seen, d.apply(instruction_matrix(x), x.qubits).bytes)
        else:
            state = _sparse_gate(state, instruction_matrix(x), x.qubits)
            seen = max(seen, 24 * len(state))
    if form == "sparse":
        return [1.0, float(seen), 2.0 ** (spread[-1] - spread[stop - 1])]
    first = CircuitIR(n, 0, gates[:stop])
    return [1.0, float(seen), *(b / a for a, b in zip(_parts(first), _parts(circuit))), (1.0 + _hard(circuit)) / (1.0 + _hard(first))]


def _peak(circuit: CircuitIR, form: str) -> float:
    from .diagrams_a35 import StateDiagram
    from .quantum.simulator import instruction_matrix
    seen, d, state = 1, StateDiagram(circuit.n_qubits, max_nodes=50_000), {0: 1 + 0j}
    for x in circuit:
        if x.name == "barrier":
            continue
        if form == "diagram":
            seen = max(seen, d.apply(instruction_matrix(x), x.qubits).bytes)
        else:
            state = _sparse_gate(state, instruction_matrix(x), x.qubits)
            seen = max(seen, 24 * len(state))
    return float(seen)


def will_fit(circuit: CircuitIR, forecast: "Forecast", max_bytes: int) -> dict[str, Any]:
    """Run the first 40 percent of the gates and say if the rest will stay within ``max_bytes``: "yes", "no" or "unsure".

    ``forecast`` is a fitted ``diagram_bytes`` or ``sparse_bytes``. "yes" is certain if ``possible``, a proven limit, is small enough."""
    if forecast.name not in ("diagram_bytes", "sparse_bytes"):
        raise ValidationError("a forecast of diagram_bytes or sparse_bytes is needed")
    p, n = forecast.predict(circuit), circuit.n_qubits
    possible = 40.0 * (2.0**n - 1) if forecast.name == "diagram_bytes" else 24.0 * 2.0 ** max(_spread_history([x for x in circuit if x.name != "barrier"], n))
    answer = "yes" if min(p.high, possible) <= max_bytes else "no" if min(p.low, possible) > max_bytes else "unsure"
    return {"fits": answer, "certain": possible <= max_bytes, "predicted_bytes": min(p.value, possible), "low": min(p.low, possible), "high": min(p.high, possible), "possible": possible, "planning_seconds": p.planning_seconds}


def _spread_history(gates, n):
    """Logarithm of the largest number of basis states with a factor that is not zero, after each gate."""
    from .quantum.simulator import instruction_matrix
    k, out = 0.0, []
    for x in gates:
        m = instruction_matrix(x)
        k = min(n, k + math.log2(int((abs(m) > 1e-14).sum(axis=0).max())))
        out.append(k)
    return out


def _sparse_gate(state, m, qubits):
    out: dict[int, complex] = {}
    size = len(qubits)
    mask = ~sum(1 << q for q in qubits)
    for b, a in state.items():
        j = sum((b >> q & 1) << (size - 1 - i) for i, q in enumerate(qubits))
        for i in np.flatnonzero(m[:, j]):
            t = b & mask | sum((int(i) >> (size - 1 - r) & 1) << q for r, q in enumerate(qubits))
            out[t] = out.get(t, 0) + a * m[i, j]
    return {b: a for b, a in out.items() if abs(a) > 1e-14}


# ------------------------------------------------------------------ choice of the engine
class LearnedPlanner:
    """Learns the seconds of each engine of ``planner_a31`` from measurements and names the one with the shortest predicted time among those that can run the circuit."""

    TASK = "counts"

    def __init__(self, *, max_bytes: int = 1 << 28, shots: int = 256):
        self.max_bytes, self.shots, self.models = max_bytes, shots, {}

    @staticmethod
    def _features(c: CircuitIR) -> list[float]:
        n, h = c.n_qubits, cuts(c) or [0]
        spread = _spread_history([x for x in c if x.name != "barrier"], n)[-1] if len(c) else 0.0
        two = sum(len(x.qubits) > 1 for x in c)
        return [1.0, len(c), 1 + two, n, 2.0**n, 2.0 ** max(h), 2.0 ** min(spread, 40), 1.0 + _hard(c), sum(_parts(c)[:1])]

    def _open(self, c: CircuitIR) -> tuple[Any, list[str]]:
        from .planner_a31 import ENGINES, _look, _question
        q = _question(c, self.TASK, shots=self.shots, seed=0, max_bytes=self.max_bytes)
        return q, [k for k, e in ENGINES.items() if self.TASK in e.tasks and not (r := _look(k, q))[0] and r[1] <= self.max_bytes]

    def _seconds(self, c: CircuitIR, engine: str) -> float:
        from .planner_a31 import execute
        return _clock(lambda: execute(c, self.TASK, engine=engine, shots=self.shots, seed=0, max_bytes=self.max_bytes), 2)

    def fit(self, circuits: Sequence[CircuitIR]) -> "LearnedPlanner":
        rows: dict[str, list[tuple[CircuitIR, float]]] = {}
        for c in circuits:
            for e in self._open(c)[1]:
                try:
                    rows.setdefault(e, []).append((c, self._seconds(c, e)))
                except (ResourceLimitExceeded, SansqritError):
                    continue  # this engine reached its limit
        self.models = {e: Forecast(self._features, lambda c: 0.0, kind="power").fit([c for c, _ in r], [t for _, t in r]) for e, r in rows.items() if len(r) >= 6}
        if not self.models:
            raise ValidationError("too few engines could run the training circuits")
        return self

    def predict(self, circuit: CircuitIR) -> dict[str, Any]:
        if not self.models:
            raise ValidationError("call fit first")
        t = time.perf_counter()
        seconds = {e: self.models[e].predict(circuit).value for e in self._open(circuit)[1] if e in self.models}
        if not seconds:
            raise ResourceLimitExceeded("no engine with a model can run this circuit within the limit")
        return {"engine": min(seconds, key=seconds.get), "seconds": seconds, "planning_seconds": time.perf_counter() - t}

    def compare(self, circuits: Sequence[CircuitIR]) -> dict[str, float]:
        """On new circuits: time with the chosen engine divided by the time with the best one, for this planner and for the fixed rules."""
        from .planner_a31 import plan_execution
        learned, fixed, right, right_fixed, share, off = [], [], 0, 0, [], []
        for c in circuits:
            p = self.predict(c)
            f = plan_execution(c, self.TASK, shots=self.shots, max_bytes=self.max_bytes).engine
            real = {}
            for e in {*p["seconds"], f}:
                try:
                    real[e] = self._seconds(c, e)
                except (ResourceLimitExceeded, SansqritError):
                    real[e] = math.inf
            best = min(real, key=real.get)
            learned.append(real[p["engine"]] / real[best])
            fixed.append(real[f] / real[best])
            right, right_fixed = right + (p["engine"] == best), right_fixed + (f == best)
            share.append(p["planning_seconds"] / real[best])
            off += [math.exp(abs(math.log(p["seconds"][e] / t))) for e, t in real.items() if e in p["seconds"] and math.isfinite(t)]
        mean = lambda x: math.exp(float(np.mean(np.log(x)))) if np.isfinite(x).all() else math.inf
        return {"circuits": len(learned), "learned_slowdown": mean(learned), "fixed_slowdown": mean(fixed), "learned_worst": max(learned), "fixed_worst": max(fixed), "learned_right": right / len(learned), "fixed_right": right_fixed / len(fixed), "planning_share": float(np.median(share)), "median_factor": float(np.median(off))}


# ------------------------------------------------------------------ circuits to learn from
def workload(count: int, *, seed: int, qubits: tuple[int, int] = (4, 12), depth: tuple[int, int] = (1, 6)) -> list[CircuitIR]:
    """Circuits of seven sorts in turn: chains, Fourier transforms, layers of random gates, Clifford gates, few T gates, separate groups and long-range pairs."""
    from .quantum.circuit_ir import qft_circuit
    rng, out = np.random.default_rng(seed), []
    for k in range(count):
        n = int(rng.integers(qubits[0], qubits[1] + 1))
        layers = int(rng.integers(depth[0], depth[1] + 1))
        c = CircuitIR(n)
        angle = lambda: [float(rng.uniform(0.1, 6))]
        sort = k % 7
        if sort == 0:
            c.h(0)
            for q in range(n - 1):
                c.cx(q, q + 1)
            for q in range(n):
                c.append("Rz", [q], angle())
        elif sort == 1:
            c = qft_circuit(n)
            c.instructions = [*CircuitIR(n).x(int(rng.integers(n))).h(int(rng.integers(n))), *c.instructions]
        elif sort in (2, 5):
            for d in range(layers):
                for q in range(n):
                    c.append("Ry", [q], angle()).append("Rz", [q], angle())
                for q in range(d % 2, n - 1, 2):
                    if sort == 2 or (q + 1) % 4:
                        c.cx(q, q + 1)
        elif sort in (3, 4):
            for _ in range(4 * n):
                a, b = (int(q) for q in rng.permutation(n)[:2])
                (c.h if rng.random() < 0.5 else c.s)(a)
                if rng.random() < 0.6:
                    c.cx(a, b)
            for q in rng.permutation(n)[:min(n, layers)] if sort == 4 else ():
                c.t(int(q)).h(int(q))
        else:
            for q in range(n // 2):
                c.append("Ry", [q], angle()).cx(q, q + n // 2)
        out.append(c)
    return out


__all__ = ["cuts", "schmidt_ranks", "entropies", "interaction_graph", "treewidth", "product_size", "hit_rate", "measured_hits", "rounding", "will_fit", "QUANTITIES", "Prediction", "Forecast", "LearnedPlanner", "workload"]
