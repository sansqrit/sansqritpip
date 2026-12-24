"""Keeping results: a cache with a memory limit that predicts what is worth keeping, and shared parts of decision diagrams.

    cache = WorkCache(max_bytes=64 << 20, model=calibrate())
    v = cache.get(("state", form), lambda: circuit.statevector(), kind="dense", work=gates * 2**n, tags={"circuit 7"})
    cache.drop("circuit 7")            # everything that was calculated from it

A result is kept only if finding it again is predicted to be faster than calculating it again. When room is needed, the results go
first that save the least time per byte. ``admission_study`` measures this against keeping everything and keeping nothing.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Iterable, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR
from .weighted_dd import DDManager, DDMatrix


def process_bytes() -> int:
    """Memory of this process that is in use now (resident set)."""
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong), *[(k, ctypes.c_size_t) for k in ("peak", "now", "a", "b", "c", "d", "page", "peak_page")]]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        return int(c.now) if kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb) else 0
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def size_of(value: Any, depth: int = 0) -> int:
    """Bytes of arrays, sparse matrices, texts and plain containers of them."""
    if isinstance(value, np.ndarray):
        return value.nbytes + 112
    if hasattr(value, "indptr") and hasattr(value, "data"):
        return value.data.nbytes + value.indices.nbytes + value.indptr.nbytes + 300
    if isinstance(value, Mapping) and depth < 8:
        return sys.getsizeof(value) + sum(size_of(k, depth + 1) + size_of(v, depth + 1) for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)) and depth < 8:
        return sys.getsizeof(value) + sum(size_of(v, depth + 1) for v in value)
    return sys.getsizeof(value)


# ------------------------------------------------------------------ prediction
@dataclass(frozen=True)
class CostModel:
    """Seconds = start + rate · work for each kind of calculation, and the same for finding a result of a given size."""

    rates: Mapping[str, tuple[float, float]]
    lookup: tuple[float, float]

    def seconds(self, kind: str, work: float) -> float | None:
        if kind not in self.rates:
            return None
        a, b = self.rates[kind]
        return a + b * work

    def lookup_seconds(self, size: int) -> float:
        return self.lookup[0] + self.lookup[1] * size

    def to_json(self) -> str:
        return json.dumps({"schema": "sansqrit.cost-model/1", "rates": {k: list(v) for k, v in self.rates.items()}, "lookup": list(self.lookup)})

    @staticmethod
    def from_json(text: str) -> "CostModel":
        try:
            d = json.loads(text)
            pair = lambda v: (float(v[0]), float(v[1]))
            rates, lookup = {str(k): pair(v) for k, v in d["rates"].items()}, pair(d["lookup"])
            if d["schema"] != "sansqrit.cost-model/1" or not all(np.isfinite(x) and x >= 0 for v in (*rates.values(), lookup) for x in v):
                raise ValueError
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            raise ValidationError("this is not a cost model") from exc
        return CostModel(rates, lookup)


def _line(points: Iterable[tuple[float, float]]) -> tuple[float, float]:
    """Start and rate, neither negative, with the smallest relative error."""
    x, y = np.array(list(points), float).T
    w = 1 / np.maximum(y, 1e-9)
    a = np.stack([w, x * w], 1)
    s = np.linalg.lstsq(a, y * w, rcond=None)[0]
    if s[0] < 0:
        s = np.array([0.0, (x * w) @ (y * w) / ((x * w) @ (x * w))])
    elif s[1] < 0:
        s = np.array([w @ (y * w) / (w @ w), 0.0])
    return float(s[0]), float(s[1])


def fit_costs(samples: Mapping[str, Sequence[tuple[float, float]]], lookup: Sequence[tuple[float, float]]) -> CostModel:
    """From measured pairs of work and seconds for each kind, and of bytes and seconds for finding a result."""
    if not samples or any(len(v) < 3 for v in samples.values()) or len(lookup) < 3:
        raise ValidationError("at least three measurements of each kind are needed")
    return CostModel({k: _line(v) for k, v in samples.items()}, _line(lookup))


# ------------------------------------------------------------------ cache
@dataclass
class _Entry:
    value: Any
    size: int
    saves: float
    uses: int
    rank: float
    tags: frozenset


class WorkCache:
    """Results by key. ``max_bytes`` holds for the values; ``max_process_bytes`` also looks at the whole process.

    With a ``model`` and known ``work`` the decision uses predicted seconds, otherwise the measured ones. Arrays are returned read-only.
    """

    def __init__(self, *, max_bytes: int = 64 << 20, max_entries: int = 10_000, model: CostModel | None = None, policy: str = "value", max_process_bytes: int | None = None):
        if type(max_bytes) is not int or type(max_entries) is not int or max_bytes < 0 or max_entries < 1 or policy not in {"value", "recent", "none"}:
            raise ValidationError('give limits and the policy "value", "recent" or "none"')
        self.max_bytes, self.max_entries, self.model, self.policy, self.max_process_bytes = max_bytes, max_entries, model, policy, max_process_bytes
        self._items: dict[Hashable, _Entry] = {}
        self._tags: dict[Hashable, set] = {}
        self._seen: dict[Hashable, int] = {}  # how often a key was asked for, also when it was not kept
        self._lock, self._age, self.bytes = threading.RLock(), 0.0, 0
        self._generation = 0
        self.stats = {"hits": 0, "misses": 0, "kept": 0, "refused": 0, "evicted": 0, "dropped": 0, "peak_bytes": 0}

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._items

    def get(self, key: Hashable, make: Callable[[], Any], *, kind: str = "", work: float | None = None, tags: Iterable[Hashable] = ()) -> Any:
        """The value for ``key``. ``make`` runs outside the lock, so two threads may calculate the same value once each."""
        tags = frozenset(tags)
        with self._lock:
            self._count(key)
            e = self._items.get(key)
            if e is not None:
                self.stats["hits"] += 1
                e.uses += 1
                e.rank = self._rank(e)
                return e.value
            self.stats["misses"] += 1
            generation = self._generation
        start = time.perf_counter()
        value = _frozen(make())
        spent = time.perf_counter() - start
        with self._lock:
            if generation == self._generation:  # a result that began before something was dropped may be stale
                self._keep(key, value, spent, kind, work, tags)
        return value

    def wanted(self, kind: str, work: float, content_bytes: int = 0) -> bool:
        """Is it worth making a key at all? Reading the input for a key takes time too, which cheap calculations never win back."""
        predicted = self.model.seconds(kind, work) if self.model else None
        return self.policy != "none" and (self.policy == "recent" or predicted is None or predicted > 2 * (self.model.lookup_seconds(content_bytes) + self.model.lookup[0]))

    def _count(self, key: Hashable) -> None:
        self._seen[key] = self._seen.get(key, 0) + 1
        if len(self._seen) > 8 * self.max_entries + 1000:
            self._seen = {k: v // 2 for k, v in self._seen.items() if v > 1}

    def _rank(self, e: _Entry) -> float:
        self._age += 0 if self.policy == "value" else 1
        return self._age + (e.uses * e.saves / max(e.size, 1) if self.policy == "value" else 0)

    def _keep(self, key, value, spent, kind, work, tags) -> None:
        size = size_of(value)
        predicted = self.model.seconds(kind, work) if self.model and work is not None else None
        saves = (spent if predicted is None else predicted) - (self.model.lookup_seconds(size) if self.model else 0.0)
        if self.policy == "none" or size > self.max_bytes or key in self._items or self.policy == "value" and saves <= 0:
            self.stats["refused"] += 1
            return
        e = _Entry(value, size, saves, self._seen.get(key, 1), 0.0, tags)
        e.rank = self._rank(e)
        room, count, out = self.max_bytes - self.bytes - size, len(self._items) + 1 - self.max_entries, []
        if room < 0 or count > 0:
            for k, x in sorted(self._items.items(), key=lambda p: p[1].rank):
                if room >= 0 and count <= 0:
                    break
                if self.policy == "value" and x.rank > e.rank:
                    self.stats["refused"] += 1
                    return  # what is there is worth more
                out.append(k)
                room, count = room + x.size, count - 1
        for k in out:
            if self.policy == "value":
                self._age = max(self._age, self._items[k].rank)
            self._remove(k)
            self.stats["evicted"] += 1
        self._items[key] = e
        self.bytes += size
        for t in tags:
            self._tags.setdefault(t, set()).add(key)
        self.stats["kept"] += 1
        self.stats["peak_bytes"] = max(self.stats["peak_bytes"], self.bytes)
        if self.max_process_bytes is not None and process_bytes() > self.max_process_bytes:
            for k, _ in sorted(self._items.items(), key=lambda p: p[1].rank)[:max(1, len(self._items) // 2)]:
                self._remove(k)
                self.stats["evicted"] += 1

    def _remove(self, key: Hashable) -> None:
        e = self._items.pop(key)
        self.bytes -= e.size
        for t in e.tags:
            self._tags[t].discard(key)
            if not self._tags[t]:
                del self._tags[t]

    def drop(self, *tags: Hashable) -> int:
        """Forget every result with one of these tags, and results that are being calculated now."""
        with self._lock:
            keys = set().union(*(self._tags.get(t, ()) for t in tags), set())
            for k in keys:
                self._remove(k)
            self._generation += 1
            self.stats["dropped"] += len(keys)
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self.stats["dropped"] += len(self._items)
            self._items.clear()
            self._tags.clear()
            self._generation, self.bytes = self._generation + 1, 0


def _frozen(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.base is not None or not value.flags.owndata:
            value = value.copy()
        value.setflags(write=False)
    elif hasattr(value, "indptr") and hasattr(value, "data"):
        for a in (value.data, value.indices, value.indptr):
            a.setflags(write=False)
    return value


# ------------------------------------------------------------------ calibration and study
def _key(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
        h.update(b"\0")
    return h.hexdigest()


def _dense_task(n: int, layers: int, seed: int):
    rng, c = np.random.default_rng([n, layers, seed]), CircuitIR(n)
    for _ in range(layers):
        for q in range(n):
            c.append("Ry", [q], [float(rng.uniform(0, 3))])
        for q in range(n - 1):
            c.cx(q, q + 1)
    return {"kind": "dense", "work": float(len(c) << n), "make": c.statevector, "content": (c.to_dict(),)}


def _sparse_task(n: int, density: float, seed: int):
    import scipy.sparse as sp
    a = sp.random(n, n, density=density, random_state=np.random.default_rng([n, seed]), format="csr")
    a.sort_indices()
    products = float(np.diff(a.indptr)[a.indices].sum())
    return {"kind": "sparse", "work": products + n, "make": lambda: a @ a, "content": (a.indptr, a.indices, a.data)}


def _eigen_task(n: int, seed: int):
    a = np.random.default_rng([n, seed]).normal(size=(n, n))
    return {"kind": "eigen", "work": float(n) ** 3, "make": lambda: np.linalg.eigh(a + a.T)[1], "content": (a,)}


def study_tasks(part: str) -> list[dict[str, Any]]:
    """Three kinds of calculation. The sizes of "learn" and "test" are different."""
    if part not in {"learn", "test"}:
        raise ValidationError('part is "learn" or "test"')
    k = 0 if part == "learn" else 1
    return ([_dense_task(n + k, layers, k) for n in (5, 8, 11) for layers in (1, 3)] + [_sparse_task(n + 100 * k, d, k) for n in (200, 800, 1500) for d in (0.002, 0.006)] + [_eigen_task(n + 15 * k, k) for n in (10, 40, 90, 160)])


def _seconds(f: Callable[[], Any], repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - start)
    return best


def calibrate(tasks: Sequence[Mapping[str, Any]] | None = None) -> CostModel:
    """Measure this computer: some calculations of each kind, and the time to find results of several sizes again."""
    samples: dict[str, list[tuple[float, float]]] = {}
    for t in study_tasks("learn") if tasks is None else tasks:
        samples.setdefault(t["kind"], []).append((t["work"], _seconds(t["make"])))
    lookup = []
    for n in (10, 1000, 30_000, 300_000):
        a, box = np.ones(n), WorkCache(policy="recent")
        box.get(_key(a), lambda: a)
        lookup.append((float(a.nbytes), _seconds(lambda: box.get(_key(a), lambda: a))))
    return fit_costs(samples, lookup)


def admission_study(*, requests: int = 300, max_bytes: int = 1 << 20, seed: int = 0) -> dict[str, Any]:
    """Real calculations of sizes the model has not seen, in an order with many repeats and in one with none.

    Reports seconds, hits and largest memory for no cache, for keeping the most recent results, and for the predicted value.
    Seconds include the time for the keys, which are made from the whole input.
    """
    model, tasks, rng = calibrate(), study_tasks("test"), np.random.default_rng(seed)
    measured = [_seconds(t["make"]) for t in tasks]
    error = [abs(model.seconds(t["kind"], t["work"]) - s) / s for t, s in zip(tasks, measured)]
    weight = 1 / np.arange(1, len(tasks) + 1)
    order = rng.permutation(len(tasks))
    often = [("same", int(order[k])) for k in rng.choice(len(tasks), requests, p=weight / weight.sum())]
    never = [(f"once {k}", k % len(tasks)) for k in range(min(requests, 5 * len(tasks)))]
    out: dict[str, Any] = {"model": json.loads(model.to_json()), "median_relative_error": float(np.median(error)), "runs": {}}
    for title, trace in (("repeats", often), ("no repeats", never)):
        # the policies take turns at every request, so that whatever slows the computer down meets all of them
        boxes = {policy: WorkCache(max_bytes=max_bytes, model=model, policy=policy) for policy in ("none", "recent", "value")}
        spent, turns = dict.fromkeys(boxes, 0.0), list(boxes)
        for name, k in trace:
            t = tasks[k]
            turns.append(turns.pop(0))
            for policy in turns:
                box, start = boxes[policy], time.perf_counter()
                if policy == "none" or not box.wanted(t["kind"], t["work"], size_of(t["content"])):
                    t["make"]()
                else:
                    box.get((name, _key(*t["content"])), t["make"], kind=t["kind"], work=t["work"])
                spent[policy] += time.perf_counter() - start
        for policy, box in boxes.items():
            out["runs"][title, policy] = {"seconds": spent[policy], **box.stats}
    return out


# ------------------------------------------------------------------ decision diagrams
class SubgraphCache:
    """Matrices of circuits as decision diagrams that share parts across circuits and calls.

    Kept are the diagrams of single gates, the products of the first k gates of each circuit, and the products and sums of nodes.
    A key contains everything a result depends on: gates with their angles, the order of the qubits and the number type.
    """

    def __init__(self, n_qubits: int, *, order: Sequence[int] | None = None, dtype: str = "complex128", max_nodes: int = 200_000, max_results: int = 5000):
        if type(n_qubits) is not int or not 1 <= n_qubits <= 100 or type(max_results) is not int or max_results < 1:
            raise ValidationError("give 1 to 100 qubits and a positive limit")
        self.n, self.max_nodes, self.max_results = n_qubits, max_nodes, max_results
        self.stats = {"gates_multiplied": 0, "gates_reused": 0, "node_products_reused": 0, "restarts": 0}
        self._set(order, dtype)

    def _set(self, order, dtype) -> None:
        order = tuple(range(self.n)) if order is None else tuple(order)
        if sorted(order) != list(range(self.n)) or dtype not in {"complex128", "complex64"}:
            raise ValidationError('order names every qubit once; dtype is "complex128" or "complex64"')
        self.order, self.dtype = order, dtype
        self._restart()

    def _restart(self) -> None:
        self._dd = _Kept(max_nodes=self.max_nodes, max_work=10_000_000, single=self.dtype == "complex64")
        self._results: dict[str, DDMatrix] = {}
        self._gates: dict[str, DDMatrix] = {}

    def change(self, *, order: Sequence[int] | None = None, dtype: str | None = None) -> None:
        """Another order or number type. Nothing that was calculated before is used again."""
        self._set(self.order if order is None else order, dtype or self.dtype)

    def matrix(self, circuit: CircuitIR) -> DDMatrix:
        """The matrix of the gates, with qubit ``order[k]`` at bit k."""
        from .quantum.simulator import instruction_matrix
        if circuit.n_qubits != self.n or any(not i.is_gate and i.name != "barrier" or i.condition is not None for i in circuit) or not circuit.is_bound():
            raise ValidationError(f"a circuit of gates on {self.n} qubits with numbers for all angles is needed")
        place = {q: k for k, q in enumerate(self.order)}
        steps, key, keys = [], _key(self.n, self.order, self.dtype, float(circuit.global_phase)), []
        for i in circuit:
            if i.name != "barrier":
                m = np.asarray(instruction_matrix(i))
                g = _key(m, tuple(place[q] for q in i.qubits))
                key = _key(key, g)
                steps.append((g, m, tuple(place[q] for q in i.qubits)))
                keys.append(key)
        for attempt in (0, 1):
            try:
                return self._run(steps, keys, complex(np.exp(1j * circuit.global_phase)))
            except ResourceLimitExceeded:
                if attempt or not self._results:
                    raise
                self._restart()  # too many nodes of earlier circuits; try once with an empty table
                self.stats["restarts"] += 1
        raise AssertionError

    def _run(self, steps, keys, phase) -> DDMatrix:
        dd = self._dd
        at = next((k + 1 for k in range(len(keys) - 1, -1, -1) if keys[k] in self._results), 0)
        out = self._results[keys[at - 1]] if at else dd.identity(self.n).scale(phase)
        self.stats["gates_reused"] += at
        before = dd.stats["multiply_hits"]
        for (g, m, wires), key in list(zip(steps, keys))[at:]:
            if g not in self._gates:
                self._gates[g] = dd.embed(self.n, m, wires)
            out = dd.multiply(self._gates[g], out)
            self.stats["gates_multiplied"] += 1
            if len(self._results) >= self.max_results:
                self._results.pop(next(iter(self._results)))
            self._results[key] = out
        self.stats["node_products_reused"] += dd.stats["multiply_hits"] - before
        return out


class _Kept(DDManager):
    """A manager that keeps its tables of products and sums between operations. Nodes are never renumbered, so entries stay true."""

    def __init__(self, *, single: bool, **limits: Any):
        super().__init__(**limits)
        self._single = single

    def _begin(self) -> None:
        self._work = 0
        if len(self._mul) + len(self._sum) > 4 * self.max_nodes:
            self._mul.clear()
            self._sum.clear()

    def _make(self, level, children):
        if self._single:
            children = tuple((i, complex(np.complex64(w))) for i, w in children)
        return super()._make(level, children)


__all__ = ["process_bytes", "size_of", "CostModel", "fit_costs", "WorkCache", "calibrate", "study_tasks", "admission_study", "SubgraphCache"]
