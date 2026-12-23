"""Learned choices next to simple rules, and circuits whose parameters are swept many times.

What is learned: which simulator to use, the order of a tensor contraction, and what a cache should keep. Each learned choice is
tested on work it has not seen, next to the usual rule and to the best possible choice. A wrong prediction can cost time only: limits
on memory and on the kind of circuit are checked by exact formulas, never by the learned part.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import time
from collections import OrderedDict
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import autodiff_a28 as ad
from .autodiff_a28 import Var, minimise, pullback
from .errors import ResourceLimitExceeded, ValidationError
from .learn_a24 import _GATES, Model, Turn
from .lower_a27 import lower
from .quantum.circuit_ir import CircuitIR
from .study_a28 import mlp


# ------------------------------------------------------------------ which simulator
_CLIFFORD = {"I", "X", "Y", "Z", "H", "S", "Sdg", "SX", "SXdg", "CNOT", "CZ", "SWAP"}
_MOVES = {"I", "X", "Y", "Z", "S", "Sdg", "T", "Tdg", "Phase", "Rz", "CNOT", "CX", "CZ", "CY", "SWAP", "CCX", "Toffoli", "CCZ", "CP", "CRz", "RZZ", "MCX", "MCZ", "CSWAP", "Fredkin"}


def _dense(c):
    p = np.abs(np.asarray(c.statevector())) ** 2
    index = np.arange(len(p))
    return np.array([p @ (1.0 - 2 * (index >> q & 1)) for q in range(c.n_qubits)])


def _basis(c):
    s, _ = lower(c).run()
    out = np.zeros(c.n_qubits)
    for k, a in s.items():
        p = abs(a) ** 2
        out += [p * (1 - 2 * (k >> q & 1)) for q in range(c.n_qubits)]
    return out


def _tableau(c):
    from .stabilizer import StabilizerEngine
    e = StabilizerEngine(c.n_qubits, seed=0)
    for i in c.instructions:
        e.apply(i.name, *i.qubits)
    return np.array([0.0 if any(x >> q & 1 for x in e.x[c.n_qubits:]) else 1.0 - 2 * e.measure(q, collapse=False) for q in range(c.n_qubits)])


ROUTES: dict[str, Callable] = {"dense": _dense, "basis states": _basis, "stabilizer": _tableau}


def describe(circuit: CircuitIR) -> dict[str, float]:
    """Numbers that are known before a run: size, kinds of gates and the largest possible number of basis states."""
    if any(not i.is_gate or i.condition for i in circuit) or not circuit.is_bound():
        raise ValidationError("a circuit of gates with numbers as parameters is needed")
    n, names = circuit.n_qubits, [i.name for i in circuit]
    branch = {q for i in circuit if i.name not in _MOVES for q in i.qubits}
    support, log2 = 1, 0
    for i in circuit:
        if i.name not in _MOVES:
            log2 = min(n, log2 + len(i.qubits))
        support += 1 << min(log2, 60)
    return {"qubits": n, "gates": len(names), "clifford": all(x in _CLIFFORD for x in names), "branching_gates": sum(x not in _MOVES for x in names), "branching_qubits": len(branch), "log2_support": min(log2, n), "log2_work": math.log2(support)}


class SimulatorChooser:
    """Learns the time of each route from runs on this computer and takes the fastest one that is allowed.

    Allowed means: the kind of circuit fits and the exact forecast of memory is below ``max_bytes``. The learned part only orders what is allowed.
    """

    def __init__(self, *, max_bytes: int = 1 << 30, routes: Mapping[str, Callable] | None = None):
        self.max_bytes, self.routes, self.parts, self.runs = max_bytes, dict(routes or ROUTES), {}, []

    def memory(self, route: str, d: Mapping[str, float]) -> int:
        """Bytes in the worst case; dense includes one copy per step, basis states a Python entry for each amplitude."""
        n = int(d["qubits"])
        return {"dense": 48 << n, "basis states": 400 << int(d["log2_support"]), "stabilizer": 200 * n + n * n}[route]

    def allowed(self, d: Mapping[str, float]) -> dict[str, str]:
        """An empty text means allowed, else the reason."""
        out = {}
        for r in self.routes:
            need = self.memory(r, d)
            out[r] = "the circuit has gates outside the Clifford group" if r == "stabilizer" and not d["clifford"] else f"needs up to {need:,} bytes, {self.max_bytes:,} are allowed" if need > self.max_bytes else ""
        return out

    @staticmethod
    def _row(d):
        return np.array([d["qubits"] / 10, math.log2(1 + d["gates"]) / 5, d["log2_support"] / 10, d["log2_work"] / 10, math.log2(1 + d["qubits"] * d["gates"]) / 10, d["qubits"] / 10 * (d["qubits"] > 10)])

    def learn(self, circuits: Sequence[CircuitIR], *, repeats: int = 3, steps: int = 400, seed: int = 0) -> dict[str, Any]:
        """Runs every allowed route on each circuit and fits the logarithm of its time. One part in four is kept to choose the size of the network."""
        for c in circuits:
            d = describe(c)
            for r, why in self.allowed(d).items():
                if not why:
                    times = []
                    for _ in range(repeats):
                        t = time.perf_counter()
                        self.routes[r](c)
                        times.append(time.perf_counter() - t)
                    self.runs.append((r, d, min(times)))
        return self.fit(steps=steps, seed=seed)

    def fit(self, *, steps: int = 400, seed: int = 0) -> dict[str, Any]:
        report = {}
        for r in self.routes:
            x = np.array([self._row(d) for q, d, _ in self.runs if q == r])
            y = np.array([math.log(max(t, 1e-7)) for q, _, t in self.runs if q == r])
            if len(y) < 8:
                raise ValidationError(f"{r} has only {len(y)} runs; at least 8 are needed")
            check = np.arange(len(y)) % 4 == 3
            best = None
            for hidden in (0, 4, 8):
                p, f, net = self._train(x[~check], y[~check], hidden, steps, seed)
                error = float(np.sqrt(np.mean((f(x[check]) - y[check]) ** 2)))
                if best is None or error < best[0]:
                    best = error, hidden
            p, f, net = self._train(x, y, best[1], steps, seed)
            self.parts[r] = f
            report[r] = {"runs": len(y), "hidden_units": best[1], "typical_factor": math.exp(best[0])}
        return report

    @staticmethod
    def _train(x, y, hidden, steps, seed):
        mean = y.mean()
        if hidden == 0:
            a = np.column_stack([np.ones(len(x)), x])
            w = np.linalg.solve(a.T @ a + 1e-3 * np.eye(a.shape[1]), a.T @ y)
            return w, lambda z: np.column_stack([np.ones(len(z)), z]) @ w, None
        net = mlp(x.shape[1], hidden)
        p, _ = minimise(net.loss(x, y - mean, "regression"), net.start(seed), steps=steps, rate=0.03, decay=0.01)
        return p, lambda z: net.forward([Var(v) for v in p], z).value + mean, net

    def choose(self, circuit: CircuitIR) -> dict[str, Any]:
        d = describe(circuit)
        why = self.allowed(d)
        fine = [r for r, w in why.items() if not w]
        if not fine:
            raise ResourceLimitExceeded("no route is allowed: " + "; ".join(f"{r}: {w}" for r, w in why.items()))
        if not self.parts:
            raise ValidationError("learn from some circuits first")
        seconds = {r: float(math.exp(np.clip(self.parts[r](self._row(d)[None])[0], -20, 20))) for r in fine}
        best = min(seconds, key=seconds.get)
        return {"route": best, "expected_seconds": seconds, "bytes_at_most": self.memory(best, d), "refused": {r: w for r, w in why.items() if w}, "circuit": d}

    def run(self, circuit: CircuitIR) -> tuple[np.ndarray, dict[str, Any]]:
        """<Z> of every qubit, exact, by the chosen route."""
        r = self.choose(circuit)
        t = time.perf_counter()
        out = self.routes[r["route"]](circuit)
        return out, {**r, "seconds": time.perf_counter() - t}

    def rule(self, circuit: CircuitIR) -> str:
        """The usual rule: stabilizer if possible, dense up to 16 qubits, else basis states."""
        d = describe(circuit)
        why = self.allowed(d)
        for r in (["stabilizer"] if d["clifford"] else []) + (["dense", "basis states"] if d["qubits"] <= 16 else ["basis states", "dense"]):
            if r in why and not why[r]:
                return r
        raise ResourceLimitExceeded("no route is allowed")

    def evaluate(self, circuits: Sequence[CircuitIR], *, repeats: int = 3) -> dict[str, Any]:
        """Real times of all allowed routes on new circuits: the learned choice, the rule and the best choice. All routes must agree."""
        rows = []
        for c in circuits:
            choice, times, outs = self.choose(c), {}, []
            for r in choice["expected_seconds"]:
                t = []
                for _ in range(repeats):
                    s = time.perf_counter()
                    out = self.routes[r](c)
                    t.append(time.perf_counter() - s)
                times[r] = min(t); outs.append(out)
            if any(np.abs(o - outs[0]).max() > 1e-9 for o in outs):
                raise ValidationError("two routes gave different results")  # pragma: no cover - a defect, never expected
            rows.append({"learned": times[choice["route"]], "rule": times[self.rule(c)], "best": min(times.values()), "route": choice["route"], "error_factor": math.exp(abs(math.log(max(times[choice["route"]], 1e-7) / choice["expected_seconds"][choice["route"]])))})
        total = lambda k: float(sum(r[k] for r in rows))
        return {"seconds": {k: total(k) for k in ("learned", "rule", "best")}, "learned_picked_best": float(np.mean([r["learned"] <= 1.1 * r["best"] for r in rows])), "rule_picked_best": float(np.mean([r["rule"] <= 1.1 * r["best"] for r in rows])), "median_error_factor": float(np.median([r["error_factor"] for r in rows])), "rows": rows}


# ------------------------------------------------------------------ contraction order
class Network:
    """Tensors as sets of index names; ``size`` gives the length of each index and ``open`` the ones that stay."""

    def __init__(self, tensors: Sequence[str], size: Mapping[str, int], open: str = ""):
        self.tensors, self.size, self.open = [frozenset(t) for t in tensors], dict(size), frozenset(open)
        if len(self.tensors) < 2 or any(len(t) != len(set(t)) for t in tensors) or any(i not in self.size or self.size[i] < 1 for t in tensors for i in t) or any(sum(i in t for t in self.tensors) + (i in self.open) > 2 for i in self.size):
            raise ValidationError("need two or more tensors, sizes for all indices, and each index in at most two places")

    def _cells(self, t) -> float:
        return float(math.prod(self.size[i] for i in t))

    def cost(self, order: Sequence[tuple[int, int]]) -> dict[str, float]:
        """Multiplications and the largest tensor of an order. Every pair names two living tensors; the result gets the next number."""
        live, work, peak, new = dict(enumerate(self.tensors)), 0.0, max(map(self._cells, self.tensors)), len(self.tensors)
        for a, b in order:
            if a == b or a not in live or b not in live:
                raise ValidationError(f"({a}, {b}) is not possible")
            x, y = live.pop(a), live.pop(b)
            work += self._cells(x | y)
            live[new] = self._join(x, y)
            peak = max(peak, self._cells(live[new]))
            new += 1
        if len(live) != 1:
            raise ValidationError("the order leaves more than one tensor")
        return {"multiplications": work, "largest": peak}

    def _join(self, a, b):
        return (a ^ b) | (a & b & self.open)

    def contract(self, arrays: Sequence[np.ndarray], order: Sequence[tuple[int, int]]) -> np.ndarray:
        """The result with the open indices in alphabetical order. ``arrays`` have their axes in alphabetical order."""
        live = {k: ("".join(sorted(t)), np.asarray(a)) for k, (t, a) in enumerate(zip(self.tensors, arrays))}
        new = len(live)
        for a, b in order:
            (x, u), (y, v) = live.pop(a), live.pop(b)
            z = "".join(sorted(self._join(frozenset(x), frozenset(y))))
            live[new] = z, np.einsum(f"{x},{y}->{z}", u, v)
            new += 1
        return next(iter(live.values()))[1]

    def features(self, x, y, live) -> np.ndarray:
        a, b, c = self._cells(x), self._cells(y), self._cells(self._join(x, y))
        l = lambda v: math.log2(v) / 10
        return np.array([l(c), l(a) + l(b), l(self._cells(x | y)), l(max(a, b)), float(not x & y), c > max(a, b), len(self._join(x, y)) / 10, sum(bool(t & (x | y)) for t in live) / 10])

    def best(self) -> tuple[list[tuple[int, int]], float]:
        """The cheapest order, by going through all subsets; up to 12 tensors."""
        n = len(self.tensors)
        if n > 12:
            raise ResourceLimitExceeded("the search over all orders ends at 12 tensors")
        out = {}
        for s in range(1, 1 << n):
            inside = [k for k in range(n) if s >> k & 1]
            seen: dict[str, int] = {}
            for k in inside:
                for i in self.tensors[k]:
                    seen[i] = seen.get(i, 0) + 1
            out[s] = frozenset(i for i, c in seen.items() if c == 1 or i in self.open)
        cost, how = {1 << k: 0.0 for k in range(n)}, {}
        for s in sorted(range(1, 1 << n), key=lambda v: bin(v).count("1")):
            if s in cost:
                continue
            low, best = s & -s, None
            rest = s ^ low
            sub = rest
            while sub:  # sub is the part without the lowest tensor
                a, b = s ^ sub, sub
                v = cost[a] + cost[b] + self._cells(out[a] | out[b])
                if best is None or v < best[0]:
                    best = v, a, b
                sub = (sub - 1) & rest
            cost[s], how[s] = best[0], best[1:]
        order, new = [], [n]

        def walk(s):
            if s not in how:
                return s.bit_length() - 1
            a, b = walk(how[s][0]), walk(how[s][1])
            order.append((a, b))
            new[0] += 1
            return new[0] - 1
        walk((1 << n) - 1)
        return order, cost[(1 << n) - 1]


class OrderLearner:
    """Scores each possible next pair; trained to repeat the choices of the best orders of small networks, then used on larger ones."""

    def __init__(self, *, hidden: int = 8):
        self.net, self.parameters = mlp(8, hidden), None

    def loss(self, networks: Sequence[Network]) -> Callable[..., Var]:
        rows, starts, good = [], [], []
        for net in networks:
            order, _ = net.best()
            after = {frozenset((a, b)): n + len(net.tensors) for n, (a, b) in enumerate(order)}
            live = dict(enumerate(net.tensors))
            while len(live) > 1:
                pairs = list(itertools.combinations(sorted(live), 2))
                starts.append(len(rows))
                best = [frozenset(p) in after for p in pairs]  # every contraction of the best order whose parts exist
                for (a, b), g in zip(pairs, best):
                    rows.append(net.features(live[a], live[b], live.values())); good.append(g)
                a, b = pairs[best.index(True)]
                live[after[frozenset((a, b))]] = net._join(live.pop(a), live.pop(b))
        x, good = np.array(rows, dtype=float), np.array(good, dtype=float)
        group = np.zeros((len(starts), len(rows)))
        for k, s in enumerate(starts):
            group[k, s:(starts + [len(rows)])[k + 1]] = 1

        def f(*p):
            score = self.net.forward(p, x)
            e = ad.exp(score - score.value.max())
            both = lambda v: (Var(group) @ v.reshape(-1, 1))
            return -(ad.log(both(e * good)) - ad.log(both(e))).mean()
        return f

    def learn(self, networks: Sequence[Network], *, steps: int = 300, seed: int = 0) -> list[float]:
        self.parameters, losses = minimise(self.loss(networks), self.net.start(seed), steps=steps, rate=0.03)
        return losses

    def order(self, net: Network) -> list[tuple[int, int]]:
        """The learned order, or the greedy one if its known cost is lower: the cost is a formula, so checking it is free."""
        if self.parameters is None:
            raise ValidationError("learn first")
        p = [Var(v) for v in self.parameters]
        return min((_follow(net, lambda f: -self.net.forward(p, f).value), greedy_order(net)), key=lambda o: net.cost(o)["multiplications"])

    def raw_order(self, net: Network) -> list[tuple[int, int]]:
        p = [Var(v) for v in self.parameters]
        return _follow(net, lambda f: -self.net.forward(p, f).value)


def _follow(net: Network, score: Callable[[np.ndarray], np.ndarray]) -> list[tuple[int, int]]:
    live, order, new = dict(enumerate(net.tensors)), [], len(net.tensors)
    while len(live) > 1:
        pairs = list(itertools.combinations(sorted(live), 2))
        a, b = pairs[int(np.argmin(score(np.array([net.features(live[a], live[b], live.values()) for a, b in pairs], dtype=float))))]
        live[new] = net._join(live.pop(a), live.pop(b))
        order.append((a, b)); new += 1
    return order


def greedy_order(net: Network) -> list[tuple[int, int]]:
    """The usual rule: the pair whose result is smallest compared with its parts; pairs without a common index last."""
    return _follow(net, lambda f: 2 ** (10 * f[:, 0]) - 2 ** (10 * f[:, 3]) - 2 ** (10 * (f[:, 1] - f[:, 3])) + 1e30 * f[:, 4])


def random_network(tensors: int, *, degree: float = 3.0, sizes: Sequence[int] = (2, 3, 4), open: int = 0, seed: int = 0) -> Network:
    """A connected random network."""
    rng = np.random.default_rng(seed)
    letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    edges = {(int(rng.integers(k)), k) for k in range(1, tensors)}
    while len(edges) < min(round(tensors * degree / 2), tensors * (tensors - 1) // 2):
        a, b = sorted(rng.choice(tensors, 2, replace=False).tolist())
        edges.add((a, b))
    if len(edges) + open > len(letters):
        raise ResourceLimitExceeded("at most 52 indices")
    out = [""] * tensors
    for i, (a, b) in zip(letters, sorted(edges)):
        out[a] += i; out[b] += i
    free = letters[len(edges):len(edges) + open]
    for i in free:
        out[int(rng.integers(tensors))] += i
    return Network(out, {i: int(rng.choice(sizes)) for i in letters[:len(edges) + open]}, free)


# ------------------------------------------------------------------ what a cache keeps
def replay(trace: Sequence[tuple[Any, int, float]], capacity: int, policy: str | Callable[[np.ndarray], float] = "lru") -> dict[str, float]:
    """Play back requests (name, bytes, seconds to build) on a cache of ``capacity`` bytes.

    Policies: ``lru`` keeps everything, ``dual`` (greedy dual size) weighs seconds per byte, ``best`` knows the future (not possible in practice, a
    yardstick for equal sizes), or a function of the features of a request that gives the value of keeping it.
    """
    if capacity < 1 or not trace:
        raise ValidationError("a positive capacity and at least one request")
    kept: OrderedDict = OrderedDict()
    used, saved, hits, clock, seen = 0, 0.0, 0, 0.0, {}
    later: dict[Any, list[int]] = {}
    for k, (name, _, _) in enumerate(trace):
        later.setdefault(name, []).append(k)
    for k, (name, size, seconds) in enumerate(trace):
        later[name].pop(0)
        f = _request(k, name, size, seconds, seen)
        seen[name] = (seen.get(name, (0, 0))[0] + 1, k)
        value = clock + seconds / size if policy == "dual" else -(later[name][0] if later[name] else math.inf) if policy == "best" else k if policy == "lru" else float(policy(f))
        if name in kept:
            hits += 1; saved += seconds
            kept[name] = (kept[name][0], value)
            continue
        if size > capacity:
            continue
        leave = []
        room = capacity - used
        for other, (s, v) in sorted(kept.items(), key=lambda i: i[1][1]):
            if room >= size:
                break
            leave.append((other, s, v)); room += s
        if policy not in ("lru", "dual") and (value == -math.inf or leave and max(v for _, _, v in leave) >= value):
            continue  # what is there is worth more
        for other, s, v in leave:
            del kept[other]
            used -= s
            if policy == "dual":
                clock = max(clock, v)
        kept[name] = (size, value)
        used += size
    total = sum(s for _, _, s in trace)
    return {"hit_rate": hits / len(trace), "seconds_saved": saved, "share_saved": saved / total if total else 0.0}


def _request(k, name, size, seconds, seen) -> np.ndarray:
    count, last = seen.get(name, (0, None))
    return np.array([math.log2(size) / 10, math.log10(max(seconds, 1e-9)) / 5, math.log2(1 + count) / 3, 1.0 if last is None else math.log2(k - last + 1) / 10, float(last is None)])


class KeepLearner:
    """Predicts from past requests whether an entry is asked for again within ``horizon`` requests; its value is that chance times seconds per byte."""

    def __init__(self, *, horizon: int = 200, hidden: int = 6):
        self.horizon, self.net, self.parameters = horizon, mlp(5, hidden), None

    def examples(self, trace) -> tuple[np.ndarray, np.ndarray]:
        x, y, seen, places = [], [], {}, {}
        for k, (name, _, _) in enumerate(trace):
            places.setdefault(name, []).append(k)
        for k, (name, size, seconds) in enumerate(trace[: len(trace) - self.horizon]):  # the last ones have no known answer yet
            places[name].pop(0)
            x.append(_request(k, name, size, seconds, seen))
            seen[name] = (seen.get(name, (0, 0))[0] + 1, k)
            y.append(float(bool(places[name]) and places[name][0] - k <= self.horizon))
        if not x or len(set(y)) < 2:
            raise ValidationError("the trace is too short or has no pattern to learn")
        return np.array(x), np.array(y)

    def learn(self, trace, *, steps: int = 300, seed: int = 0) -> list[float]:
        x, y = self.examples(trace)
        self.parameters, losses = minimise(self.net.loss(x, y, "classification"), self.net.start(seed), steps=steps, rate=0.03)
        w = self.parameters
        self._plain = lambda f: 1 / (1 + math.exp(-float((np.tanh(f @ w[0] + w[1]) @ w[2])[0] + w[3][0])))
        return losses

    @classmethod
    def tuned(cls, trace, capacity: int, *, horizons: Sequence[int] | None = None, steps: int = 300, seed: int = 0) -> "KeepLearner":
        """Chooses ``horizon`` by the time saved on the last third of the past requests, then learns from all of them."""
        cut, best = 2 * len(trace) // 3, None
        if horizons is None:  # the distances after which past requests came back
            last, gaps = {}, []
            for k, (name, _, _) in enumerate(trace[:cut]):
                gaps += [k - last[name]] if name in last else []
                last[name] = k
            horizons = sorted({max(1, int(np.quantile(gaps, q))) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}) if gaps else []
        for h in horizons:
            k = cls(horizon=h)
            try:
                k.learn(trace[:cut], steps=steps, seed=seed)
            except ValidationError:  # within this horizon everything or nothing returns
                continue
            saved = replay(trace[cut:], capacity, k.value)["seconds_saved"]
            if best is None or saved > best[0]:
                best = saved, h
        if best is None:
            raise ValidationError("no horizon shows a pattern in these requests")
        k = cls(horizon=best[1])
        k.learn(trace, steps=steps, seed=seed)
        return k

    def value(self, f: np.ndarray) -> float:
        if self.parameters is None:
            raise ValidationError("learn first")
        return self._plain(f) * 10 ** (5 * f[1]) / 2 ** (10 * f[0])


# ------------------------------------------------------------------ smaller circuits with the same derivatives
def _letters(t: Turn) -> dict[int, str]:
    if t.gate == "CZ":
        return dict.fromkeys(t.qubits, "Z")
    if t.gate == "CNOT":
        return {t.qubits[0]: "Z", t.qubits[1]: "X"}
    return {q: "Z" if p == "P" else p for q, p in zip(t.qubits, _GATES[t.gate])}


def _commute(a: Turn, b: Turn) -> bool:
    x, y = _letters(a), _letters(b)
    return all(x[q] == y[q] for q in x.keys() & y.keys())


class CompiledModel:
    """A shorter model with the same output for every weight. ``matrix`` turns the old weights into the new ones, so derivatives go back exactly."""

    def __init__(self, source: Model, model: Model, matrix: np.ndarray, seconds: float):
        self.source, self.model, self.matrix, self.compile_seconds = source, model, matrix, seconds

    def predict(self, x, w, **options) -> np.ndarray:
        return self.model.predict(x, self.matrix @ np.asarray(w, dtype=float), **options)

    def gradient(self, x, w, diagonal) -> np.ndarray:
        return self.matrix.T @ self.model.gradient(x, self.matrix @ np.asarray(w, dtype=float), diagonal)

    def report(self) -> dict[str, Any]:
        count = lambda m: {"gates": len(m.turns), "two_qubit": sum(len(t.qubits) == 2 for t in m.turns), "weights": m.n_weights, "shifted_circuits": sum(4 if t.gate.startswith("CR") else 2 for t in m.turns if t.bias is not None or t.scale is not None)}
        return {"before": count(self.source), "after": count(self.model), "compile_seconds": self.compile_seconds}


def compile_model(model: Model) -> CompiledModel:
    """Join turns about the same axis, remove pairs of CZ or CNOT, and drop what the start |0...0> or the measured <Z> cannot notice."""
    start = time.perf_counter()
    items = [(t, frozenset(() if t.bias is None else (t.bias,)), frozenset(() if t.scale is None else (t.scale,))) for t in model.turns]
    readout = set(model.readout)
    changed = True
    while changed:
        changed = False
        k = 0
        while k < len(items):  # join or cancel with a later one if everything between commutes
            t, bias, scale = items[k]
            for j in range(k + 1, len(items)):
                u, b2, s2 = items[j]
                if u.gate == t.gate and (u.qubits == t.qubits or t.gate in ("CZ", "RXX", "RYY", "RZZ") and set(u.qubits) == set(t.qubits)):
                    if t.gate in ("CZ", "CNOT"):
                        del items[j], items[k]
                        changed = True
                        break
                    feature = u.feature if t.feature is None else t.feature
                    plain = [v.feature is not None and v.scale is None and not s for v, s in ((t, scale), (u, s2))]
                    if None in (t.feature, u.feature) or t.feature == u.feature and not any(plain):
                        if not (bias & b2 or scale & s2):  # each weight at most once per turn
                            from dataclasses import replace
                            mark = next((v.scale for v in (t, u) if v.scale is not None), None)
                            items[k] = (replace(t, offset=t.offset + u.offset, feature=feature, bias=next(iter(bias | b2), None), scale=mark), bias | b2, scale | s2)
                            del items[j]
                            changed = True
                            break
                if not _commute(t, u):
                    break
            k += 1
        kept, touched = [], set()
        for it in items:  # from the start
            t = it[0]
            idle = t.gate == "CNOT" and t.qubits[0] not in touched or t.gate.startswith("CR") and t.qubits[0] not in touched or all(l == "Z" for l in _letters(t).values()) and all(_commute(t, a[0]) for a in kept)
            if idle:
                changed = True
            else:
                kept.append(it); touched |= set(t.qubits)
        items, kept = kept, []
        for it in reversed(items):  # from the measurement
            t = it[0]
            if all(l == "Z" for q, l in _letters(t).items() if q in readout) and all(_commute(t, a[0]) for a in kept):
                changed = True
            else:
                kept.append(it)
        items = kept[::-1]
    names: dict[frozenset, int] = {}
    turns = []
    from dataclasses import replace
    for t, bias, scale in items:
        pick = lambda s: names.setdefault(s, len(names)) if s else None
        turns.append(replace(t, bias=pick(bias), scale=pick(scale)))
    matrix = np.zeros((len(names), model.n_weights))
    for s, row in names.items():
        matrix[row, sorted(s)] = 1
    return CompiledModel(model, Model(model.name + ", compiled", model.n_qubits, len(names), model.n_features, tuple(turns), model.readout), matrix, time.perf_counter() - start)


# ------------------------------------------------------------------ one circuit, many parameters
_FIXED = {"X": ("Rx", math.pi), "Y": ("Ry", math.pi), "Z": ("Rz", math.pi), "S": ("Rz", math.pi / 2), "Sdg": ("Rz", -math.pi / 2), "T": ("Rz", math.pi / 4), "Tdg": ("Rz", -math.pi / 4), "SX": ("Rx", math.pi / 2), "SXdg": ("Rx", -math.pi / 2)}


class ParameterSweep:
    """A circuit whose structure is prepared once and then evaluated for many parameter values together, with exact derivatives.

    The output is the mean of <Z> over ``readout``. Parameters may be shared and used in expressions. Up to 10 qubits and the gates of ``learn_a24``.
    """

    _plans: OrderedDict = OrderedDict()

    def __init__(self, circuit: CircuitIR, readout: Sequence[int], *, max_values: int = 1 << 24):
        turns, self.angles = [], []

        def turn(gate, qubits, value=None):
            if value is None:
                turns.append(Turn(gate, qubits))
            elif hasattr(value, "evaluate"):
                turns.append(Turn(gate, qubits, feature=len(self.angles)))
                self.angles.append(value)
            else:
                turns.append(Turn(gate, qubits, offset=float(value)))
        for i in circuit:
            q = tuple(i.qubits)
            if not i.is_gate or i.condition:
                raise ValidationError(f"{i.name} is not possible in a sweep")
            if i.name in _GATES:
                turn(i.name, q, i.params[0])
            elif i.name in _FIXED:
                turn(_FIXED[i.name][0], q, _FIXED[i.name][1])
            elif i.name == "Phase":
                turn("Rz", q, i.params[0])  # differs by a phase of the whole state only
            elif i.name == "H":
                turn("Ry", q, math.pi / 2); turn("Rx", q, math.pi)
            elif i.name in ("CZ", "CNOT", "CX"):
                turn("CNOT" if i.name == "CX" else i.name, q)
            elif i.name == "SWAP":
                for a, b in (q, q[::-1], q):
                    turn("CNOT", (a, b))
            elif i.name != "I":
                raise ValidationError(f"{i.name} has no rule for sweeps; write it with rotations, CZ and CNOT")
        self.parameters = list(circuit.parameters)
        key = hashlib.sha256(repr((circuit.n_qubits, turns, tuple(readout))).encode()).digest()
        self.reused = key in self._plans
        if not self.reused:
            self._plans[key] = Model("sweep", circuit.n_qubits, 0, len(self.angles), tuple(turns), tuple(readout))
            while len(self._plans) > 64:
                self._plans.popitem(last=False)
        self._plans.move_to_end(key)
        self.model, self.max_values = self._plans[key], max_values

    def _bind(self, values):
        v = np.atleast_2d(np.asarray(values, dtype=float))
        if v.shape[1] != len(self.parameters) or not np.isfinite(v).all():
            raise ValidationError(f"need one finite number for each of {[p.name for p in self.parameters]} per row")
        if len(v) << self.model.n_qubits > self.max_values:
            raise ResourceLimitExceeded(f"{len(v)} rows need more than {self.max_values:,} amplitudes at once; use smaller groups")
        rows = [dict(zip(self.parameters, r)) for r in v.tolist()]
        return v, rows, np.array([[float(np.real(a.evaluate(r))) for a in self.angles] for r in rows]).reshape(len(v), len(self.angles))

    def values(self, values) -> np.ndarray:
        _, _, x = self._bind(values)
        return self.model.predict(x, np.zeros(0))

    def gradients(self, values) -> tuple[np.ndarray, np.ndarray]:
        """Outputs and their derivatives by each parameter, one row per setting: one pass forward and one back for all of them."""
        v, rows, x = self._bind(values)
        s = self.model.states(x, np.zeros(0))
        _, by_angle = pullback(self.model, x, np.zeros(0), self.model._z * s, final=s)
        out = np.zeros((len(v), len(self.parameters)))
        for k, a in enumerate(self.angles):
            for j, p in enumerate(self.parameters):
                if p in a.parameters:
                    d = a.diff(p)
                    out[:, j] += by_angle[:, k] * np.array([float(np.real(d.evaluate(r) if hasattr(d, "evaluate") else d)) for r in rows])
        return np.abs(s) ** 2 @ self.model._z, out

    def evaluations(self) -> dict[str, int]:
        """Circuits per setting for each way to get all derivatives."""
        shifts = sum(4 if t.gate.startswith("CR") else 2 for t in self.model.turns if t.feature is not None)
        return {"one pass forward and back (simulation only)": 1, "shifted circuits": shifts, "central differences": 2 * len(self.parameters)}


__all__ = ["ROUTES", "describe", "SimulatorChooser", "Network", "OrderLearner", "greedy_order", "random_network", "replay", "KeepLearner", "CompiledModel", "compile_model", "ParameterSweep"]
