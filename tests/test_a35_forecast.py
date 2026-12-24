"""Predictions on circuits that were not used to make them. Times are compared generously: other programs run on the same computer."""
import math

import numpy as np
import pytest
from scipy import sparse

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.forecast_a35 import (QUANTITIES, Forecast, LearnedPlanner, cuts, entropies, hit_rate, interaction_graph, measured_hits, product_size, rounding, schmidt_ranks, treewidth, will_fit, workload)
from sansqrit.quantum.circuit_ir import CircuitIR


def ghz(n):
    c = CircuitIR(n).h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    return c


# ------------------------------------------------------------------ structure
def test_cuts_are_limits_for_the_rank():
    for c in workload(21, seed=1, qubits=(3, 8)):
        ranks = schmidt_ranks(c.statevector())
        assert all(r <= 2**k for r, k in zip(ranks, cuts(c), strict=True))
        assert all(s <= math.log2(r) + 1e-6 for s, r in zip(entropies(c.statevector()), ranks))
    assert cuts(ghz(5)) == [1, 1, 1, 1] and schmidt_ranks(ghz(5).statevector()) == [2] * 4 and entropies(ghz(3).statevector()) == pytest.approx([1, 1])
    assert cuts(CircuitIR(1).h(0)) == []


def graph(edges, n):
    g = {k: set() for k in range(n)}
    for a, b in edges:
        g[a].add(b)
        g[b].add(a)
    return g


def test_treewidth_of_known_graphs():
    path = graph([(k, k + 1) for k in range(9)], 10)
    ring = graph([(k, (k + 1) % 10) for k in range(10)], 10)
    full = graph([(a, b) for a in range(7) for b in range(a)], 7)
    grid = graph([(5 * r + c, 5 * r + c + 1) for r in range(5) for c in range(4)] + [(5 * r + c, 5 * r + c + 5) for r in range(4) for c in range(5)], 25)
    for g, w in ((path, 1), (ring, 2), (full, 6)):
        r = treewidth(g)
        assert (r["lower"], r["upper"]) == (w, w) and sorted(r["order"]) == sorted(g)
    r = treewidth(grid)
    assert r["lower"] <= 5 <= r["upper"] <= 6
    # exact width of small random graphs by trying all orders of elimination
    from itertools import permutations
    rng = np.random.default_rng(2)
    for _ in range(6):
        g = graph([(a, b) for a in range(6) for b in range(a) if rng.random() < 0.5], 6)

        def width(order):
            h, w = {v: set(x) for v, x in g.items()}, 0
            for v in order:
                near = h.pop(v)
                w = max(w, len(near))
                for a in near:
                    h[a] |= near - {a}
                    h[a].discard(v)
            return w
        exact, r = min(width(p) for p in permutations(range(6))), treewidth(g)
        assert r["lower"] <= exact <= r["upper"] == width(r["order"])
    assert treewidth(interaction_graph(ghz(6)))["upper"] <= 3
    with pytest.raises(ValidationError):
        treewidth({0: {1}, 1: set()})


# ------------------------------------------------------------------ sizes and hits
def test_size_of_a_sparse_product():
    rng = np.random.default_rng(3)
    for density in (0.001, 0.01, 0.05):
        a, b = (sparse.random(1500, 1500, density, random_state=int(rng.integers(1000)), format="csr") for _ in range(2))
        p, real = product_size(a, b, samples=400), (abs(a) @ abs(b)).nnz
        assert real <= p["work"] and p["entries"] == pytest.approx(real, rel=0.2)  # four standard errors
    # many paths to the same entry: the number of multiplications says 40 times too much, the estimate does not
    a = sparse.csr_matrix(np.ones((40, 40)))
    p = product_size(a, a, samples=400)
    assert p["work"] == 64000 and p["entries"] == pytest.approx(1600, rel=0.2) and product_size(sparse.csr_matrix((3, 3)), sparse.csr_matrix((3, 3)))["entries"] == 0


@pytest.mark.parametrize("power", [0.6, 1.0, 1.4])
def test_hits_of_a_cache_ahead_of_time(power):
    rng = np.random.default_rng(4)
    p = 1 / np.arange(1, 2001) ** power
    requests = rng.choice(2000, 40_000, p=p / p.sum()).tolist()
    past, future = requests[:20_000], requests[20_000:]
    for capacity in (20, 100, 500):
        assert hit_rate(past, capacity) == pytest.approx(measured_hits(future, capacity, warm=past), abs=0.05)
    # the same policy inside the cache of this package
    from sansqrit.cache_a31 import WorkCache
    cache = WorkCache(policy="recent", max_entries=100)
    for k in requests[:5000]:
        cache.get(k, lambda: 1)
    assert cache.stats["hits"] / 5000 == pytest.approx(measured_hits(requests[:5000], 100))
    assert hit_rate([1, 2, 3], 5) == 0 and hit_rate([1] * 10, 1) == pytest.approx(1)


def test_rounding_stays_below_its_limit():
    for c in workload(14, seed=5, qubits=(3, 9)):
        r = rounding(c, measure=True)
        assert 0 <= r["measured"] <= r["limit"] < 1e-2


# ------------------------------------------------------------------ forecasts
TRAIN, TEST = dict(count=42, seed=10, qubits=(4, 10)), dict(count=28, seed=99, qubits=(4, 10))
WORST = {"state_seconds": 3, "magic_seconds": 4, "train_seconds": 3, "effective_rank": 2.5, "schmidt_rank": 2.5, "diagram_nodes": 3, "contraction_peak": 3, "contraction_seconds": 3, "single_precision_error": 2.5, "diagram_bytes": 2.5, "sparse_bytes": 3}


def forecast_and_check(quantity):
    train, new = workload(**TRAIN), workload(**TEST)
    if quantity == "magic_seconds":  # Clifford gates and some T gates
        train, new = few_t(24, 1), few_t(10, 2)
    if quantity == "contraction_peak":  # layers of gates on more qubits, otherwise nearly all networks are thin
        train, new = (workload(7 * k, seed=s, qubits=(4, 12), depth=(1, 10))[2::7] for k, s in ((24, 3), (10, 4)))
    f = Forecast.of(quantity).fit(train)
    return f, f.check(new), new


@pytest.mark.parametrize("quantity", sorted(WORST))
def test_forecasts_on_new_circuits(quantity):
    for _ in range(3 if quantity.endswith("seconds") else 1):  # another program on the computer can spoil measured times; the limits are the same each time
        f, r, new = forecast_and_check(quantity)
        if r["median_factor"] < WORST[quantity] and r["median_factor"] < r["guess_factor"] and r["inside"] >= 0.6 and r["planning_seconds"] < 1:
            break
    assert r["median_factor"] < WORST[quantity] and r["median_factor"] < r["guess_factor"] and r["inside"] >= 0.6 and r["planning_seconds"] < 1  # better than always giving the same answer
    again = Forecast.from_json(f.to_json())
    assert again.predict(new[0]).value == pytest.approx(f.predict(new[0]).value)


def few_t(count, seed):
    rng, out = np.random.default_rng(seed), []
    for c in workload(7 * count, seed=seed, qubits=(4, 14))[3::7]:
        for _ in range(int(rng.integers(0, 9))):
            q = int(rng.integers(c.n_qubits))
            c.t(q).h(q)
        out.append(c)
    return out


def test_time_of_sparse_products():
    rng = np.random.default_rng(6)

    def pairs(count):
        out = []
        for _ in range(count):
            n, d = int(rng.integers(500, 4000)), 10 ** rng.uniform(-3, -2)
            out.append(tuple(sparse.random(n, n, d, random_state=int(rng.integers(10**6)), format="csr") for _ in range(2)))
        return out
    r = Forecast.of("sparse_product_seconds").fit(pairs(16)).check(pairs(8))
    assert r["median_factor"] < 2.5


def test_memory_of_a_run_after_its_first_part():
    f = Forecast.of("sparse_bytes").fit(workload(28, seed=11, qubits=(4, 10)))
    small, large = will_fit(ghz(12), f, 1 << 20), CircuitIR(16)
    assert small["fits"] == "yes" and small["certain"]
    for q in range(16):
        large.h(q)
    r = will_fit(large, f, 100)
    assert r["fits"] == "no" and r["possible"] == 24 * 2**16 and will_fit(large, f, 1 << 30)["certain"]
    with pytest.raises(ValidationError):
        will_fit(large, Forecast.of("state_seconds"), 100)


def test_a_learned_choice_of_the_engine():
    p = LearnedPlanner().fit(workload(28, seed=20, qubits=(3, 11)))
    r = p.compare(workload(14, seed=77, qubits=(3, 11)))
    assert r["circuits"] == 14 and r["learned_slowdown"] < 3 and r["median_factor"] < 4 and math.isfinite(r["fixed_slowdown"])
    choice = p.predict(ghz(8))
    assert choice["engine"] in choice["seconds"] and choice["planning_seconds"] < 1
    tiny = LearnedPlanner(max_bytes=1)
    tiny.models = p.models
    with pytest.raises(ResourceLimitExceeded):
        tiny.predict(workload(3, seed=1)[2])


def test_wrong_use_of_forecasts():
    c = workload(3, seed=1)
    for f in (lambda: Forecast.of("price"), lambda: Forecast.of("state_seconds").predict(c[0]), lambda: Forecast.of("state_seconds").fit(c), lambda: LearnedPlanner().predict(c[0]), lambda: Forecast.from_json("{}"), lambda: hit_rate([], 1), lambda: Forecast.of("schmidt_rank").fit(c * 3, [0.0] * 9)):
        with pytest.raises(ValidationError):
            f()
    assert "schmidt_rank" in QUANTITIES
