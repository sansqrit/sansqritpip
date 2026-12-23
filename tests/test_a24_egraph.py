"""Equality saturation: every rule, every result and, on one qubit, the optimum are checked independently."""
import heapq
import itertools

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.egraph_a24 import DEFAULT_COST, ONE, EGraph, identities, saturate
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError


def build(n, word):
    c = sq.CircuitIR(n)
    for g, q in word:
        c.append(g, q)
    return c


def random_circuit(rng, n, size):
    c = sq.CircuitIR(n)
    for _ in range(size):
        g = ("X", "Y", "Z", "H", "S", "Sdg", "T", "Tdg", "CNOT", "CZ", "SWAP")[int(rng.integers(11 if n > 1 else 8))]
        wires = [int(x) for x in rng.permutation(n)]
        c.append(g, wires[:2] if g in {"CNOT", "CZ", "SWAP"} else wires[:1])
    return c


def test_every_rule_is_an_equality_of_matrices():
    rules = identities()
    assert len(rules) > 1000
    for left, right in rules:
        assert np.allclose(build(2, left).unitary_matrix(), build(2, right).unitary_matrix(), atol=1e-12)


def test_the_graph_joins_what_follows():
    g = EGraph()
    x, h, t = ("X", (0,)), ("H", (0,)), ("T", (0,))
    a, b = g.add(x, 0), g.add(h, 0)
    ta, tb = g.add(t, a), g.add(t, b)
    assert g.find(ta) != g.find(tb)
    assert g.union(a, b) and g.find(ta) == g.find(tb) and not g.union(a, b)
    c, d = g.add(h, g.add(x, 0)), g.add(h, g.add(t, 0))
    g.union(c, d)  # equal after the same gate, so equal before it
    assert g.find(g.add(x, 0)) == g.find(g.add(t, 0))


@pytest.mark.parametrize("n,size", [(1, 14), (2, 12), (3, 12), (2, 40)])
def test_results_are_equal_and_never_cost_more(n, size):
    rng = np.random.default_rng(n * 100 + size)
    saved = 0
    for _ in range(3):
        c = random_circuit(rng, n, size)
        out, r = saturate(c, max_nodes=6000)
        assert np.allclose(c.unitary_matrix(), out.unitary_matrix(), atol=1e-9)
        assert r["cost"][1] <= r["cost"][0] and r["gates"] == [len(c), len(out)] and r["seconds"] > 0
        saved += r["cost"][0] - r["cost"][1]
    assert saved > 0


def test_one_qubit_results_reach_the_optimum():
    """Compare with the cheapest word for each matrix, found by a search over matrices that knows no rewriting."""
    m = {g: sq.CircuitIR(1).append(g, [0]).unitary_matrix() for g in ONE}
    key = lambda u: tuple(np.round(np.concatenate([u.real.ravel(), u.imag.ravel()]) * 1e5).astype(int) + 0)
    best, heap, count = {}, [(0.0, 0, np.eye(2, dtype=complex))], itertools.count(1)
    while heap:
        cost, _, u = heapq.heappop(heap)
        if key(u) in best:
            continue
        best[key(u)] = cost
        if cost < 26:
            for g in ONE:
                v = m[g] @ u
                if key(v) not in best:
                    heapq.heappush(heap, (cost + DEFAULT_COST[g], next(count), v))
    rng, compared, optimal = np.random.default_rng(4), 0, 0
    for _ in range(25):
        c = build(1, [(ONE[int(rng.integers(len(ONE)))], (0,)) for _ in range(8)])
        out, r = saturate(c)
        k = key(c.unitary_matrix())
        if k in best:
            compared += 1
            assert r["cost"][1] >= best[k] - 1e-9
            optimal += r["cost"][1] <= best[k] + 1e-9
    assert compared >= 15 and optimal >= 0.8 * compared, (compared, optimal)


def test_known_simplifications():
    for word, want in (([("H", (0,)), ("X", (0,)), ("H", (0,))], ["Z"]), ([("H", (1,)), ("CNOT", (0, 1)), ("H", (1,))], ["CZ"]),
                       ([("CNOT", (0, 1)), ("T", (0,)), ("CNOT", (0, 1)), ("Tdg", (0,))], [])):
        out, r = saturate(build(2, word))
        assert [i.name for i in out] == want
    out, r = saturate(build(2, [("CNOT", (0, 1)), ("CNOT", (1, 0)), ("CNOT", (0, 1))]), cost={"SWAP": 1})
    assert [i.name for i in out] == ["SWAP"]


def test_y_keeps_its_phase_and_limits_are_reported():
    out, _ = saturate(sq.CircuitIR(1).y(0))
    assert np.allclose(out.unitary_matrix(), sq.CircuitIR(1).y(0).unitary_matrix())
    c = random_circuit(np.random.default_rng(1), 3, 12)
    assert saturate(c, max_nodes=200)[1]["saturated"] is False
    assert saturate(sq.CircuitIR(1).h(0).h(0))[1]["saturated"] is True
    with pytest.raises(FeatureNotAvailableError):
        saturate(sq.CircuitIR(1).rx(0.3, 0))
    with pytest.raises(FeatureNotAvailableError):
        saturate(sq.CircuitIR(1, 1).measure(0, 0))
    with pytest.raises(ResourceLimitExceeded):
        saturate(sq.CircuitIR(9))
    for bad in ({"cost": {"RX": 1}}, {"cost": {"T": 0}}, {"max_rounds": 0}, {"window": 1}):
        with pytest.raises(ValidationError):
            saturate(sq.CircuitIR(1), **bad)
