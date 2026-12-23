"""Annealing: the evolution against known formulas, chains against complete enumeration and against D-Wave's own tools."""
import itertools
import math

import numpy as np
import pytest
from scipy.linalg import expm

from sansqrit.annealing_a33 import (Ising, PlacedProblem, QubitGraph, Schedule, chimera, classical_samples, clique_chains, embedding_report, find_chains, place, quantum_anneal, read_out, safe_strength, smallest_gap,
                                    strength_study, to_dwave, torque_strength)
from sansqrit.errors import ResourceLimitExceeded, ValidationError


def random_problem(rng, n, density=1.0):
    return Ising(rng.normal(size=n), {(a, b): float(rng.normal()) for a in range(n) for b in range(a) if rng.random() < density})


# ------------------------------------------------------------------ problems
def test_energies_and_the_change_from_zero_one():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(6, 6))
    p = Ising.from_qubo(q)
    e = p.all_energies()
    for k in range(64):
        x = np.array([k >> b & 1 for b in range(6)])
        assert e[k] == pytest.approx(x @ q @ x) and p.energy(2 * x - 1) == pytest.approx(e[k])
    low, states = p.ground()
    assert low == pytest.approx(e.min()) and np.allclose(p.energy(states), low)
    assert Ising([0, 0], {(0, 1): 1.0, (1, 0): 0.5}).J == {(0, 1): 1.5}
    assert len(Ising([0, 0, 0], {(0, 1): 1, (1, 2): 1, (0, 2): 1}).ground()[1]) == 6  # a frustrated triangle


# ------------------------------------------------------------------ evolution
def test_one_spin_follows_the_landau_zener_formula():
    gap, span, spin = 0.5, 60.0, Ising([1.0], {})
    for speed in (0.3, 0.8, 2.0):
        time = 2 * span / speed
        # H = speed * t / 2 * s - gap / 2 * X, from far below to far above the crossing
        schedule = Schedule(time, a=lambda s: gap / 2, b=lambda s: span * (2 * s - 1) / 2)
        r = quantum_anneal(spin, schedule, steps=int(60 * time), start=[0, 1])  # s = +1 is the lowest state at the start
        stays = math.exp(-math.pi * gap**2 / (2 * speed))
        assert r["probabilities"][1] == pytest.approx(stays, abs=0.02) and r["norm_error"] < 1e-9
        assert smallest_gap(spin, schedule)["gap"] == pytest.approx(gap, rel=1e-6)


def test_evolution_agrees_with_exponentials_and_slow_is_better():
    p = random_problem(np.random.default_rng(1), 4)
    x = sum(np.kron(np.kron(np.eye(1 << (3 - q)), [[0, 1], [1, 0]]), np.eye(1 << q)) for q in range(4))
    v, steps = np.full(16, 0.25, complex), 3000
    for k in range(steps):
        s = (k + 0.5) / steps
        v = expm(-1j * 3.0 / steps * (-(1 - s) * x + s * np.diag(p.all_energies()))) @ v
    r = quantum_anneal(p, Schedule(3.0), steps=3000)
    assert np.allclose(r["probabilities"], np.abs(v) ** 2, atol=1e-5)
    e = [np.abs(quantum_anneal(p, Schedule(3.0), steps=k)["state"] - quantum_anneal(p, Schedule(3.0), steps=8000)["state"]).max() for k in (100, 200, 400)]
    assert all(b / a == pytest.approx(0.25, rel=0.1) for a, b in zip(e, e[1:]))
    gap = smallest_gap(p, Schedule(1.0))["gap"]
    success = [quantum_anneal(p, Schedule(t), steps=int(20 * t) + 100)["success"] for t in (0.01, 1 / gap**2, 5 / gap**2, 40 / gap**2)]
    assert success[0] == pytest.approx(1 / 16, abs=0.01) and success[-1] > 0.99 and success == sorted(success)  # 1/gap^2 sets the scale
    tied = smallest_gap(Ising([0, 0], {(0, 1): -1.0}), Schedule(1.0))
    assert tied["lowest_states"] == 2 and tied["gap"] > 0.5  # the two lowest states meet at the end; that is not the gap that matters


# ------------------------------------------------------------------ chains
def test_the_machine_graph_and_the_chains_for_all_pairs():
    g = chimera(3)
    assert g.size == 72 and len(g.edges) == 9 * 16 + 2 * (2 * 3 * 4) and max(map(len, g.neighbours())) == 6
    for m in (1, 2, 4):
        n = 4 * m
        r = embedding_report(itertools.combinations(range(n), 2), n, clique_chains(m), chimera(m))
        assert r["problems"] == [] and r["longest_chain"] == m + 1 and r["qubits"] == n * (m + 1) and r["fewest_couplers"] >= 1


def test_the_graph_is_the_one_of_dwave_networkx():
    dnx = pytest.importorskip("dwave_networkx")
    for rows, columns, shore in ((2, 3, 4), (4, 4, 2)):
        theirs = {tuple(sorted(e)) for e in dnx.chimera_graph(rows, columns, shore).edges}
        assert chimera(rows, columns, shore).edges == theirs


def test_chains_are_found_and_wrong_ones_are_named():
    rng, g = np.random.default_rng(2), chimera(4)
    ring = [(k, (k + 1) % 9) for k in range(9)]
    cases = [(9, ring), (6, list(itertools.combinations(range(6), 2))), (16, [(a, b) for a in range(16) for b in range(a) if rng.random() < 0.2])]
    for n, pairs in cases:
        chains = find_chains(pairs, n, g, seed=1)
        assert embedding_report(pairs, n, chains, g)["problems"] == [] and find_chains(pairs, n, g, seed=1) == chains
    # without some qubits
    worn = g.without([0, 5, 9, 33, 70, 71])
    chains = find_chains(cases[1][1], 6, worn, seed=3)
    assert not {0, 5, 9, 33, 70, 71} & {q for c in chains.values() for q in c}
    with pytest.raises(ResourceLimitExceeded):
        find_chains(itertools.combinations(range(6), 2), 6, chimera(1), tries=3)  # impossible: 8 qubits hold at most 5 connected variables
    bad = embedding_report([(0, 1), (0, 2)], 4, {0: [0, 1], 1: [4], 2: [4, 12], 3: []}, g)["problems"]
    text = "; ".join(bad)
    assert "chain of variable 0 is not connected" in text and "qubit 4 belongs to variables 1 and 2" in text and "variable 3 has no qubits" in text
    assert "no coupler between the chains of 0 and 1" in "; ".join(embedding_report([(0, 1)], 2, {0: [0], 1: [1]}, g)["problems"])


def test_chains_against_minorminer():
    mm = pytest.importorskip("minorminer")
    rng, g = np.random.default_rng(5), chimera(5)
    ours, theirs = 0, 0
    for k in range(4):
        pairs = [(a, b) for a in range(14) for b in range(a) if rng.random() < 0.35]
        there = mm.find_embedding(pairs, sorted(g.edges), random_seed=k)
        r = embedding_report(pairs, 14, there, g)
        assert r["problems"] == []  # their answer passes our check
        theirs += r["qubits"]
        ours += embedding_report(pairs, 14, find_chains(pairs, 14, g, seed=k), g)["qubits"]
    assert ours < 1.6 * theirs  # theirs is better optimised; ours stays in reach


# ------------------------------------------------------------------ strength
def test_safe_strength_leaves_no_broken_chain_in_the_lowest_state():
    rng, g = np.random.default_rng(7), chimera(2)
    weak = 0
    for k in range(8):
        p = random_problem(rng, 5)
        chains = find_chains(p.J, 5, g, seed=k)
        placed = place(p, chains, g, strength=1.001 * safe_strength(p))
        own, qubits = placed.to_ising()
        assert placed.problems(g) == [] and own.n <= 20
        e, states = own.ground()
        r = read_out(placed, states, qubits)
        assert r["broken_chains"] == 0 and np.allclose(p.energy(r["samples"]), p.ground()[0])
        together = sum(placed.strength for c in chains.values() for a, b in itertools.combinations(c, 2) if (min(a, b), max(a, b)) in g.edges)
        assert e * placed.scale == pytest.approx(p.ground()[0] - together)  # the energy is that of the problem minus that of all chains
        own, qubits = place(p, chains, g, strength=0.05).to_ising()
        weak += read_out(placed, own.ground()[1], qubits)["broken_chains"] > 0
        assert torque_strength(p) < safe_strength(p) * 1.5
    assert weak >= 4  # with weak chains the lowest state of the machine is often no answer at all


def test_too_weak_breaks_and_too_strong_drowns():
    p = random_problem(np.random.default_rng(3), 8)
    r = strength_study(p, clique_chains(2), chimera(2), [0.1, 1.5 * torque_strength(p), 100 * safe_strength(p)], reads=150, precision=0.02, seed=1)
    assert r[0]["broken_chains"] > 0.1 > r[1]["broken_chains"] and r[1]["success"] > max(r[0]["success"], r[2]["success"]) and r[2]["scale"] > 50 * r[1]["scale"]


def test_read_out_and_files():
    p, g = Ising([0.5, -0.2], {(0, 1): 1.0}), chimera(1)
    placed = place(p, {0: [0, 4, 1], 1: [5]}, g, strength=2.0)
    assert placed.scale == 2.0 and placed.couplings[0, 4] == -1 and sum(v for e, v in placed.couplings.items() if 5 in e) == pytest.approx(0.5)
    again = PlacedProblem.from_json(placed.to_json())
    assert again == placed and again.problems(g) == [] and len(again.problems(g.without([4]))) >= 2
    narrow = QubitGraph(8, g.edges, (-0.01, 0.01), (-0.1, 0.1))
    assert any("field" in x for x in placed.problems(narrow)) and any("coupling" in x for x in placed.problems(narrow)) and place(p, placed.chains, narrow, strength=2.0).problems(narrow) == []
    rows = np.array([[1, 1, 1, -1], [1, -1, 1, -1], [-1, 1, -1, 1]])  # columns: qubits 0, 1, 4, 5
    r = read_out(placed, rows, [0, 1, 4, 5])
    assert r["samples"].tolist() == [[1, -1], [1, -1], [-1, 1]] and r["broken_chains"] == pytest.approx(2 / 6) and r["per_variable"].tolist() == pytest.approx([2 / 3, 0])
    assert read_out(placed, rows, [0, 1, 4, 5], broken="discard")["samples"].tolist() == [[1, -1]]


def test_the_model_for_dwave_has_the_same_energies():
    pytest.importorskip("dimod")
    p = random_problem(np.random.default_rng(4), 5)
    placed = place(p, find_chains(p.J, 5, chimera(2), seed=0), chimera(2))
    own, qubits = placed.to_ising()
    s = classical_samples(own, 20, sweeps=20)
    assert np.allclose(to_dwave(placed).energies((s, qubits)), own.energy(s))


def test_classical_samples_find_the_lowest_state():
    p = random_problem(np.random.default_rng(9), 14)
    s = classical_samples(p, 50, seed=2)
    assert s.shape == (50, 14) and p.energy(s).min() == pytest.approx(p.ground()[0])


def test_wrong_input_is_refused():
    g, p = chimera(1), Ising([1.0, 1.0], {(0, 1): 1.0})
    placed = place(p, {0: [0], 1: [4]}, g)
    for f in (lambda: Ising([1.0], {(0, 0): 1.0}), lambda: Ising([], {}), lambda: Ising([math.nan], {}), lambda: Ising.from_qubo([[1, 2]]), lambda: quantum_anneal(p, Schedule(0)), lambda: quantum_anneal(p, Schedule(1), start=[1, 1, 0, 0]),
              lambda: smallest_gap(Ising([0.0], {}), Schedule(1)), lambda: QubitGraph(2, frozenset({(0, 2)})), lambda: chimera(0), lambda: place(p, {0: [0], 1: [1]}, g), lambda: place(p, {0: [0], 1: [4]}, g, strength=0),
              lambda: read_out(placed, [[0, 1]], [0, 4]), lambda: read_out(placed, [[1, 1]], [0, 4], broken="ignore"), lambda: PlacedProblem.from_json("[]"), lambda: find_chains([(0, 0)], 1, g)):
        with pytest.raises(ValidationError):
            f()
    for f in (lambda: quantum_anneal(Ising(np.ones(15), {}), Schedule(1)), lambda: Ising(np.ones(30), {}).ground(), lambda: find_chains([], 9, g)):
        with pytest.raises(ResourceLimitExceeded):
            f()
