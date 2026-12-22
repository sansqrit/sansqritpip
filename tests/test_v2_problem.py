import itertools
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.problem import ProblemIR, QUBO, maxcut_qubo
from sansqrit.solvers import solve_highs, solve_qubo_annealing, solve_qubo_exact


def knapsack(values, weights, cap):
    p = ProblemIR("k", sense="max")
    names = [f"x{i}" for i in range(len(values))]
    for n in names:
        p.add_variable(n, vtype="binary")
    p.set_objective(dict(zip(names, values)))
    p.add_constraint("cap", dict(zip(names, weights)), "<=", cap)
    return p


def brute(p):
    best = None
    for bits in itertools.product([0, 1], repeat=p.n_variables):
        x = dict(zip(p.names, bits))
        if p.check(x).feasible:
            v = p.objective_value(x)
            best = v if best is None or (v > best if p.sense == "max" else v < best) else best
    return best


@settings(max_examples=30, deadline=None)
@given(st.lists(st.tuples(st.integers(1, 20), st.integers(1, 9)), min_size=1, max_size=7), st.integers(1, 25))
def test_qubo_optimum_equals_exact_optimum(items, cap):
    p = knapsack([v for v, _ in items], [w for _, w in items], cap)
    q = p.to_qubo()
    x, e = q.brute_force()
    d = q.decode(x)
    assert p.check(d).feasible
    assert p.objective_value(d) == pytest.approx(brute(p))
    assert -e == pytest.approx(brute(p))


@settings(max_examples=30, deadline=None)
@given(st.lists(st.tuples(st.integers(1, 20), st.integers(1, 9)), min_size=1, max_size=9), st.integers(1, 30))
def test_highs_matches_brute_force(items, cap):
    p = knapsack([v for v, _ in items], [w for _, w in items], cap)
    o = solve_highs(p)
    assert o.objective == pytest.approx(brute(p))


def test_ising_conversion_preserves_energies():
    rng = np.random.default_rng(0)
    q = QUBO(rng.normal(size=(5, 5)), 1.3)
    h, J, off = q.to_ising()
    for bits in itertools.product([0, 1], repeat=5):
        z = 1 - 2 * np.array(bits)
        assert q.energy(bits) == pytest.approx(h @ z + z @ J @ z + off)
    H = q.to_pauli_sum()
    diag = np.real(np.diag(H.to_matrix()))
    for i in range(32):
        bits = [(i >> k) & 1 for k in range(5)]
        assert diag[i] == pytest.approx(q.energy(bits))


def test_lp_duals_match_scipy_linprog():
    from scipy.optimize import linprog
    c, A, b = [-3, -5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18]
    p = ProblemIR.from_arrays(c, A_ub=A, b_ub=b)
    o = solve_highs(p)
    ref = linprog(c, A_ub=A, b_ub=b, method="highs")
    assert o.objective == pytest.approx(ref.fun)
    assert [o.duals[f"ub{i}"] for i in range(3)] == pytest.approx(list(ref.ineqlin.marginals))


def test_problem_ir_json_round_trip_and_check():
    p = knapsack([3, 4], [2, 3], 4)
    q = ProblemIR.from_json(p.to_json())
    assert q.to_dict() == p.to_dict()
    rep = q.check({"x0": 1, "x1": 1})
    assert not rep.feasible and rep.violations[0]["name"] == "cap"
    with pytest.raises(ValidationError):
        ProblemIR.from_dict({**p.to_dict(), "schema": "other/9"})


def test_exact_enumeration_refuses_large_models():
    with pytest.raises(ResourceLimitExceeded):
        QUBO(np.zeros((30, 30))).brute_force()


def test_annealing_finds_maxcut_optimum_small():
    q = maxcut_qubo(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)])
    assert solve_qubo_annealing(q, seed=1).objective == pytest.approx(solve_qubo_exact(q).objective)


def test_binary_only_qubo_conversion():
    p = ProblemIR("x")
    p.add_variable("a", ub=3, vtype="integer")
    with pytest.raises(ValidationError):
        p.to_qubo()
