"""Products against exact fractions, dense matrices and SciPy; forecasts, refusals, cancellation, provenance."""
import random
import tracemalloc
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.product_a27 import ROUTES, ProductPlan, calibrate, exact_product, forecast, product, product_error


def matrix(rows, cols, count, seed, one_per_row=False):
    rng = random.Random(seed)
    places = [(i, rng.randrange(cols)) for i in range(rows)] if one_per_row else [(rng.randrange(rows), rng.randrange(cols)) for _ in range(count)]
    return SparseMatrix.from_entries((rows, cols), {p: complex(rng.gauss(0, 1), rng.gauss(0, 1)) for p in places})


CASES = [(matrix(30, 20, 90, 1), matrix(20, 25, 80, 2)), (matrix(1, 9, 9, 3), matrix(9, 1, 9, 4)), (matrix(9, 1, 9, 5), matrix(1, 9, 9, 6)), (matrix(40, 40, 0, 7, True), matrix(40, 30, 200, 8)),
         (matrix(12, 12, 144, 9), matrix(12, 12, 144, 10)), (SparseMatrix((4, 5), ()), matrix(5, 6, 10, 11)), (matrix(6, 5, 10, 12), SparseMatrix((5, 3), ())),
         (SparseMatrix.from_entries((3, 4), {(0, 0): 1}), SparseMatrix.from_entries((4, 3), {(1, 1): 1}))]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_every_route_gives_the_product_within_the_rounding_bound(case):
    a, b = CASES[case]
    want = a.to_dense() @ b.to_dense()
    f = forecast(a, b)
    assert f.products == sum(1 for i, k, _ in a.entries for q, j, _ in b.entries if k == q) and f.max_entries >= np.count_nonzero((a.to_dense() != 0).astype(int) @ (b.to_dense() != 0).astype(int))
    for route in ("auto", *ROUTES):
        if route == "monomial" and not f.monomial:
            with pytest.raises(ValidationError):
                product(a, b, route=route)
            continue
        c, r = product(a, b, route=route)
        assert np.allclose(c.to_dense(), want, rtol=1e-13, atol=1e-13) and r["entries"] == c.nnz <= r["max_entries"] and r["products"] == f.products
        assert product_error(a, b, c)["bound_used"] <= 1
        x, y = a.to_scipy("csr"), b.to_scipy("csr")
        assert abs((c.to_scipy("csr") - x @ y)).max() < 1e-13 if c.nnz else (x @ y).nnz == 0


def test_factors_may_be_dense_or_scipy_and_shapes_must_fit():
    a, b = CASES[0]
    c = product(a, b)[0]
    assert product(a.to_dense(), b.to_scipy("csc"))[0].pattern == c.pattern
    for bad in ((b, b), (a, np.array([[np.nan]] * 20)), (a, np.zeros(20))):
        with pytest.raises(ValidationError):
            product(*bad)
    with pytest.raises(ValidationError):
        product(a, b, route="fast")
    with pytest.raises(ValidationError, match="too large"):
        product(np.array([[1e200]]), np.array([[1e200]]))


def test_positions_of_500_bits():
    n = 1 << 500
    rng = random.Random(3)
    rows, inner, cols = ([rng.randrange(n) for _ in range(30)] for _ in range(3))
    a = SparseMatrix.from_entries((n, n), {(rng.choice(rows), rng.choice(inner)): rng.random() for _ in range(100)})
    b = SparseMatrix.from_entries((n, n), {(rng.choice(inner), rng.choice(cols)): rng.random() for _ in range(100)})
    want = {}
    for i, k, x in a.entries:
        for q, j, y in b.entries:
            if k == q:
                want[i, j] = want.get((i, j), 0) + x * y
    for route in ("auto", "dense", "csr", "plan"):
        c, _ = product(a, b, route=route)
        assert c.shape == (n, n) and {(i, j) for i, j, _ in c.entries} == set(want) and all(abs(v - want[i, j]) < 1e-13 for i, j, v in c.entries)
    small = SparseMatrix.from_entries((3, n), {(0, 5): 2.0})  # one factor with small, one with wide positions
    assert product(small, SparseMatrix.from_entries((n, 2), {(5, 1): 3.0, (n - 1, 0): 1.0}))[0].entries == ((0, 1, 6),)


def test_one_plan_serves_a_thousand_sets_of_coefficients():
    a, b = CASES[0]
    plan = ProductPlan(a, b)
    rng = np.random.default_rng(0)
    left, right = rng.normal(size=(1000, a.nnz)) + 1j * rng.normal(size=(1000, a.nnz)), rng.normal(size=(1000, b.nnz)) + 0j
    batch = plan.values(left, right)
    assert batch.shape == (1000, len(plan.positions))
    ai, aj = np.array(a.pattern).T
    bi, bj = np.array(b.pattern).T
    for k in range(0, 1000):
        x, y = np.zeros(a.shape, complex), np.zeros(b.shape, complex)
        x[ai, aj], y[bi, bj] = left[k], right[k]
        fresh = x @ y
        assert np.allclose(batch[k], [fresh[p] for p in plan.positions], rtol=1e-12, atol=1e-12)
    assert plan.matrix(left[5], right[5]).pattern == tuple(plan.positions) and np.array_equal(plan.values(left[5], right[5]), batch[5])
    for bad in ((left[0][:-1], right[0]), (left[0], right[0] * np.nan)):
        with pytest.raises(ValidationError):
            plan.values(*bad)


def test_a_cancelled_result_keeps_its_place():
    a, b = SparseMatrix.from_entries((1, 2), {(0, 0): 1.0, (0, 1): 1.0}), SparseMatrix.from_entries((2, 1), {(0, 0): 1.0, (1, 0): -1.0})
    for route in ("dense", "csr", "plan"):
        c, r = product(a, b, route=route)
        assert c.nnz == 0 and r["max_entries"] == 1
    plan = ProductPlan(a, b)
    assert plan.positions == [(0, 0)] and plan.values([1, 1], [1, -1])[0] == 0 and plan.values([0, 1], [1, -1])[0] == -1 and plan.values([1, 1], [1, 1])[0] == 2
    assert plan.sources(0, 0) == [(0, 0), (1, 1)] and plan.sources(0, 1) == []
    assert exact_product(a, b) == {(0, 0): (0, 0)}


def test_exact_fractions_show_what_rounding_loses():
    a = SparseMatrix.from_entries((1, 3), {(0, 0): 1.0, (0, 1): 1.0, (0, 2): 1.0})
    b = SparseMatrix.from_entries((3, 1), {(0, 0): 1e16, (1, 0): 1.0, (2, 0): -1e16})
    assert exact_product(a, b) == {(0, 0): (1, 0)}
    c, _ = product(a, b, route="dense")
    e = product_error(a, b, c)
    assert e["max_error"] in (0.0, 1.0) and e["bound_used"] <= 1
    tenth = exact_product(np.array([[0.1]]), np.array([[3.0 + 1j]]))[0, 0]
    assert tenth == (Fraction(0.1) * 3, Fraction(0.1)) and tenth[1] != Fraction(1, 10)
    wrong = SparseMatrix.from_entries((1, 1), {(0, 0): 100.0})
    assert product_error(a, b, wrong)["max_error"] == 99
    assert product_error(np.array([[1.0]]), np.array([[1.0]]), wrong)["bound_used"] > 1e10
    with pytest.raises(ValidationError):
        product_error(np.diag([1.0, 1.0]), np.diag([1.0, 1.0]), SparseMatrix.from_entries((2, 2), {(0, 1): 1.0}))


def test_the_dispatcher_picks_by_forecast_and_says_why():
    rng = np.random.default_rng(1)
    full = rng.normal(size=(60, 60))
    thin = sp.random(3000, 3000, 0.002, random_state=1, format="csr")
    shift = sp.csr_matrix((np.ones(3000), (np.arange(3000), (np.arange(3000) + 1) % 3000)), shape=(3000, 3000))
    for a, b, route in ((full, full, "dense"), (thin, thin, "csr"), (shift, thin, "monomial")):
        c, r = product(a, b)
        assert r["route"] == route and "least forecast time" in r["reason"] and r["forecast_seconds"] > 0 and r["total_seconds"] >= r["seconds"] > 0
    _, r = product(full, full, max_bytes=200_000 + forecast(full, full).route_bytes["csr"])
    assert r["route"] in ("csr", "dense")
    only_csr, r = product(thin, thin, max_bytes=forecast(thin, thin).route_bytes["csr"])
    assert "too large: dense" in r["reason"] and r["route"] == "csr"


def test_growth_is_refused_before_anything_is_allocated():
    n = 200_000
    column, row = sp.csr_matrix(np.ones((3000, 1))), sp.csr_matrix(np.ones((1, 3000)))
    arrow = sp.csr_matrix((np.ones(2 * n), (np.r_[np.arange(n), np.zeros(n, int)], np.r_[np.zeros(n, int), np.arange(n)])), shape=(n, n))
    f = forecast(column, row)
    assert f.products == f.max_entries == 9_000_000 and f.growth == 1500
    tracemalloc.start()
    try:
        for a, b, limits in ((column, row, {}), (column, row, {"max_entries": 10 ** 8, "max_bytes": 1 << 20}), (arrow, arrow, {})):
            with pytest.raises(ResourceLimitExceeded):
                product(a, b, **limits)
        with pytest.raises(ResourceLimitExceeded):
            product(column, row, route="csr", max_entries=10 ** 8, max_bytes=1 << 20)
        with pytest.raises(ResourceLimitExceeded):
            ProductPlan(column, row)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 90e6 < 48 * f.max_entries  # the outer product alone would need more than 400 MB


@pytest.mark.parametrize("seed", range(6))
def test_the_memory_forecast_is_never_too_low(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(100, 600))
    a, b = (sp.random(n, n, float(rng.uniform(0.005, 0.1)), random_state=seed + k, format="csr") for k in (0, 50))
    f = forecast(a, b)
    exact = ((a != 0).astype(int) @ (b != 0).astype(int)).nnz
    assert exact <= f.max_entries <= min(f.products, n * n)
    from sansqrit import product_a27 as m
    compact = m._Compact(a, b)
    for route in ("dense", "csr"):
        m._run(route, compact)  # imports happen outside the measurement
        tracemalloc.start()
        try:
            m._run(route, compact)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak <= f.route_bytes[route] + 100_000


def test_products_never_touch_files(monkeypatch):
    """Files and Parquet are for keeping things; the inner loop works in memory only."""
    import builtins
    import sys
    a, b = CASES[0]
    product(a, b)
    plan = ProductPlan(a, b)

    def refuse(*args, **kw):
        raise AssertionError("a file was opened")

    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    for route in ("auto", "dense", "csr", "plan"):
        product(a, b, route=route)
    plan.values(plan._m.av, plan._m.bv)


def test_calibration_measures_every_route():
    costs = calibrate(repeats=1)
    assert set(costs) == set(ROUTES) and all(a > 0 and b > 0 for a, b in costs.values())
    c, r = product(*CASES[0], costs=costs)
    assert np.allclose(c.to_dense(), CASES[0][0].to_dense() @ CASES[0][1].to_dense())
