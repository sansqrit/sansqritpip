"""Compressed matrices and tensors: exact cases come back, stated limits hold, solutions and sums agree with the full calculation."""
import math

import numpy as np
import pytest

from sansqrit.errors import ValidationError
from sansqrit.lowrank_a35 import HSS, HMatrix, TreeTensor, cross, cross_train, digits, function_train, product_sum, split_operator, tucker_fit


def kernel(points):
    x = np.asarray(points, float).reshape(len(points), -1)
    return lambda i, j: 1 / (0.05 + np.linalg.norm(x[i] - x[j], axis=-1))


def full(entry, n):
    i, j = np.indices((n, n))
    return entry(i.ravel(), j.ravel()).reshape(n, n)


def test_cross_finds_exact_low_rank():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(40, 5)) @ rng.normal(size=(5, 60)) * (1 + 0j)
    read = []

    def entry(i, j):
        read.append(len(i))
        return a[i, j]
    u, v = cross(entry, 40, 60)
    assert np.allclose(u @ v, a) and u.shape[1] <= 7 and sum(read) < 0.4 * a.size
    zero = cross(lambda i, j: np.zeros(len(i)), 5, 6)
    assert (zero[0] @ zero[1]).shape == (5, 6)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_hierarchical_matrices(dimension):
    rng = np.random.default_rng(dimension)
    points = rng.uniform(size=(900, dimension))
    e = kernel(points)
    a, x = full(e, 900), rng.normal(size=(900, 2))
    for tolerance in (1e-3, 1e-8):
        h = HMatrix.of(e, points, tolerance=tolerance)
        gap = np.linalg.norm(h.dense() - a)
        assert gap <= h.error_bound * (1 + 1e-6) + 1e-10 * np.linalg.norm(a) and h.error_bound < 200 * tolerance * np.linalg.norm(a)
        assert np.linalg.norm(h @ x - a @ x) <= h.error_bound * np.linalg.norm(x) + 1e-9
    assert HMatrix.of(e, points, tolerance=1e-3).bytes < a.nbytes
    big = rng.uniform(size=5000)
    h = HMatrix.of(kernel(big), big, tolerance=1e-6)
    assert h.error_bound is None and h.sampled_error < 1e-3 and h.bytes < 5000**2 * 8 / 8


def test_a_cross_that_was_fooled_is_repaired():
    points = np.arange(256.0)

    def entry(i, j):  # one far block has a second part that the first rows and columns do not show
        return np.where((i >= 200) & (j < 40), 5.0 * np.sin(i * j), 0.0) + 1 / (1 + abs(i - j))
    h = HMatrix.of(entry, points, tolerance=1e-6)
    a = full(entry, 256)
    assert np.linalg.norm(h.dense() - a) <= h.error_bound + 1e-9 and h.error_bound < 1e-3 * np.linalg.norm(a)


@pytest.mark.parametrize("n", [20, 100, 513])
def test_nested_bases(n):
    rng = np.random.default_rng(n)
    x = np.linspace(0, 1, n)
    a = np.log(abs(x[:, None] - x[None]) + 0.5 / n) + 3 * np.eye(n) * n**0.5
    b = rng.normal(size=(n, 3))
    for tolerance in (0, 1e-4, 1e-10):
        h = HSS.of(a, tolerance=tolerance)
        dense = h @ np.eye(n)
        assert np.linalg.norm(dense - a) <= h.error_bound + 1e-11 * np.linalg.norm(a) and h.error_bound <= tolerance * np.linalg.norm(a) + 1e-12
    y = h.solve(b)
    assert np.allclose(h @ y, b, atol=1e-8) and np.allclose(y, np.linalg.solve(a, b), atol=1e-6) and np.allclose(h.solve(b[:, 0]), y[:, 0])
    if n > 500:
        assert h.bytes < a.nbytes / 3 and h.rank < 30
    c = a + 1j * np.outer(np.sin(x), np.cos(3 * x))
    assert np.allclose(HSS.of(c, tolerance=1e-12) @ b, c @ b)


def test_a_matrix_without_structure_does_not_get_smaller():
    a = np.random.default_rng(3).normal(size=(256, 256))
    h = HSS.of(a, tolerance=1e-10)
    assert h.bytes > a.nbytes and np.allclose(h @ np.eye(256), a)
    with pytest.raises(ValidationError, match="singular"):
        HSS.of(np.zeros((100, 100))).solve(np.ones(100))


def test_operators_split_between_qubits():
    from sansqrit.quantum.circuit_ir import CircuitIR
    from sansqrit.quantum.simulator import circuit_unitary
    c = CircuitIR(6).h(0).cx(2, 3).rz(0.3, 3).cz(1, 4).h(5)
    a, x = circuit_unitary(c), np.random.default_rng(4).normal(size=(64, 2))
    s = split_operator(a, 3)
    assert s.rank == 4 and np.allclose(s.dense(), a) and np.allclose(s @ x, a @ x) and s.bytes < a.nbytes / 5  # two gates cross the cut, each doubles the terms
    one = split_operator(circuit_unitary(CircuitIR(2).cx(0, 1)), 1)
    assert one.rank == 2
    less = split_operator(a, 3, max_rank=2)
    assert less.error_bound == pytest.approx(np.linalg.norm(less.dense() - a)) == pytest.approx(math.sqrt(32))
    swap = split_operator(np.eye(4)[[0, 2, 1, 3]], 1)
    assert swap.rank == 4


# ------------------------------------------------------------------ tensors
def smooth(n=12, d=3):
    x = np.linspace(0, 1, n)
    return 1 / (1 + sum(np.meshgrid(*[x] * d, indexing="ij")))


def test_tucker():
    t, vectors = smooth(16), [np.random.default_rng(k).normal(size=16) for k in range(3)]
    for tolerance in (1e-3, 1e-9):
        f = tucker_fit(t, tolerance=tolerance)
        assert f.error_bound == pytest.approx(np.linalg.norm(f.dense() - t)) and f.error_bound <= tolerance * np.linalg.norm(t) and f.bytes < t.nbytes
        assert f.contract(vectors) == pytest.approx(np.einsum("abc,a,b,c", t, *vectors), abs=2 * f.error_bound * np.prod([np.linalg.norm(v) for v in vectors]) + 1e-10)
    rough = np.random.default_rng(5).normal(size=(9, 8, 7)) + 2 * smooth(9)[:, :8, :7]
    once, more = (tucker_fit(rough, ranks=(2, 2, 2), sweeps=k).error_bound for k in (0, 10))
    assert more < once
    exact = tucker_fit(np.random.default_rng(6).normal(size=(4, 5, 6)), tolerance=0)
    assert exact.error_bound < 1e-12


def test_sums_of_products():
    rng = np.random.default_rng(7)
    f = [rng.normal(size=(n, 3)) for n in (6, 7, 8)]
    t = np.einsum("az,bz,cz->abc", *f)
    p = product_sum(t, 3)
    assert p.error_bound < 1e-6 * np.linalg.norm(t) and p.bytes < t.nbytes / 4 and p.contract([np.ones(n) for n in t.shape]) == pytest.approx(t.sum())
    c = product_sum(t * np.exp(1j * np.arange(8)), 3)
    assert c.error_bound < 1e-6 * np.linalg.norm(t)
    # the product of 2x2 matrices needs 7 products and not 8 (Strassen)
    m = np.zeros((4, 4, 4))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                m[2 * i + j, 2 * j + k, 2 * i + k] = 1
    seven = product_sum(m, 7, starts=20, steps=3000, seed=1)
    six = product_sum(m, 6, starts=5, steps=500, seed=1)
    assert min(six.starts) > 0.05 and seven.error_bound < 0.02 and len(seven.starts) >= 1


def test_tree_tensors():
    t = smooth(6, 5)
    vectors = [np.random.default_rng(k).normal(size=6) for k in range(5)]
    for tolerance in (1e-2, 1e-5, 1e-10):
        h = TreeTensor.of(t, tolerance=tolerance)
        gap = np.linalg.norm(h.dense() - t)
        assert gap <= h.error_bound * (1 + 1e-9) + 1e-12 and h.error_bound <= tolerance * np.linalg.norm(t)
        assert h.contract(vectors) == pytest.approx(np.einsum("abcde,a,b,c,d,e", t, *vectors), abs=h.error_bound * np.prod([np.linalg.norm(v) for v in vectors]) + 1e-9)
    assert TreeTensor.of(t, tolerance=1e-5).bytes < t.nbytes / 5 and h.at([[1, 2, 3, 4, 5]])[0] == pytest.approx(t[1, 2, 3, 4, 5])
    ghz = np.zeros((2,) * 8)
    ghz[(0,) * 8] = ghz[(1,) * 8] = math.sqrt(0.5)
    g = TreeTensor.of(ghz)
    assert np.allclose(g.dense(), ghz) and max(p.shape[-1] for p in g.parts.values()) == 2


def test_trains_from_samples():
    t = smooth(8, 5)
    c = cross_train(lambda i: t[tuple(i.T)], t.shape, tolerance=1e-9)
    every = np.stack(np.unravel_index(np.arange(t.size), t.shape), axis=1)
    assert c.converged and abs(c.at(every) - t.ravel()).max() < 1e-7 and c.total() == pytest.approx(t.sum()) and c.calls < 40 * t.size
    r = np.random.default_rng(8).normal(size=(3, 4, 3))
    e = cross_train(lambda i: r[tuple(i.T)], r.shape, tolerance=1e-11)
    assert e.converged and max(e.ranks) == 3


def test_functions_on_a_billion_points():
    bits, n = 30, 2**30
    c = function_train(lambda x: np.exp(-x), 0, 5, bits)
    exact = math.expm1(-5) / math.expm1(-5 / n)
    assert c.ranks == [1] * 29 and c.total() == pytest.approx(exact, rel=1e-10) and c.bytes == 60 * 8 and c.calls < 20_000
    s = function_train(np.sin, 0, 20, bits)
    assert max(s.ranks) == 2 and s.at(digits(np.array([123456789]), bits))[0] == pytest.approx(math.sin(20 * 123456789 / n), abs=1e-9)
    g = function_train(lambda x: np.exp(-x * x) * np.cos(7 * x), -6, 6, bits, tolerance=1e-9)
    assert g.converged and g.total() * 12 / n == pytest.approx(math.sqrt(math.pi) * math.exp(-49 / 4), abs=1e-8) and max(g.ranks) < 30
    noise = cross_train(lambda i: np.sin(1e6 * np.sin(i @ (2.0 ** np.arange(20)))), (2,) * 20, max_rank=8, sweeps=2)
    assert not noise.converged and noise.sampled_error > 0.1  # says so


def test_wrong_input_is_refused():
    for f in (lambda: HMatrix.of(None, [1.0, 2.0], tolerance=0), lambda: HSS.of(np.ones((2, 3))), lambda: HSS.of([[np.nan]]), lambda: split_operator(np.eye(3), 1), lambda: tucker_fit(np.ones(3)), lambda: tucker_fit(np.ones((2, 2)), ranks=(1,)), lambda: product_sum(np.ones((2, 2)), 1),
              lambda: TreeTensor.of(np.ones(3)), lambda: cross_train(lambda i: i, (2, 2)), lambda: function_train(np.sin, 1, 0, 5), lambda: HSS.of(np.eye(4)) @ np.ones(3), lambda: HSS.of(np.eye(4)).solve(np.ones(3))):
        with pytest.raises(ValidationError):
            f()
