"""Alpha 47: weighted folding in the matrix engine. Cases follow the owner's folding handoff, through the public routes."""
import itertools
from fractions import Fraction

import numpy as np
import pytest

from sansqrit import MatrixEngine, SparseMatrix
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.exactforms_a35 import Cyclo
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.weighted_dd import DDManager, DDMatrix, decode_dd, encode_dd


def ones(n):
    return np.ones((n, n), int)


def test_all_binary_2x2_products_and_shared_patterns():
    e, raw, shapes = MatrixEngine(), set(), set()
    seeds = [np.array(bits).reshape(2, 2) for bits in itertools.product((0, 1), repeat=4)]
    for a, b in itertools.product(seeds, repeat=2):
        p = e.multiply(e.fold(a), e.fold(b))
        want = a @ b
        assert all(p.entry(i, j) == int(want[i, j]) for i in range(2) for j in range(2))
        raw.add(tuple(want.reshape(-1)))
        shapes.add(p.edge[0])
    assert (len(raw), len(shapes)) == (45, 36)
    one, six = e.fold(ones(2)), e.fold(6 * ones(2))
    assert one.edge[0] == six.edge[0] and six.edge[1] == 6 and one.edge[1] == 1


def test_new_pattern_order_and_outer_factors():
    e = MatrixEngine()
    a = e.fold([[1, 1], [0, 1]])
    square = e.multiply(a, a)
    assert square.to_dense().tolist() == [[1, 2], [0, 1]] and square.edge[0] != a.edge[0]
    hits = e.fold_stats()["exact"]["multiply_hits"]
    assert e.multiply(a, a) == square and e.fold_stats()["exact"]["multiply_hits"] == hits + 1
    b = e.fold([[1, 0], [1, 1]])
    assert e.multiply(a, b).to_dense().tolist() != e.multiply(b, a).to_dense().tolist()
    u = e.folds(exact=True).uniform(7)
    first = e.multiply(u, u)
    before = dict(e.fold_stats()["exact"])
    other = e.multiply(u.scale(2), u.scale(3))
    after = e.fold_stats()["exact"]
    assert other.edge[0] == u.edge[0] and other.edge[1] == 6 * 2**7 and first.edge[1] == 2**7
    assert after["multiply_hits"] == before["multiply_hits"] + 1 and after["multiply_misses"] == before["multiply_misses"]


def test_ten_by_ten_is_padded_inside_and_keeps_its_shape():
    e = MatrixEngine()
    a = e.fold(ones(10))
    p = e.multiply(a, a)
    assert p.shape == (10, 10) and p.width == 4 and (p.to_dense() == 10).all()
    assert p.edge == (a.edge[0], a.edge[1] * 10) and p.nnz == 100
    whole = DDMatrix(p.manager, p.width, p.edge)  # the 16 x 16 backing
    assert sum(1 for i in range(16) for j in range(16) if whole.entry(i, j) == 0) == 156
    x = np.array([[(3 * i + 2 * j + 1) % 7 - 3 for j in range(10)] for i in range(10)])
    y = np.array([[(i * j + 2 * i + j) % 5 - 2 for j in range(10)] for i in range(10)])
    q = e.multiply(e.fold(x), e.fold(y))
    assert np.array_equal(q.to_dense().astype(complex), x @ y)
    for bad in ((10, 0), (0, 10), (-1, 0)):
        with pytest.raises(ValidationError):
            q.entry(*bad)


def test_rectangles_of_different_depth():
    e, rng = MatrixEngine(), np.random.default_rng(1)
    a, b = rng.integers(-3, 4, (10, 3)), rng.integers(-3, 4, (3, 20))
    p = e.multiply(e.fold(a), e.fold(b))
    assert p.shape == (10, 20) and np.array_equal(p.to_dense().astype(complex), a @ b)
    assert np.array_equal((e.fold(a) + e.fold(2 * a)).to_dense().astype(complex), 3 * a)
    with pytest.raises(ValidationError):
        e.multiply(e.fold(a), e.fold(a))


def test_hundred_qubits_cold_warm_entries_and_block():
    e = MatrixEngine()
    m = e.folds(exact=True)
    s = m.uniform(100)
    assert s.node_count == 100
    nodes = len(m.nodes)
    p = e.multiply(s, s)
    cold = dict(e.fold_stats()["exact"])
    assert cold["multiply_misses"] == 100 and len(m.nodes) == nodes and p.edge == (s.edge[0], p.edge[1]) and p.edge[1] == 1 << 100
    assert e.multiply(s, s) == p
    warm = e.fold_stats()["exact"]
    assert (warm["multiply_hits"] - cold["multiply_hits"], warm["multiply_misses"] - cold["multiply_misses"]) == (1, 0)
    for at in ((0, 0), (1, 2), ((1 << 100) - 1,) * 2):
        assert p.entry(*at) == 1 << 100
    view = p.block(459, 997, 10)
    assert view.width == 90 and view.shape == (1 << 90,) * 2 and view.entry(0, 0) == 1 << 100 and view.node_count == 90
    with pytest.raises(ResourceLimitExceeded):
        p.to_dense()
    assert p.entry(5, 5) == 1 << 100  # still usable after the refusal
    assert p.nnz == 4**100


def test_deferred_product_answers_entries_without_building_it():
    e, rng = MatrixEngine(), np.random.default_rng(2)
    mats = [rng.integers(-2, 3, (6, 6)) for _ in range(3)]
    folded = [e.fold(x) for x in mats]
    later = e.deferred(*folded)
    assert later.shape == (6, 6)
    want = mats[0] @ mats[1] @ mats[2]
    assert all(later.entry(i, j) == int(want[i, j]) for i in range(6) for j in range(6))
    assert np.array_equal(later.evaluate().to_dense().astype(complex), want)
    s = e.folds(exact=True).uniform(100)
    before = len(e.folds(exact=True).nodes)
    huge = e.deferred(s, s)
    assert huge.entry(3, 5) == 1 << 100 and len(e.folds(exact=True).nodes) == before
    with pytest.raises(ValidationError):
        e.deferred(folded[0])


def test_plain_whole_numbers_stay_exact_in_every_route():
    e, rng = MatrixEngine(), np.random.default_rng(5)
    a, b, c = (rng.integers(-3, 4, (4, 4)) for _ in range(3))
    later = e.deferred(a, b, c)
    assert later.factors[0].manager.exact and all(later.entry(i, j) == int((a @ b @ c)[i, j]) for i in range(4) for j in range(4))
    out, how = e.multiply_adaptive(SparseMatrix.from_dense(a), SparseMatrix.from_dense(b), method="folded")
    assert how == "folded" and not out.manager.exact


def test_exact_clifford_t_folds_back_to_the_identity():
    e = MatrixEngine()
    c = CircuitIR(3).h(0).t(0).cx(0, 1).s(1).h(2).cz(2, 0).t(2).h(1).ccx(0, 1, 2).sx(1)
    u = e.fold_circuit(c, exact=True)
    assert np.allclose(u.to_dense().astype(complex), c.unitary_matrix(), atol=1e-12)
    back = e.fold_circuit(CircuitIR(3).sx(1).sx(1).sx(1).ccx(0, 1, 2).h(1).tdg(2).cz(2, 0).h(2).sdg(1).cx(0, 1).tdg(0).h(0), exact=True)
    identity = e.folds(exact=True).identity(3)
    assert e.multiply(back, u) == identity and identity.node_count == 3
    plain = e.fold_circuit(c)
    assert np.allclose(plain.to_dense(), c.unitary_matrix(), atol=1e-12)
    with pytest.raises(ValidationError):
        e.fold_circuit(CircuitIR(1).ry(0.3, 0), exact=True)


def test_tensor_factors_of_a_hundred_qubits():
    e = MatrixEngine()
    h = e.fold_circuit(CircuitIR(1).h(0), exact=True)
    big = h
    for _ in range(99):
        big = e.tensor_product(big, h)
    assert big.shape == (1 << 100,) * 2 and big.node_count == 100
    square = e.multiply(big, big)
    assert square == e.folds(exact=True).identity(100)
    assert square.entry(7, 7) == 1 and square.entry(7, 8) == 0
    assert big.entry(0, 0) == Cyclo(1, [Fraction(1, 2**50)])
    small = e.tensor_product(e.fold([[1, 2], [3, 4]]), e.fold([[0, 1], [1, 0]]))
    assert np.array_equal(small.to_dense().astype(complex), np.kron([[1, 2], [3, 4]], [[0, 1], [1, 0]]))


def test_engine_routes_folded_operands_and_leaves_ordinary_ones_alone():
    e, rng = MatrixEngine(), np.random.default_rng(3)
    a, b = rng.standard_normal((8, 8)), rng.standard_normal((8, 8))
    x, y = SparseMatrix.from_dense(a), SparseMatrix.from_dense(b)
    plain = e.multiply(x, y)
    assert isinstance(plain, SparseMatrix) and np.allclose(plain.to_dense(), a @ b)
    out, how = e.multiply_adaptive(x, y)
    assert how == "dense" and isinstance(out, SparseMatrix)
    fa = e.fold(a)
    mixed = e.multiply(fa, y)
    assert isinstance(mixed, DDMatrix) and np.allclose(mixed.to_dense(), a @ b)
    assert np.allclose((fa @ b).to_dense(), a @ b) and e.multiply_adaptive(x, fa)[1] == "folded"
    assert e.multiply_adaptive(x, y, method="folded")[1] == "folded"
    with pytest.raises(ValidationError):
        e.multiply_adaptive(x, fa, method="dense")
    assert [p.shape for p in e.multiply_batch([(fa, fa), (x, y)])] == [(8, 8), (8, 8)]


def test_auto_uses_folding_only_where_the_others_refuse():
    e = MatrixEngine(max_terms=100)
    same = SparseMatrix.from_dense(ones(64))
    out, how = e.multiply_adaptive(same, same, max_bytes=1024)
    assert how == "folded" and out.shape == (64, 64) and out.entry(10, 20) == 64 and out.nnz == 4096
    result, trace = e.multiply_chain([same, same, same], max_bytes=1024)
    assert [s["method"] for s in trace["steps"]] == ["folded", "folded"] and result.entry(0, 0) == 64 * 64
    rng = np.random.default_rng(4)
    r = SparseMatrix.from_dense(rng.standard_normal((64, 64)))
    small = MatrixEngine(max_terms=100, max_fold_nodes=200)
    with pytest.raises(ResourceLimitExceeded):
        small.multiply_adaptive(r, r, max_bytes=1024)
    with pytest.raises(ResourceLimitExceeded):
        e.multiply_adaptive(same, same, method="csr", max_bytes=1024)


def test_lanes_managers_and_refusals():
    e = MatrixEngine()
    whole, rounded = e.fold([[1, 0], [0, 1]]), e.fold([[0.5, 0], [0, 0.5]])
    assert whole.manager.exact and not rounded.manager.exact
    with pytest.raises(ValidationError):
        e.multiply(whole, rounded)
    with pytest.raises(ValidationError):
        e.fold([[0.1]], exact=True)
    assert e.fold(np.array([[1.0, 2j]]), exact=True).entry(0, 1) == Cyclo(4, [0, 2])
    assert e.fold([[Fraction(1, 3)]]).entry(0, 0) == Fraction(1, 3)
    mine = DDManager().from_dense([[1, 2], [3, 4]])  # a matrix of another manager is copied in
    assert np.allclose(e.multiply(mine, rounded).to_dense(), [[0.5, 1], [1.5, 2]])
    zero = e.fold(np.zeros((5, 5), int))
    assert zero.nnz == 0 and e.multiply(zero, zero).edge[1] == 0
    with pytest.raises(ValidationError):
        e.fold(ones(10)).block(3, 3, 2)
    for bad in (np.zeros((0, 2)), np.ones(3), [[float("nan")]]):
        with pytest.raises(ValidationError):
            e.fold(bad)
    old = e.fold(ones(4))
    e.clear_folds()
    assert old.entry(0, 0) == 1 and e.multiply(old, e.fold(ones(4))).entry(0, 0) == 4


def test_padded_matrix_is_stored_with_its_shape():
    a = DDManager().fold(np.arange(15, dtype=float).reshape(3, 5))
    raw = encode_dd(a)
    back = decode_dd(raw)
    assert back.shape == (3, 5) and np.allclose(back.to_dense(), a.to_dense())
    with pytest.raises(ValidationError):
        decode_dd(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValidationError):
        encode_dd(MatrixEngine().fold([[1]]))


def test_products_are_remembered_between_calls():
    from sansqrit.cache_a31 import SubgraphCache
    m = DDManager()
    a = m.from_dense(np.random.default_rng(5).standard_normal((8, 8)))
    first = a @ a
    misses = m.stats["multiply_misses"]
    assert a @ a == first and m.stats["multiply_misses"] == misses
    kept = SubgraphCache(3)
    kept.matrix(CircuitIR(3).h(0).h(1).h(2).t(0))
    assert len(kept._dd._mul) > 0
    bounded = DDManager(max_cached=1)
    b = bounded.from_dense(np.eye(4))
    assert (b @ b).entry(1, 1) == 1 and (b @ b).entry(2, 2) == 1
