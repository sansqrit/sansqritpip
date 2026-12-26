"""Layouts against plain Python sets, NumPy and SciPy; the bitmap format against the official library where it is installed."""
import math
from itertools import combinations_with_replacement

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import expm

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.layouts_a35 import (Bitmap, BitMatrix, KroneckerSum, MixedMatrix, MortonMatrix, Operator, PerfectIndex, SetFamily, VersionedMatrix, bit_run, independent_blocks, pauli_operator, refined_solve, sectors, total_bytes)
from sansqrit.quantum.circuit_ir import CircuitIR


# ------------------------------------------------------------------ sets of numbers
def samples():
    rng = np.random.default_rng(1)
    return [set(), {0}, {2**32 - 1}, set(range(100, 70_000)), set(rng.integers(0, 2**32, 3000).tolist()), set(rng.integers(0, 65536, 30_000).tolist()), set(range(0, 200_000, 2)), set(range(5)) | {70_000, 200_000} | set(range(131072, 131072 + 4097)), set(rng.integers(0, 300_000, 5000).tolist())]


def test_bitmaps_against_sets():
    sets = samples()
    maps = [Bitmap(s) for s in sets]
    for s, m in zip(sets, maps):
        assert len(m) == len(s) and m.array().tolist() == sorted(s) and Bitmap.from_bytes(m.to_bytes()) == m
        some = np.array([0, 1, 101, 69_999, 70_000, 2**32 - 1, *list(s)[:50]])
        assert m.contains(some).tolist() == [int(x) in s for x in some]
    for (s, a), (t, b) in combinations_with_replacement(zip(sets, maps), 2):
        assert (a & b).array().tolist() == sorted(s & t) and (a | b) == Bitmap(s | t) and (a ^ b) == Bitmap(s ^ t) and (a - b) == Bitmap(s - t)
    assert Bitmap(range(1000, 60_000)).bytes < 20 and Bitmap(range(0, 65536, 2)).bytes < 8300


def test_bitmaps_of_the_official_library():
    pyroaring = pytest.importorskip("pyroaring")
    for s in samples():
        other = pyroaring.BitMap(s)
        assert Bitmap.from_bytes(other.serialize()).array().tolist() == sorted(s) and set(pyroaring.BitMap.deserialize(Bitmap(s).to_bytes())) == s
        other.run_optimize()
        assert Bitmap(s).to_bytes() == other.serialize()


def test_damaged_bitmaps_are_refused():
    good = Bitmap([1, 5, 70_000, *range(200_000, 201_000)]).to_bytes()
    for bad in (b"", b"abcd", good[:-1], good + b"x", b"\0" * 8, good[:9] + b"\xff\xff" + good[11:]):
        with pytest.raises(ValidationError):
            Bitmap.from_bytes(bad)
    with pytest.raises(ValidationError):
        Bitmap([-1])


@pytest.mark.parametrize("n", [0, 1, 50, 20_000])
def test_perfect_index(n):
    rng = np.random.default_rng(n)
    keys = rng.choice(2**62, n, replace=False).astype(np.uint64)
    p = PerfectIndex(keys)
    assert np.array_equal(np.sort(p.find(keys)), np.arange(n)) if n else p.find([5])[0] == -1
    marked = PerfectIndex(keys, check_bits=16)
    if n:
        assert np.array_equal(marked.find(keys), p.find(keys))
    strange = rng.integers(2**62, 2**63, 20_000).astype(np.uint64)
    assert (marked.find(strange) >= 0).mean() < 0.001
    if n > 1000:
        assert 8 * p.bytes / n < 5  # the keys themselves need 64 bits
    with pytest.raises(ValidationError):
        PerfectIndex([1, 1])


# ------------------------------------------------------------------ versions and order
def test_versions_share_what_did_not_change():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(100, 70))
    versions, plain = [VersionedMatrix.of(a, tile=8)], [a.copy()]
    for _ in range(40):
        i, j, v = int(rng.integers(100)), int(rng.integers(70)), float(rng.normal())
        b = plain[-1].copy()
        b[i, j] = v
        versions.append(versions[-1].set(i, j, v))
        plain.append(b)
        assert versions[-1].at(i, j) == v and versions[-1].changed(versions[-2]) == [(i // 8 * 8, j // 8 * 8)]
    x = rng.normal(size=70)
    for m, b in zip(versions[::10], plain[::10]):
        assert np.array_equal(m.dense(), b) and np.allclose(m @ x, b @ x)
    assert total_bytes(versions) < 1.5 * versions[0].bytes < 0.1 * 41 * a.nbytes * 1.5
    empty = VersionedMatrix.of(np.zeros((50, 50)))
    one = empty.set(20, 30, 1.0)
    assert empty.bytes == 0 and one.dense().sum() == 1 and one.set(20, 30, 0.0).root is None and empty.at(1, 1) == 0
    with pytest.raises(ValueError):
        next(iter(one._tiles()))[2][0, 0] = 5  # nobody can change an old version
    for f in (lambda: one.set(50, 0, 1), lambda: one.set(0, 0, 1j), lambda: one.changed(versions[0]), lambda: one @ np.ones(3)):
        with pytest.raises(ValidationError):
            f()


def test_order_along_a_curve():
    rng = np.random.default_rng(3)
    for m in (sparse.random(300, 500, 0.02, random_state=1), sparse.eye(1000) * 1j, sparse.csr_matrix((4, 5)), sparse.kron(sparse.eye(40), np.ones((16, 16))), sparse.coo_matrix(([1.0, 2.0], ([0, 2**31], [2**31 + 5, 3])), shape=(2**32, 2**32))):
        z = MortonMatrix(m)
        r, c, v = z.entries()
        assert (sparse.coo_matrix((v, (r, c)), shape=m.shape) != m.tocsr()).nnz == 0 if max(m.shape) < 10_000 else sorted(zip(r.tolist(), c.tolist(), v.tolist())) == [(0, 2**31 + 5, 1.0), (2**31, 3, 2.0)]
        if max(m.shape) < 10_000:
            x = rng.normal(size=m.shape[1])
            assert np.allclose(z @ x, m @ x) and np.array_equal(z.dense(), m.toarray())
    big = sparse.random(4096, 4096, 0.003, random_state=2).tocsr()
    z = MortonMatrix(big)
    part, read = z.square(1024, 2048, 256)
    assert np.array_equal(part, big[1024:1280, 2048:2304].toarray()) and read < big.nnz / 30
    assert z.bytes < 0.95 * (big.data.nbytes + big.indices.nbytes + big.indptr.nbytes)
    with pytest.raises(ValidationError):
        z.square(3, 0, 256)


# ------------------------------------------------------------------ bits
def test_bit_matrices():
    rng = np.random.default_rng(4)
    for m, n, k in ((5, 7, 3), (64, 64, 64), (130, 200, 77), (1, 1, 1)):
        a, b = rng.integers(0, 2, (m, n)), rng.integers(0, 2, (n, k))
        p, q = BitMatrix(a), BitMatrix(b)
        assert np.array_equal((p @ q).dense(), a @ b % 2) and np.array_equal(p.T.dense(), a.T) and np.array_equal((p ^ p).dense(), 0 * a) and np.array_equal(p.dense(), a)
        x = rng.integers(0, 2, n)
        s = p.solve(a @ x % 2)
        assert np.array_equal(a @ s % 2, a @ x % 2)
    low = rng.integers(0, 2, (90, 20)) @ rng.integers(0, 2, (20, 100)) % 2
    from sansqrit.qec_a22 import gf2_rank
    assert BitMatrix(low).rank == gf2_rank(low) <= 20
    assert BitMatrix([[1, 1], [1, 1]]).solve([1, 0]) is None
    assert BitMatrix(np.ones((64, 640))).bytes == 64 * 80


def test_many_inputs_at_once():
    from sansqrit.quantum.simulator import circuit_unitary
    c = CircuitIR(5).x(0).cx(0, 3).append("SWAP", [1, 4]).append("Toffoli", [0, 1, 2]).append("Fredkin", [2, 3, 4]).x(4).cx(4, 0)
    every = np.array([[b >> q & 1 for q in range(5)] for b in range(32)])
    out = bit_run(c, every) @ (1 << np.arange(5))
    assert np.array_equal(abs(circuit_unitary(c))[out, np.arange(32)], np.ones(32))
    many = np.random.default_rng(5).integers(0, 2, (1000, 5))
    assert np.array_equal(bit_run(c, many), bit_run(c, every)[many @ (1 << np.arange(5))])
    with pytest.raises(ValidationError):
        bit_run(CircuitIR(1).h(0), [[0]])


def test_families_of_sets():
    rng, f = np.random.default_rng(6), SetFamily()
    make = lambda: {tuple(sorted(rng.choice(12, rng.integers(0, 6), replace=False).tolist())) for _ in range(rng.integers(1, 40))}
    for _ in range(15):
        a, b = make(), make()
        x, y = f.of(a), f.of(b)
        assert set(f.sets(x)) == a and f.count(x) == len(a) and set(f.sets(f.union(x, y))) == a | b and set(f.sets(f.intersection(x, y))) == a & b and set(f.sets(f.difference(x, y))) == a - b
        assert f.union(x, y) == f.of(a | b) and all(f.contains(x, s) == (s in a) for s in b | a | {()})  # equal families are the same number
    assert f.of([]) == f.EMPTY and f.of([()]) == f.UNIT
    # one excitation somewhere on 300 qubits: one node per qubit
    w = f.of([(k,) for k in range(300)])
    assert f.size(w) == 300 and f.count(w) == 300 and f.bytes(w) == 3600
    many = SetFamily()
    low = many.of([()])
    for v in range(199, -1, -1):  # all subsets of 200 elements
        low = many._node(v, low, low)
    assert many.count(low) == 2**200 and many.size(low) == 200
    with pytest.raises(ResourceLimitExceeded):
        many.sets(low)
    with pytest.raises(ResourceLimitExceeded):
        SetFamily(max_nodes=5).of([(k, k + 1) for k in range(10)])


# ------------------------------------------------------------------ blocks
def test_independent_blocks():
    rng = np.random.default_rng(7)
    parts = [rng.normal(size=(k, k)) for k in (3, 5, 1, 8)]
    parts = [p + p.T + 20 * np.eye(len(p)) for p in parts]
    a = sparse.block_diag(parts).toarray()
    order = rng.permutation(17)
    a = a[order][:, order]
    b, x = independent_blocks(a), rng.normal(size=17)
    assert sorted(len(m) for m in b.blocks) == [1, 3, 5, 8] and np.array_equal(b.dense(), a) and np.allclose(b @ x, a @ x)
    assert np.allclose(b.eigenvalues(), np.linalg.eigvalsh(a)) and np.allclose(b.exp(0.1).dense(), expm(0.1 * a)) and np.allclose(b.inverse() @ (a @ x), x) and b.bytes < a.nbytes / 2
    assert len(independent_blocks(np.ones((4, 4))).blocks) == 1
    with pytest.raises(ValidationError):
        independent_blocks(np.zeros((3, 3))).inverse()


def heisenberg(n):
    terms = {}
    for q in range(n):
        for p in "XYZ":
            w = ["I"] * n
            w[q] = w[(q + 1) % n] = p
            terms["".join(w)] = 1.0
    return terms


def test_sectors_of_a_spin_ring():
    n = 8
    from sansqrit.quantum.observables import PauliSum
    op = pauli_operator(heisenberg(n))
    a = np.stack([op @ e for e in np.eye(2**n)], axis=1)
    want = sum(np.asarray(v) * _word(w) for w, v in heisenberg(n).items())
    assert np.allclose(a, want) and PauliSum is not None
    states = np.arange(2**n)
    ones = np.array([b.bit_count() for b in states.tolist()])
    shift = (states << 1 | states >> (n - 1)) & (2**n - 1)
    full = np.linalg.eigvalsh(a)
    number, both = sectors(a.real, ones), sectors(a.real, ones, shift=shift)
    assert [len(b) for b in number.blocks] == [math.comb(n, k) for k in range(n + 1)] and number.labels == list(range(9))
    assert np.allclose(number.eigenvalues(), full) and np.allclose(both.eigenvalues(), full, atol=1e-9) and max(len(b) for b in both.blocks) == 10
    x = np.random.default_rng(8).normal(size=2**n)
    assert np.allclose(both @ x, a @ x) and np.allclose(both.exp(-0.3j) @ x, expm(-0.3j * a) @ x)
    # the states of a phase really get this phase
    v = both.bases[5].toarray()
    phase = both.labels[5][1]
    moved = np.zeros_like(v)
    moved[shift] = v
    assert np.allclose(moved, np.exp(2j * np.pi * phase) * v)
    for bad in (dict(charges=states), dict(charges=ones, shift=states[::-1] ^ 1), dict(charges=ones[:5]), dict(shift=[0] * 256)):
        with pytest.raises(ValidationError):
            sectors(a, **bad)
    with pytest.raises(ResourceLimitExceeded):
        sectors(a, ones, max_block=20)


def _word(w):
    m = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
    out = np.eye(1)
    for c in w:
        out = np.kron(out, m[c])
    return out


def test_sums_over_factors():
    rng = np.random.default_rng(9)
    parts = [rng.normal(size=(k, k)) for k in (2, 3, 4)]
    parts = [p + p.T + 9 * np.eye(len(p)) for p in parts]
    k, x = KroneckerSum(parts), rng.normal(size=24)
    a = sum(np.kron(np.kron(np.eye(math.prod([2, 3, 4][:j])), p), np.eye(math.prod([2, 3, 4][j + 1:]))) for j, p in enumerate(parts))
    assert np.allclose(k.dense(), a) and np.allclose(k @ x, a @ x) and np.allclose(k.exp_apply(-0.2j, x), expm(-0.2j * a) @ x) and np.allclose(k.eigenvalues(), np.linalg.eigvalsh(a)) and np.allclose(k.solve(x), np.linalg.solve(a, x))
    assert KroneckerSum([np.eye(2)] * 20).bytes == 640
    with pytest.raises(ValidationError, match="singular"):
        KroneckerSum([np.diag([1.0, 2]), np.diag([-1.0, 3])]).solve(np.ones(4))


def test_operators_without_a_matrix():
    a = np.random.default_rng(10).normal(size=(6, 6))
    assert Operator((6, 6), lambda x: a @ x).check(a) < 1e-14
    with pytest.raises(ValidationError, match="linear"):
        Operator((6, 6), lambda x: a @ x + 1).check(a)
    with pytest.raises(ValidationError):
        Operator((6, 6), lambda x: x[:3]) @ np.ones(6)
    big = pauli_operator({"X" + "I" * 14 + "Z": 2.0, "Y" * 16: 0.5})
    x = np.zeros(1 << 16)
    x[1] = 1
    y = big @ x
    assert y[1 | 1 << 15] == -2 and abs(y[0xFFFE]) == 0.5 and np.count_nonzero(y) == 2


# ------------------------------------------------------------------ precision
@pytest.mark.parametrize("complex_numbers", [False, True])
def test_mixed_precision_keeps_its_limit(complex_numbers):
    rng = np.random.default_rng(11)
    a = rng.normal(size=(300, 280)) * np.exp(-0.05 * abs(np.arange(300)[:, None] - np.arange(280)))
    if complex_numbers:
        a = a * np.exp(1j * rng.uniform(0, 6, a.shape))
    shares = []
    for tolerance in (1e-3, 3e-6, 1e-9):
        m = MixedMatrix(a, tolerance=tolerance, tile=32)
        assert m.error_bound <= 1.01 * tolerance * np.linalg.norm(a) + 1e-9
        for size in (1, 1e30, 1e-30):
            x = rng.normal(size=280) * size
            assert np.linalg.norm(m @ x - a @ x) <= m.error_bound * np.linalg.norm(x)
        shares.append(m.single_share)
    assert shares[0] == 1 > shares[1] > shares[2] and MixedMatrix(a, tolerance=1e-3).bytes < 0.52 * a.nbytes
    tiny = MixedMatrix(np.array([[1e-40, 1.0]]), tolerance=1e-3, tile=1)  # would vanish in single precision
    assert (tiny @ np.array([1.0, 0.0]))[0] == 1e-40


def test_solving_with_a_single_precision_factorization():
    rng = np.random.default_rng(12)
    a = rng.normal(size=(120, 120)) + 15 * np.eye(120)
    b = rng.normal(size=120)
    r = refined_solve(a, b)
    assert r["factored_in"] == "single" and 1 <= r["steps"] <= 6 and np.allclose(r["x"], np.linalg.solve(a, b), rtol=1e-12, atol=1e-13) and r["backward_error"] < 1e-13
    hard = np.vander(np.linspace(0.1, 1, 16))  # condition number near 1e13
    h = refined_solve(hard, np.ones(16))
    assert h["factored_in"] == "double" and h["backward_error"] < 1e-14
    assert np.allclose(refined_solve(a + 1j * np.eye(120), b)["x"], np.linalg.solve(a + 1j * np.eye(120), b))
    with pytest.raises(ValidationError):
        refined_solve(np.zeros((2, 2)), np.ones(2))
