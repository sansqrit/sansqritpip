"""Exact and repeated matrices: everything comes back as it was, and products agree with the plain matrix."""
import math
from fractions import Fraction

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.exactforms_a35 import AngleMatrix, BlockBook, Cyclo, DyadicMatrix, GrammarMatrix, LocalBook, ValueBook, cyclo_product, cyclotomic, fourier, grammar
from sansqrit.quantum.circuit_ir import CircuitIR, qft_circuit
from sansqrit.quantum.parameters import Parameter
from sansqrit.quantum.simulator import circuit_unitary


# ------------------------------------------------------------------ roots of unity
def test_cyclotomic_polynomials():
    assert cyclotomic(1) == (-1, 1) and cyclotomic(6) == (1, -1, 1) and cyclotomic(12) == (1, 0, -1, 0, 1) and min(cyclotomic(105)) == -2  # the first with a coefficient other than 0 and 1
    for n in range(1, 40):
        z = np.exp(2j * np.pi / n)
        assert abs(sum(c * z**k for k, c in enumerate(cyclotomic(n)))) < 1e-9 and len(cyclotomic(n)) - 1 == sum(math.gcd(k, n) == 1 for k in range(1, n + 1))


@pytest.mark.parametrize("n", [1, 3, 5, 8, 12, 15])
def test_field_arithmetic(n):
    rng = np.random.default_rng(n)
    d = len(cyclotomic(n)) - 1
    make = lambda: Cyclo(n, [Fraction(int(a), int(b)) for a, b in zip(rng.integers(-5, 6, d), rng.integers(1, 5, d))])
    for _ in range(8):
        a, b, c = make(), make(), make()
        for got, want in ((a + b, complex(a) + complex(b)), (a * b, complex(a) * complex(b)), (a - 2, complex(a) - 2), (3 - a, 3 - complex(a)), (a.conjugate(), complex(a).conjugate())):
            assert complex(got) == pytest.approx(want, abs=1e-9)
        assert a * (b + c) == a * b + a * c and (a * b) * c == a * (b * c)
        if b != 0:
            assert a / b * b == a and b * b.inverse() == 1 and b**-2 * b**2 == 1
    assert Cyclo.root(n) ** n == 1 and sum((Cyclo.root(n, k) for k in range(n)), Cyclo(1, [0])) == (1 if n == 1 else 0)


def test_roots_and_fields():
    for k in (1, 2, 3, 5, 6, 7, 11, 12, 21, 50):
        r = Cyclo.sqrt(k)
        assert r * r == k and complex(r) == pytest.approx(math.sqrt(k))
    assert Cyclo.root(4) == Cyclo.root(8, 2) and hash(Cyclo.root(4)) == hash(Cyclo.root(8, 2)) and hash(Cyclo.root(12, 6)) == hash(Cyclo(1, [-1])) and Cyclo.root(3) != Cyclo.root(5)
    golden = Cyclo.root(5) + Cyclo.root(5, 4)
    assert golden * golden + golden == 1  # the reciprocal of the golden ratio, exact
    with pytest.raises(ZeroDivisionError):
        1 / Cyclo(5, [0])
    for n in (3, 5, 6):
        f = fourier(n)
        turned = [[f[j][i].conjugate() for j in range(n)] for i in range(n)]
        assert cyclo_product(f, turned) == [[Cyclo(1, [int(i == j)]) for j in range(n)] for i in range(n)]


# ------------------------------------------------------------------ dictionaries
def test_value_books_keep_every_bit():
    qft = circuit_unitary(qft_circuit(4))
    t = circuit_unitary(CircuitIR(3).h(0).t(0).cx(0, 1).h(2).s(2).cx(2, 1))
    rng = np.random.default_rng(1)
    odd = np.array([[0.0, -0.0, 1e-300], [np.pi, 1j, -1j]])
    for a in (qft, t, odd, np.zeros((3, 4)), np.eye(300), rng.normal(size=(20, 30))):
        b = ValueBook.of(a, keep_signs=True)
        assert np.array_equal(ValueBook.of(a).dense(), a) and b.dense().tobytes() == np.asarray(a, complex).tobytes()
        x = rng.normal(size=a.shape[1])
        assert np.allclose(b @ x, a @ x)
    v = ValueBook.of(np.array([[0.5, math.sqrt(0.5), 0.25j], [math.sqrt(0.5) * (1 + 1j), -1, 0.1]]))
    known = {complex(x): n for x, n in zip(v.values, v.numbers)}
    assert known[0.5] == Fraction(1, 2) and known[math.sqrt(0.5)] == Cyclo.sqrt(2) / 2 and known[0.1] is None and not v.known()
    assert ValueBook.of(t).known() and ValueBook.of(t).gap < 1e-15 and ValueBook.of(np.kron(np.eye(64), t)).bytes < 0.3 * 20 * 2048  # compressed rows: 20 bytes per entry


def test_dyadic_numbers():
    rng = np.random.default_rng(2)
    a, b = rng.integers(-7, 8, (12, 9)) / 8, (rng.integers(-3, 4, (9, 5)) + 1j * rng.integers(-3, 4, (9, 5))) / 4
    p, q = DyadicMatrix.of(a), DyadicMatrix.of(b)
    assert np.array_equal(p.dense(), a) and np.array_equal(q.dense(), b) and p.power == 3 and p.bits == 4 and p.bytes < a.nbytes / 6
    assert np.array_equal(p.dot(q).dense(), a @ b)
    for special in (np.zeros((2, 2)), np.array([[1.0, 2.0**40]]), np.array([[-(2.0**-30)]])):
        assert np.array_equal(DyadicMatrix.of(special).dense(), special)
    long = np.array([[1 / 3]])  # every float is dyadic, this one needs all its bits
    assert np.array_equal(DyadicMatrix.of(long, max_bits=63).dense(), long)
    with pytest.raises(ValidationError):
        DyadicMatrix.of(np.array([[1.0, 2.0**-70]]))
    big = DyadicMatrix.of(np.array([[2.0**30 + 1]]))
    with pytest.raises(ResourceLimitExceeded):
        big.dot(big)


# ------------------------------------------------------------------ angles
def test_one_matrix_for_all_angles():
    a, b = Parameter("a"), Parameter("b")
    c = CircuitIR(3).h(0).append("Rx", [0], [a]).cx(0, 1).append("Rz", [1], [2 * b + 0.3]).append("RZZ", [1, 2], [a]).append("Phase", [2], [b]).append("Ry", [2], [-a]).append("RXX", [0, 2], [b])
    m = AngleMatrix.of(c)
    rng = np.random.default_rng(3)
    rows = rng.uniform(-7, 7, (6, 2))
    order = [m.names.index("a"), m.names.index("b")]
    stack = m.at(rows[:, np.argsort(order)])
    for row, got in zip(rows, stack):
        want = circuit_unitary(c.bind({a: row[0], b: row[1]}))
        assert np.allclose(got, want, atol=1e-12) and np.allclose(m.at({"a": row[0], "b": row[1]}), want)
    at, eps = {"a": 0.4, "b": -1.1}, 1e-5
    for name in "ab":
        step = (m.at({**at, name: at[name] + eps}) - m.at({**at, name: at[name] - eps})) / (2 * eps)
        assert np.allclose(m.derivative(name).at(at), step, atol=1e-8)
    twice = m @ m
    assert np.allclose(twice.at(at), m.at(at) @ m.at(at)) and np.allclose((m @ np.eye(8)[0]).at(at), m.at(at)[:, 0])
    assert np.allclose(AngleMatrix.of(CircuitIR(1).h(0)).at([]), circuit_unitary(CircuitIR(1).h(0)))
    assert not AngleMatrix(["a"], {(0,): np.eye(2)}).derivative("a").at([1.0]).any()
    # the same rotation many times: terms grow linearly and not like powers of two
    line = CircuitIR(1)
    for _ in range(40):
        line.append("Rx", [0], [a]).h(0)
    assert len(AngleMatrix.of(line).terms) <= 81
    with pytest.raises(ResourceLimitExceeded):
        AngleMatrix.of(c, max_terms=3)
    for bad in (CircuitIR(1).append("Rx", [0], [a * b]), CircuitIR(1).append("Rx", [0], [0.5 * a]), CircuitIR(1).append("Rx", [0], [a * a]), CircuitIR(1, 1).measure(0, 0)):
        with pytest.raises(ValidationError):
            AngleMatrix.of(bad)


# ------------------------------------------------------------------ equal blocks
def test_blocks_are_found_again_in_every_form():
    rng = np.random.default_rng(4)
    b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    book = BlockBook(4)
    assert book.put(b) == (0, 1, "plain")
    for f, form in ((-1, "plain"), (2, "transposed"), (1j, "conjugated"), (-0.5j, "adjoint")):
        want = book.get(0, f, form)
        number, factor, name = book.put(want)
        assert number == 0 and np.array_equal(book.get(number, factor, name), want)
    assert len(book.blocks) == 1 and book.found == 4 and book.put(np.zeros((4, 4)))[0] == -1
    assert book.put(b + 1e-7)[0] == 1  # close is not equal
    # a factor that rounds: exact books keep a new block, others report the difference
    phase = np.exp(0.7j) * b
    near = BlockBook(4, exact=False)
    near.put(b)
    assert near.put(phase)[0] == 0 and abs(near.get(*near.put(phase)) - phase).max() <= 1e-14 * abs(phase).max()


def test_the_same_block_from_different_forms():
    from scipy.sparse import csr_matrix

    from sansqrit.weighted_dd import DDManager
    u = circuit_unitary(CircuitIR(3).h(0).cx(0, 1).t(2))
    book = BlockBook(8, exact=False)
    assert [book.put(x)[0] for x in (u, csr_matrix(u), DDManager().from_dense(u), 1j * u)] == [0] * 4 and len(book.blocks) == 1


def test_whole_matrices_from_blocks():
    rng = np.random.default_rng(5)
    q = circuit_unitary(qft_circuit(7))
    for a, exact in ((np.kron(np.eye(32), circuit_unitary(CircuitIR(3).h(0).cx(0, 2))), True), (q, False), (rng.normal(size=(32, 48)), True), (np.zeros((16, 16)), True)):
        m = BlockBook(8, exact=exact).store(a)
        assert abs(m.dense() - a).max() <= m.entry_error and (m.entry_error == 0) == exact
        x = rng.normal(size=a.shape[1]) + 1j
        assert np.allclose(m @ x, a @ x)
    assert BlockBook(8, exact=False).store(q).bytes < 0.6 * q.nbytes
    with pytest.raises(ResourceLimitExceeded):
        BlockBook(8, max_bytes=2000).store(rng.normal(size=(32, 32)))


def test_blocks_are_found_after_local_changes():
    rng = np.random.default_rng(8)
    b = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    book = LocalBook(3)
    assert np.array_equal(book.get(book.put(b)), b)
    index = np.arange(8)
    for trial in range(20):
        order = rng.permutation(3)
        p = sum((index >> q & 1) << order[q] for q in range(3))
        r, c = rng.integers(8, size=2)
        new = b[np.ix_(p ^ r, p ^ c)] * [1, -1, 1j, 0.5][trial % 4]
        new = [new, new.T, new.conj(), new.conj().T][trial // 4 % 4]
        place = book.put(new)
        assert place.number == 0 and np.array_equal(book.get(place), new)
    assert len(book.blocks) == 1 and book.found == 20
    # CNOT in both directions, with controls on 0 or 1, is one block; CZ and SWAP are not among them
    two = LocalBook(2)
    gates = [circuit_unitary(c) for c in (CircuitIR(2).cx(0, 1), CircuitIR(2).cx(1, 0), CircuitIR(2).x(0).cx(0, 1).x(0), CircuitIR(2).append("CZ", [0, 1]), CircuitIR(2).append("SWAP", [0, 1]), CircuitIR(2).x(1))]
    numbers = [two.put(g).number for g in gates]
    assert numbers[:3] == [0, 0, 0] and len({numbers[0], numbers[3]}) == 2 and all(np.array_equal(two.get(two.put(g)), g) for g in gates)
    assert two.put(np.zeros((4, 4))).number == -1
    with pytest.raises(ResourceLimitExceeded):
        LocalBook(1, max_blocks=0).put(np.eye(2))


# ------------------------------------------------------------------ grammars
def test_grammars_give_back_the_sequence():
    rng = np.random.default_rng(6)
    for s in ([], [3], [1] * 9, [0, 1] * 50, rng.integers(0, 3, 500).tolist(), list(range(40)), [1, 1, 1, 2, 1, 1, 1, 2, 1]):
        g = grammar(s)
        assert g.expand() == s
        pairs = list(zip(g.word, g.word[1:]))
        assert all(pairs.count(p) < 2 or p[0] == p[1] for p in set(pairs))
    assert len(grammar([0, 1] * 1024).rules) <= 12 and grammar([0, 1] * 1024).bytes < 40
    kept = grammar([1, 2, 9, 1, 2, 9, 1, 2], separators=[9])
    assert kept.word.count(9) == 2 and kept.expand() == [1, 2, 9, 1, 2, 9, 1, 2]


def test_products_on_a_grammar():
    rng = np.random.default_rng(7)
    row = rng.integers(0, 3, 40) * 0.7
    a = np.array([np.where(rng.random(40) < 0.1, 1.3, row) for _ in range(60)])
    for m in (a, a * 1j, np.eye(50), np.zeros((3, 4)), rng.normal(size=(5, 6)), np.kron(np.ones((16, 16)), rng.normal(size=(4, 4)))):
        g = GrammarMatrix(m)
        x = rng.normal(size=m.shape[1])
        assert np.array_equal(g.dense(), m) and np.allclose(g @ x, m @ x)
    assert GrammarMatrix(np.kron(np.ones((32, 32)), rng.normal(size=(4, 4)))).bytes < 0.1 * 128 * 128 * 8


def test_wrong_input_is_refused():
    for f in (lambda: cyclotomic(0), lambda: Cyclo.sqrt(-1), lambda: Cyclo.root(6).lift(8), lambda: ValueBook.of([[np.inf]]), lambda: DyadicMatrix.of([[np.nan]]), lambda: BlockBook(0), lambda: BlockBook(2).put(np.eye(3)), lambda: BlockBook(2).store(np.eye(3)),
              lambda: grammar([-1]), lambda: GrammarMatrix(np.eye(2)) @ np.ones(3), lambda: AngleMatrix(["a"], {}), lambda: cyclo_product([[Cyclo(1, [1])]], [])):
        with pytest.raises(ValidationError):
            f()
