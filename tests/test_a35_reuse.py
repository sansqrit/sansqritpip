"""Caches: right results first, then what is calculated again and what is not."""
import math
import subprocess
import sys

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.reuse_a35 import BreakEven, LocalMeans, Matrices, Recipes, SharedStore, ToleranceCache, break_even, reuse_study


# ------------------------------------------------------------------ expressions
def test_equal_expressions_are_one_node():
    rng = np.random.default_rng(1)
    t = Matrices()
    x, y, z = (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)) for _ in range(3))
    a, b, c, one = t.leaf(x), t.leaf(y), t.leaf(z), t.identity(4)
    assert (a @ b).H == b.H @ a.H and (a @ b) @ c == a @ (b @ c) and a + b + c == c + (b + a) and a + a == 2 * a and a - a == t.zero(4, 4) and a.H.H == a
    assert (2j * a) @ (3 * b) == 6j * (a @ b) and a @ one == a and one @ a == a and a @ t.zero(4, 4) == t.zero(4, 4) and t.leaf(np.eye(4)) == one and t.leaf(x.copy()) == a
    assert t.kron(a, b) @ t.kron(c, one) == t.kron(a @ c, b) and t.kron(a, t.kron(b, c)) == t.kron(t.kron(a, b), c) and t.kron(a, b).H == t.kron(a.H, b.H) and t.kron(one, one) == t.identity(16)
    assert a @ b != b @ a and a != 2 * a and (0 * a) == t.zero(4, 4)
    h = t.leaf(x + x.conj().T)
    assert h.H == h
    for e, want in ((a @ b.H + 2 * c, x @ y.conj().T + 2 * z), (t.kron(a, b) @ t.kron(c, a), np.kron(x @ z, y @ x)), ((a + 1j * b).H @ c, (x + 1j * y).conj().T @ z), (3j * (a - b) @ (a + c), 3j * (x - y) @ (x + z))):
        assert np.allclose(e.value(), want)


def test_gates_on_different_qubits_in_one_order():
    from sansqrit.quantum.circuit_ir import CircuitIR
    from sansqrit.quantum.simulator import circuit_unitary, instruction_matrix
    rng, t = np.random.default_rng(2), Matrices()
    c = CircuitIR(5)
    for _ in range(25):
        a, b = (int(q) for q in rng.permutation(5)[:2])
        c.append("Ry", [a], [float(rng.uniform(0, 3))]).cx(a, b)
    gates = [t.gate(instruction_matrix(x), x.qubits, 5) for x in c]

    def product(order):
        e = t.identity(32)
        for k in order:
            e = gates[k] @ e
        return e
    first = product(range(50))
    assert np.allclose(first.value(), circuit_unitary(c))
    for _ in range(5):  # exchange neighbours that share no qubit
        order = list(range(50))
        for _ in range(300):
            k = int(rng.integers(49))
            if not set(c.instructions[order[k]].qubits) & set(c.instructions[order[k + 1]].qubits):
                order[k], order[k + 1] = order[k + 1], order[k]
        assert order != list(range(50)) and product(order) == first
    x = np.arange(16).reshape(4, 4)
    swapped = x.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
    assert t.gate(x, [1, 3], 5) == t.gate(swapped, [3, 1], 5)


def test_work_with_empty_and_filled_table():
    rng = np.random.default_rng(3)
    m = [rng.normal(size=(60, 60)) for _ in range(4)]

    def ask(t):
        a, b, c, d = (t.leaf(x) for x in m)
        return [((a @ b) @ c).value(), (a @ (b @ c)).value(), (c.H @ b.H @ a.H).H.value(), (d + a @ b @ c).value(), (a @ b @ c + d).value()]
    t = Matrices()
    first = ask(t)
    cold = t.stats["operations"]
    second = ask(t)
    assert cold == 4 and t.stats["operations"] == cold  # two products and two terms of one sum, for five expressions
    assert all(np.array_equal(x, y) for x, y in zip(first, second)) and np.allclose(first[0], m[0] @ m[1] @ m[2])
    small = Matrices(max_bytes=60 * 60 * 16 * 2)
    assert np.allclose(ask(small)[3], first[3]) and small.bytes <= small.max_bytes
    with pytest.raises(ResourceLimitExceeded):
        Matrices(max_bytes=100).leaf(m[0]).value()
    for f in (lambda: t.leaf(m[0]) @ t.leaf(np.ones((3, 3))), lambda: t.leaf(m[0]) + small.leaf(m[0]), lambda: t.leaf([[math.nan]]), lambda: t.gate(np.eye(2), [7], 3)):
        with pytest.raises(ValidationError):
            f()


# ------------------------------------------------------------------ dependencies
def test_only_what_depends_on_a_change_is_made_again():
    g = Recipes()
    h, k = np.diag([1.0, 2, 3]), np.eye(3)
    g.set("h", h)
    g.set("k", k)
    g.rule("levels", ["h"], np.linalg.eigvalsh)
    g.rule("gap", ["levels"], lambda e: float(round(e[1] - e[0], 9)))
    g.rule("text", ["gap"], lambda x: f"gap {x}")
    g.rule("other", ["k"], np.trace)
    assert g.get("text") == "gap 1.0" and g.get("other") == 3 and g.stale() == set()
    g.set("h", h + 5 * np.eye(3))  # all levels move, the gap does not
    assert g.stale() == {"levels", "gap", "text"}
    assert g.get("text") == "gap 1.0" and g.runs == {"levels": 2, "gap": 2, "text": 1, "other": 1}
    g.set("h", h + 5 * np.eye(3))
    assert g.stale() == set()
    h[0, 0] = 100  # the caller's array is not the stored one
    g.get("text")
    assert g.runs["levels"] == 2
    g.rule("other", ["k"], lambda m: m.sum())
    assert g.get("other") == 3 and g.runs["other"] == 2
    for f in (lambda: g.rule("levels", ["text"], abs), lambda: g.get("nothing"), lambda: g.set("gap", 1), lambda: g.set("x", object()), lambda: g.rule("h", [], int)):
        with pytest.raises(ValidationError):
            f()
    assert g.get("levels")[0] == 6  # a refused rule changes nothing


# ------------------------------------------------------------------ exact and approximate
def test_rough_results_never_answer_exact_questions():
    calls = []

    def make(tolerance):
        calls.append(tolerance)
        return np.pi if tolerance == 0 else round(np.pi, 2), 0.0 if tolerance == 0 else 0.005
    c = ToleranceCache()
    assert c.get("pi", make, tolerance=0.01) == (3.14, 0.005) and c.get("pi", make, tolerance=0.1) == (3.14, 0.005) and calls == [0.01]
    assert c.get("pi", make) == (np.pi, 0.0) and c.get("pi", make, tolerance=0.01) == (np.pi, 0.0) and calls == [0.01, 0] and c.stats == {"hits": 2, "misses": 1, "too_rough": 1}
    with pytest.raises(ValidationError):
        c.get("bad", lambda t: (1, 0.5), tolerance=0.1)
    with pytest.raises(ValidationError):
        c.get("bad", make, tolerance=-1)


# ------------------------------------------------------------------ several programs
def test_name_spaces_do_not_meet(tmp_path):
    a, b = SharedStore(tmp_path, secret=b"a" * 16), SharedStore(tmp_path, secret=b"b" * 16)
    x = np.arange(12.0).reshape(3, 4)
    assert a.write("m", x) and np.array_equal(a.read("m"), x) and b.read("m") is None
    assert b.write("m", 2 * x) and np.array_equal(a.read("m"), x) and np.array_equal(b.read("m"), 2 * x)
    assert SharedStore(tmp_path, secret=b"a" * 16, version="2").read("m") is None
    mine, other = a._path("m")[0], b._path("m")[0]
    mine.write_bytes(other.read_bytes())  # a file of another name space under the right name
    assert a.read("m") is None and a.stats["damaged"] == 1
    data = bytearray(other.read_bytes())
    data[-1] ^= 1
    other.write_bytes(data)
    assert b.read("m") is None and np.array_equal(b.get("m", lambda: x), x) and np.array_equal(b.read("m"), x)
    small = SharedStore(tmp_path / "small", secret=b"c" * 16, max_bytes=3000)
    for k in range(10):
        small.write(str(k), np.zeros(100))
    assert sum(p.stat().st_size for p in (tmp_path / "small").iterdir()) <= 3000 and small.read("9") is not None and not small.write("large", np.zeros(1000))
    with pytest.raises(ValidationError):
        SharedStore(tmp_path, secret=b"short")


WORKER = """
import sys, numpy as np
from sansqrit.reuse_a35 import SharedStore
s = SharedStore(sys.argv[1], secret=sys.argv[2].encode() * 16)
bad = 0
for r in range(60):
    k = r % 5
    want = np.full((50, 50), ord(sys.argv[2]) * 100.0 + k)
    bad += not np.array_equal(s.get(str(k), lambda: want), want)
    if r % 7 == 0:
        s.write(str(k), want)
print(bad, s.stats["damaged"])
"""


def test_programs_at_the_same_time(tmp_path):
    jobs = [subprocess.Popen([sys.executable, "-c", WORKER, str(tmp_path), name], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for name in "aab"]
    for j in jobs:
        out, err = j.communicate(timeout=120)
        assert out.split() == ["0", "0"], err
    assert len(list(tmp_path.glob("*.sqs"))) == 10 and not list(tmp_path.glob("*.tmp"))


# ------------------------------------------------------------------ when it pays
def test_break_even():
    assert break_even(1.0, 0.1) == 2 and break_even(1.0, 0.5, store=2.0) == 6 and break_even(1.0, 1.0) == math.inf and break_even(1.0, 0.0) == 1 and break_even(1, 0, build=10) == 11
    for direct, lookup, store in ((1.0, 0.3, 0.2), (0.5, 0.45, 3)):
        k = break_even(direct, lookup, store)
        with_cache = lambda n: direct + store + n * lookup
        assert with_cache(k) <= k * direct + 1e-9 and (k == 1 or with_cache(k - 1) > (k - 1) * direct)
    with pytest.raises(ValidationError):
        break_even(-1, 0)


def test_break_even_of_products_on_this_computer():
    b = BreakEven().fit()
    rows = b.check([40, 160, 1200])
    assert all(r["direct_factor"] < 4 and r["lookup_factor"] < 4 for r in rows)
    for r in rows:  # the advice is right wherever the times are clearly different
        assert math.isfinite(r["measured_uses"]) == (r["measured_margin"] > 1)
        if not 0.4 < r["measured_margin"] < 2.5:
            assert math.isfinite(r["predicted_uses"]) == (r["measured_margin"] > 1)
    with pytest.raises(ValidationError):
        BreakEven().predict(10)


# ------------------------------------------------------------------ trains
def test_means_of_a_train():
    from sansqrit.quantum.circuit_ir import CircuitIR
    from sansqrit.structures_a29 import Train
    rng, n = np.random.default_rng(4), 7
    c = CircuitIR(n)
    for _ in range(3):
        for q in range(n):
            c.append("Ry", [q], [float(rng.uniform(0, 6))]).append("Rz", [q], [float(rng.uniform(0, 6))])
        for q in range(n - 1):
            c.cx(q, q + 1)
    v, m = c.statevector(), LocalMeans(Train.from_circuit(c))
    pauli = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
    for ops in ({0: "Z"}, {6: "X"}, {2: "X", 3: "Y"}, {0: "Z", 6: "Z"}, {1: rng.normal(size=(2, 2)), 4: "Y"}, {}):
        w = v.reshape((2,) * n)
        for q, a in ops.items():
            a = pauli[a] if isinstance(a, str) else a
            w = np.moveaxis(np.tensordot(a, w, axes=(1, n - 1 - q)), 0, n - 1 - q)
        assert m.mean(ops) == pytest.approx(np.vdot(v, w.reshape(-1)), abs=1e-9)
    # a long chain: the first question passes through all tensors, the next ones only through their own
    n = 400
    chain = CircuitIR(n).h(0)
    for q in range(n - 1):
        chain.cx(q, q + 1)
    m = LocalMeans(Train.from_circuit(chain))
    assert m.mean({200: "Z", 201: "Z"}) == pytest.approx(1)
    cold, m.steps = m.steps, 0
    assert m.mean({200: "Z"}) == pytest.approx(0, abs=1e-9) and m.mean({200: "Z", 201: "Z"}) == pytest.approx(1)
    assert cold > n and m.steps <= 4 and m.bytes < 100_000
    with pytest.raises(ValidationError):
        m.mean({400: "Z"})


# ------------------------------------------------------------------ the measurement
def test_study_of_cold_and_warm_runs(tmp_path):
    r = reuse_study(tmp_path, size=120, repeats=2)
    assert set(r) == {"expressions", "dependencies", "tolerances", "shared store", "parts of a train"}
    assert all(x["direct_seconds"] > 0 and x["cold_seconds"] > 0 and x["warm_seconds"] > 0 and x["workload"] and x["pays_after"] >= 1 for x in r.values())
    assert all(x["largest_difference"] < 1e-9 for name, x in r.items() if name != "tolerances") and r["tolerances"]["largest_difference"] < 0.05  # the direct way was asked for rough results
    assert r["parts of a train"]["warm_seconds"] < r["parts of a train"]["direct_seconds"]
    with pytest.raises(ValidationError):
        reuse_study(tmp_path, size=5)
