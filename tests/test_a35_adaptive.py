"""States that change their form while a circuit runs, and files of transitions."""
import math

import numpy as np
import pytest

from sansqrit.adaptive_a35 import AdaptiveState
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.simulator import instruction_matrix

CNOT = np.eye(4)[[0, 1, 3, 2]]


def wild(n, gates, seed):
    rng, c = np.random.default_rng(seed), CircuitIR(n)
    for _ in range(gates):
        a, b = (int(q) for q in rng.permutation(n)[:2])
        [lambda: c.h(a), lambda: c.t(a), lambda: c.cx(a, b), lambda: c.append("Ry", [a], [float(rng.uniform(0, 6))]), lambda: c.x(a), lambda: c.append("CZ", [a, b])][int(rng.integers(6))]()
    return c


@pytest.mark.parametrize("seed", range(10))
def test_same_state_in_every_form(seed):
    c = wild(7, 40, seed)
    want = c.statevector()
    s = AdaptiveState(7).run(c)
    assert np.allclose(s.vector(), want, atol=1e-9) and s.norm() == pytest.approx(1)
    rng = np.random.default_rng(seed)
    s = AdaptiveState(7)
    for x in c:  # change forms at random in between
        s.apply(instruction_matrix(x), x.qubits)
        if rng.random() < 0.3:
            s.convert(int(rng.integers(len(s.parts))), ["list", "vector", "diagram"][int(rng.integers(3))])
    assert np.allclose(s.vector(), want, atol=1e-9) and s.changes
    for form in ("diagram", "list", "vector", "diagram", "vector", "list"):
        for k in range(len(s.parts)):
            s.convert(k, form)
        assert np.allclose(s.vector(), want, atol=1e-9) and {f for f, *_ in s.forms()} == {form}


@pytest.mark.parametrize("forms", [("list", "list"), ("vector", "diagram"), ("diagram", "diagram"), ("list", "vector"), ("vector", "vector")])
def test_groups_that_meet_keep_their_correlation(forms):
    s = AdaptiveState(6)
    for a in (0, 3):
        s.apply(np.array([[1, 1], [1, -1]]) / math.sqrt(2), [a]).apply(CNOT, [a, a + 1]).apply(CNOT, [a + 1, a + 2])
    assert sorted(len(p.qubits) for p in s.parts) == [3, 3]
    for k, f in enumerate(forms):
        s.convert(k, f)
    s.apply(CNOT, [2, 3])
    want = CircuitIR(6).h(0).cx(0, 1).cx(1, 2).h(3).cx(3, 4).cx(4, 5).cx(2, 3).statevector()
    assert len(s.parts) == 1 and np.allclose(s.vector(), want)


def test_far_pairs_and_long_chains():
    bell = AdaptiveState(50).run(CircuitIR(50).h(3).cx(3, 47))
    counts = bell.sample(500, seed=1)
    assert len(counts) == 2 and all(k[49 - 3] == k[49 - 47] for k in counts) and len(bell.parts) == 49 and bell.bytes < 2000
    ghz = CircuitIR(60).h(0)
    for q in range(59):
        ghz.cx(q, q + 1)
    s = AdaptiveState(60).run(ghz)
    assert set(s.sample(200, seed=2)) == {"0" * 60, "1" * 60} and s.amplitude("1" * 60) == pytest.approx(math.sqrt(0.5)) and s.forms() == [("list", 60, 48)]


def test_the_form_follows_the_state():
    n = 16  # joined in a chain, then all amplitudes become different from zero
    c = CircuitIR(n).h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    for q in range(n):
        c.append("Ry", [q], [0.3 + q / 10])
    s = AdaptiveState(n).run(c)
    assert s.forms()[0][0] == "vector" and [x[1:3] for x in s.changes] == [("list", "vector")]
    want = c.statevector()
    assert all(s.amplitude(b) == pytest.approx(want[b], abs=1e-12) for b in range(0, 1 << n, 1001))
    # 30 qubits in a uniform state with signs: too long for a list or a vector, small as a diagram
    c = CircuitIR(30)
    for q in range(29):
        c.append("CZ", [q, q + 1])
    for q in range(30):
        c.h(q)
    for q in range(29):
        c.append("CZ", [q, q + 1])
    s = AdaptiveState(30, max_bytes=1 << 20).run(c)
    assert s.forms()[0][0] == "diagram" and s.bytes < 10_000 and abs(s.amplitude(12345)) == pytest.approx(2**-15) and s.norm() == pytest.approx(1)


def test_what_does_not_fit_is_refused_and_nothing_is_lost():
    n, rng = 14, np.random.default_rng(3)
    s = AdaptiveState(n, max_bytes=100_000, max_nodes=300)  # a full vector would need 262144 bytes
    c = CircuitIR(n)
    for _ in range(4):
        for q in range(n):
            c.append("Ry", [q], [float(rng.uniform(0, 3))]).append("Rz", [q], [float(rng.uniform(0, 3))])
        for q in range(n - 1):
            c.cx(q, q + 1)
    done = CircuitIR(n)
    with pytest.raises(ResourceLimitExceeded):
        for x in c:
            s.apply(instruction_matrix(x), x.qubits)
            done.instructions.append(x)
    want = done.statevector()
    assert s.bytes <= 100_000 and s.gates == len(done) and all(s.amplitude(b) == pytest.approx(want[b], abs=1e-9) for b in range(0, 1 << n, 97))
    big = AdaptiveState(30).run(CircuitIR(30).h(0).cx(0, 29))
    for q in range(28):
        big.apply(CNOT, [q, q + 1])
    before = big.forms()
    with pytest.raises(ResourceLimitExceeded):
        big.convert(0, "vector")
    assert big.forms() == before
    for f in (lambda: AdaptiveState(0), lambda: big.apply(np.eye(2), [0, 1]), lambda: big.convert(9, "list"), lambda: big.run(CircuitIR(2)), lambda: AdaptiveState(1).run(CircuitIR(1, 1).measure(0, 0))):
        with pytest.raises(ValidationError):
            f()


# ------------------------------------------------------------------ files
def test_a_catalog_of_transitions(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    from scipy import sparse

    from sansqrit.parquet_a35 import TransitionCatalog, io_study
    c = TransitionCatalog(tmp_path / "c", group=1000)
    m = sparse.random(3000, 2000, 0.005, random_state=1, format="csr") * (1 - 2j)
    m.data[0], m.data[1] = 1e-300, 1 / 3
    key = c.add_matrix(m, name="step")
    back = c.matrix(key)
    assert (back != m).nnz == 0 and back.shape == m.shape and c.add_matrix(m.tocoo()) == key and len(list((tmp_path / "c" / "matrices").iterdir())) == 1
    assert (c.rows(key, 100, 250) != m[100:250]).nnz == 0 and c.rows(key, 5, 5).shape == (0, 2000)
    path = c._path(key)
    assert pq.ParquetFile(path).metadata.num_row_groups == 30 and pq.read_table(path).column_names == ["row", "column", "real", "imag"]
    e = c.add_experiment("ring", {"angle": 0.3, "n": 4}, {"energy": -1.25, "error": 0.01}, matrices=[key])
    c.add_experiment("chain", {}, {"energy": 1})
    assert c.experiments(name="ring") == [{"key": e, "name": "ring", "settings": {"angle": 0.3, "n": 4}, "results": {"energy": -1.25, "error": 0.01}, "matrices": [key]}] and len(c.experiments()) == 2
    r = io_study(m, tmp_path / "s", repeats=1)
    assert set(r) == {"parquet", "npz", "npz, compressed", "text"} and all(v > 0 for row in r.values() for v in row.values()) and r["parquet"]["bytes"] < r["text"]["bytes"]
    with pytest.raises(ResourceLimitExceeded):
        TransitionCatalog(tmp_path / "d", max_entries=10).add_matrix(m)
    path.write_bytes(path.read_bytes()[:-20])
    for f in (lambda: c.matrix(key), lambda: c.matrix("x" * 64), lambda: c.add_matrix(np.ones((100, 100))), lambda: c.add_experiment("x", {}, {}), lambda: c.add_experiment("x", {"a": math.nan}, {"b": 1})):
        with pytest.raises(ValidationError):
            f()


# ------------------------------------------------------------------ the release
def test_version_and_rows():
    import importlib

    import sansqrit as sq
    from sansqrit import catalog
    from sansqrit.catalog.status_a35 import CHANGES
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a35" and len(CHANGES) == 56
    assert all(rows[k]["status"] == v[0] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ("AdaptiveState", "AngleMatrix", "Forecast", "Recipes", "run_diagram"):
        assert callable(getattr(sq, name))
