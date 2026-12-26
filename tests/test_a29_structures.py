"""Tensor trains, diagrams that reorder themselves, stored tableaus and bulk sampling, each next to an exact reference."""
import hashlib
import importlib.util
import itertools
import math
import os
from pathlib import Path

import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.noise_a11 import exact_noisy
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET, CircuitIR, ghz_circuit
from sansqrit.sampler_a29 import PauliNoise, SampleTable, StabilizerState, frame_sample, stim_text
from sansqrit.structures_a29 import FormReport, NearManager, OrderedDiagram, Train, apply_diagram, circuit_diagram, compare_forms, sift
from sansqrit.weighted_dd import DDManager

ROOT = Path(os.environ.get("SANSQRIT_SOURCE_TREE") or Path(__file__).resolve().parents[1])
PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
ONE, TWO = ["I", "X", "Y", "Z", "H", "S", "Sdg", "SX", "SXdg"], ["CNOT", "CZ", "CY", "SWAP", "iSWAP", "DCX", "ECR", "MS"]


def random_circuit(n, gates, seed):
    rng, names = np.random.default_rng(seed), list(INSTRUCTION_SET)
    c = CircuitIR(n, global_phase=0.4)
    for _ in range(gates):
        g = names[rng.integers(len(names))]
        k, p = INSTRUCTION_SET[g]
        c.append(g, rng.permutation(n)[:k or 4].tolist(), rng.uniform(-3, 3, p).tolist())
    return c


def clifford(n, gates, rng, bits=0):
    c = CircuitIR(n, bits)
    for _ in range(gates):
        r = rng.random()
        if r < 0.4:
            c.append(ONE[rng.integers(len(ONE))], [int(rng.integers(n))])
        elif r < 0.55:
            c.append(["Rx", "Ry", "Rz", "Phase"][rng.integers(4)], [int(rng.integers(n))], [math.pi / 2 * int(rng.integers(-5, 6))])
        else:
            c.append(TWO[rng.integers(len(TWO))], rng.permutation(n)[:2].tolist())
    return c


def random_matrix(size, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))


def kron(word):
    m = np.eye(1)
    for p in reversed(word):
        m = np.kron(m, PAULI[p])
    return m


def pairs(n):
    c = CircuitIR(n)
    for k in range(n // 2):
        c.h(k)
        c.rz(0.1 + k, k)
        c.cx(k, k + n // 2)
        c.ry(0.3 * k + 0.2, k + n // 2)
    return c


# ------------------------------------------------------------------------- tensor trains
@pytest.mark.parametrize("seed", range(4))
def test_train_of_a_circuit_is_its_state(seed):
    c = CircuitIR(6)
    for q in range(6):
        c.ry(0.5 + q, q)
    for i in random_circuit(6, 60, seed):
        c.append(i.name, i.qubits, i.params)
    v, t = c.statevector(), Train.from_circuit(c)
    ranks = [int((np.linalg.svd(v.reshape(1 << k, -1), compute_uv=False) > 1e-9).sum()) for k in range(1, 6)]
    assert t.report()["bonds"] == ranks and max(ranks) > 4
    assert np.abs(t.to_dense() - v).max() < 1e-12 and abs(t.entry(37) - v[37]) < 1e-12 and t.report()["tensors"] == 6
    for short in (t.compress(max_bond=3), Train.from_circuit(c, max_bond=4)):
        assert np.linalg.norm(short.to_dense() - v) <= short.error + 1e-12 and short.report()["max_bond"] <= 4
    f = t.compress(max_bond=3)
    w = f.to_dense()
    assert f.fidelity(t) == pytest.approx(abs(np.vdot(w, v)) ** 2 / np.vdot(w, w).real, abs=1e-12)
    with pytest.raises(ResourceLimitExceeded):
        Train.from_circuit(c, max_bond=2, exact=True)


def test_train_arithmetic_matches_arrays():
    a, b, v = random_matrix(32, 1), random_matrix(32, 2), random_matrix(32, 3)[0]
    x, y, s = Train.from_dense(a), Train.from_dense(b), Train.from_dense(v)
    assert np.abs((x @ y).compress(tolerance=1e-14).to_dense() - a @ b).max() < 1e-10 and np.abs((x @ s).to_dense() - a @ v).max() < 1e-11
    assert np.abs(x.add(y.scale(2j)).to_dense() - a - 2j * b).max() < 1e-12 and abs(x.overlap(y) - np.vdot(a, b)) < 1e-10
    assert abs(x.expectation(s) - v.conj() @ a @ v) < 1e-10 and np.abs(x.apply(v) - a @ v).max() < 1e-11 and abs(x.entry(5, 9) - a[5, 9]) < 1e-12
    short = x.compress(max_bond=6)
    product = short @ y
    assert np.linalg.norm(product.to_dense() - a @ b) <= product.error * (1 + 1e-9)
    for bad in (lambda: s @ x, lambda: x.add(s), lambda: x.entry(3), lambda: x.apply(v[:16]), lambda: x.overlap(Train.from_dense(a[:16, :16])), lambda: Train.from_dense(np.ones(3)),
                lambda: Train.from_dense(np.array([1, np.nan])), lambda: Train.from_dense(a, max_bond=0)):
        with pytest.raises(ValidationError):
            bad()


def test_operator_from_terms_on_many_qubits():
    small = Train.from_terms(4, [(-1, {k: "Z", k + 1: "Z"}) for k in range(3)] + [(-0.7, {k: "X"}) for k in range(4)] + [(0.2, {0: "Y", 3: "Y"})])
    exact = -kron("ZZII") - kron("IZZI") - kron("IIZZ") - 0.7 * (kron("XIII") + kron("IXII") + kron("IIXI") + kron("IIIX")) + 0.2 * kron("YIIY")
    assert np.abs(small.to_dense() - exact).max() < 1e-12
    n = 100
    ising = Train.from_terms(n, [(-1, {k: "Z", k + 1: "Z"}) for k in range(n - 1)] + [(-0.7, {k: "X"}) for k in range(n)])
    state = Train.from_circuit(ghz_circuit(n))
    assert ising.report()["max_bond"] == 3 and state.report()["max_bond"] == 2 and ising.expectation(state).real == pytest.approx(-(n - 1), rel=1e-9)
    with pytest.raises(ResourceLimitExceeded):
        ising.to_dense()


def test_stored_train():
    t = Train.from_dense(random_matrix(16, 5)).compress(max_bond=5)
    data = t.to_bytes()
    back = Train.from_bytes(data)
    assert back.error == t.error and all(np.array_equal(a, b) for a, b in zip(back.cores, t.cores))
    for at in (3, 30, len(data) // 2, len(data) - 1):
        broken = bytearray(data)
        broken[at] ^= 4
        with pytest.raises(ValidationError):
            Train.from_bytes(bytes(broken))
    head = data.index(b'"shapes": [[1, ')
    forged = data[:head + 12] + b"2" + data[head + 13:-32]
    with pytest.raises(ValidationError):
        Train.from_bytes(forged + hashlib.sha256(forged).digest())
    with pytest.raises(ResourceLimitExceeded):
        Train.from_bytes(data, max_bytes=100)


# ------------------------------------------------------------------------- diagrams
@pytest.mark.parametrize("seed", range(3))
def test_diagram_of_a_circuit_keeps_the_meaning_of_the_bits(seed):
    c = random_circuit(5, 15, seed)
    v = c.statevector()
    for d in (circuit_diagram(c, first_at=4), circuit_diagram(c, order=[3, 1, 0, 4, 2], reorder=False), circuit_diagram(c, reorder=False)):
        assert max(abs(d.entry(k) - v[k]) for k in range(32)) < 1e-11 and sorted(d.order) == list(range(5))


def test_reordering_an_existing_diagram_is_exact_and_never_larger():
    a = random_matrix(16, 7)
    a[np.abs(a) < 1] = 0
    d = DDManager().from_dense(a)
    s = sift(d, passes=2)
    assert s.node_count <= d.node_count and max(abs(s.entry(i, j) - a[i, j]) for i in range(16) for j in range(16)) < 1e-10
    with pytest.raises(ValidationError):
        sift(d, passes=0)
    with pytest.raises(ValidationError):
        s.entry(16, 0)


def test_live_reordering_finds_the_good_order():
    c = pairs(16)
    fixed, live = circuit_diagram(c, reorder=False), circuit_diagram(c)
    assert fixed.node_count > 500 and live.node_count < 60 and live.report["reorderings"] >= 1 and live.report["peak_nodes"] < fixed.report["peak_nodes"]
    v, rng = c.statevector(), np.random.default_rng(0)
    assert max(abs(live.entry(int(k)) - v[k]) for k in rng.integers(1 << 16, size=300)) < 1e-11
    with pytest.raises(ResourceLimitExceeded):
        circuit_diagram(c, reorder=False, max_nodes=200)
    with pytest.raises(ValidationError):
        circuit_diagram(c, order=[0, 0, 1])
    with pytest.raises(FeatureNotAvailableError):
        circuit_diagram(CircuitIR(1, 1).measure(0, 0))


def test_samples_of_a_reordered_diagram():
    c = pairs(8)
    p = np.abs(c.statevector()) ** 2
    d = circuit_diagram(c, first_at=8)
    assert d.order != tuple(range(8))
    counts = d.sample(20_000, seed=1)
    chance = sum(math.sqrt(2 * x * (1 - x) / math.pi / 20_000) for x in p) / 2
    assert sum(abs(counts.get(format(k, "08b"), 0) / 20_000 - p[k]) for k in range(256)) / 2 < 1.5 * chance


def test_nearly_equal_nodes_are_merged_and_products_agree():
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    a = np.eye(1)
    for _ in range(6):
        a = np.kron(a, h * (1 + 1e-15))
    m = NearManager()
    d = m.from_dense(a)
    assert d.node_count == 6 and (d @ d).node_count == 6
    b, v = random_matrix(32, 8), random_matrix(32, 9)[0]
    assert np.abs(apply_diagram(NearManager().from_dense(b), v) - b @ v).max() < 1e-10
    assert not apply_diagram(DDManager().from_dense(np.zeros((4, 4))), np.ones(4)).any()
    with pytest.raises(ResourceLimitExceeded):
        apply_diagram(NearManager().from_dense(b), v, max_bytes=1000)


# ------------------------------------------------------------------------- which form pays?
def test_measured_forms_agree_and_the_choice_follows_the_numbers(tmp_path):
    h = np.eye(1)
    for _ in range(6):
        h = np.kron(h, np.array([[1, 1], [1, -1]]) / math.sqrt(2))
    r = compare_forms(SparseMatrix.from_dense(h + 0j), folder=tmp_path, repeats=2)
    assert set(r.rows) == {"csr", "dense", "diagram", "train"} and all(x["distance"] < 1e-9 for x in r.rows.values())
    assert r.rows["diagram"]["nodes"] == 6 and r.rows["train"]["max_bond"] == 1 and r.rows["train"]["bytes"] < r.rows["dense"]["bytes"] / 50
    assert sorted(p.name for p in tmp_path.iterdir()) == ["csr.bin", "dense.bin", "diagram.bin", "train.bin"] and all(x["build_peak_bytes"] > 0 for x in r.rows.values())
    small = compare_forms(SparseMatrix.from_dense(h + 0j), max_dense_bytes=1000, repeats=1)
    assert "failed" in small.rows["dense"] and "failed" in small.rows["train"] and small.choose(1)["form"] in {"csr", "diagram"}
    for bad in (np.ones((3, 3)), np.ones((2, 4)), np.zeros((4, 4))):
        with pytest.raises(ValidationError):
            compare_forms(SparseMatrix.from_dense(bad + 0j))


def test_break_even_arithmetic():
    row = lambda build, read, use, size, peak: dict(build_seconds=build, read_seconds=read, use_seconds=use, bytes=size, build_peak_bytes=peak, use_peak_bytes=0)  # noqa: E731
    r = FormReport(4, 4, {"dense": row(1.0, 1.0, 1.0, 100, 100), "quick": row(5.0, 0.5, 0.5, 10, 900), "lazy": row(0.5, 0.5, 2.0, 5, 5), "worse": row(2.0, 2.0, 2.0, 1, 1), "gone": {"failed": "too large"}})
    assert r.break_even("quick") == (9, None) and r.break_even("quick", warm=True) == (0, None) and r.break_even("lazy") == (0, 0) and r.break_even("worse") is None
    for form, warm in itertools.product(("quick", "lazy", "worse"), (False, True)):
        pays = r.break_even(form, warm=warm)
        for uses in range(30):
            inside = pays is not None and pays[0] <= uses and (pays[1] is None or uses <= pays[1])
            assert inside == (r.total(form, uses, warm=warm) < r.total("dense", uses, warm=warm))
    assert r.choose(20)["form"] == "quick" and r.choose(20, max_peak_bytes=500)["form"] == "dense" and r.choose(20, warm=True, max_peak_bytes=50)["form"] == "quick" and r.choose(0)["form"] == "lazy"
    with pytest.raises(ResourceLimitExceeded):
        r.choose(1, max_peak_bytes=0)
    with pytest.raises(ValidationError):
        r.total("gone", 1)


def test_a_form_with_another_product_is_not_reported(monkeypatch):
    monkeypatch.setattr(Train, "apply", lambda self, v: 1.001 * v)
    with pytest.raises(VerificationError):
        compare_forms(SparseMatrix.from_dense(np.eye(4) + 0j), repeats=1)


# ------------------------------------------------------------------------- tableaus
def test_every_expectation_of_random_clifford_states():
    rng = np.random.default_rng(1)
    for seed in range(4):
        c = clifford(4, 25, rng)
        s, v = StabilizerState.from_circuit(c), c.statevector()
        assert StabilizerState.from_bytes(s.to_bytes()) == s
        for word in itertools.product("IXYZ", repeat=4):
            assert s.expectation(dict(enumerate(word))) == pytest.approx((v.conj() @ kron(word) @ v).real, abs=1e-9)
        counts, p = s.sample(20_000, seed=seed).counts(), np.abs(v) ** 2
        assert all(p[int(k, 2)] > 1e-12 for k in counts) and sum(abs(counts.get(format(k, "04b"), 0) / 20_000 - p[k]) for k in range(16)) / 2 < 0.025


def test_tableaus_refuse_other_gates_and_damage():
    for gate in ("T", "Rx"):
        with pytest.raises(FeatureNotAvailableError, match="not a Clifford gate"):
            StabilizerState.from_circuit(CircuitIR(1).append(gate, [0], [0.3] if gate == "Rx" else []))
    with pytest.raises(FeatureNotAvailableError):
        StabilizerState.from_circuit(CircuitIR(1, 1).measure(0, 0))
    big = StabilizerState.from_circuit(ghz_circuit(500))
    data = big.to_bytes()
    assert len(data) < 5000 and big.expectation({0: "Z", 499: "Z"}) == 1 and big.expectation({0: "Z"}) == 0 and big.expectation({q: "X" for q in range(500)}) == 1
    broken = bytearray(data)
    broken[40] ^= 1
    with pytest.raises(ValidationError):
        StabilizerState.from_bytes(bytes(broken))
    with pytest.raises(ResourceLimitExceeded):
        StabilizerState.from_bytes(data, max_qubits=100)
    s = StabilizerState.from_circuit(ghz_circuit(3))
    with pytest.raises(ValidationError, match="no state"):
        StabilizerState.from_bytes(StabilizerState(3, s.x[:5] + (s.x[4],), s.z[:5] + (s.z[4],), s.sign).to_bytes())
    with pytest.raises(ValidationError):
        s.expectation({3: "Z"})


# ------------------------------------------------------------------------- bulk sampling
@pytest.mark.parametrize("seed", range(4))
def test_bulk_samples_follow_the_exact_noisy_distribution(seed):
    rng, c = np.random.default_rng(seed), CircuitIR(4, 5)

    def more(m):
        for i in clifford(4, m, rng):
            c.append(i.name, i.qubits, i.params)
    more(8)
    c.measure(0, 0)
    c.x(1, condition=(0, 1))
    c.append("Y", [2], condition=(0, 0))
    more(6)
    c.reset(3)
    c.measure(1, 1)
    c.append("Z", [0], condition=(1, 1))
    more(6)
    c.measure([0, 1, 2], [2, 3, 4])
    noise, shots = PauliNoise(0.03, 0.06, 0.04), 100_000
    exact = exact_noisy(c, noise.to_model(c), max_branches=4096, max_work=10**9)["probabilities"]
    table = frame_sample(c, shots, noise=noise, seed=seed)
    counts = table.counts()
    chance = sum(math.sqrt(2 * p * (1 - p) / math.pi / shots) for p in exact.values() if p < 1) / 2
    assert sum(abs(exact.get(k, 0) - counts.get(k, 0) / shots) for k in {*exact, *counts}) / 2 < 1.8 * chance
    assert np.array_equal(table.words, frame_sample(c, shots, noise=noise, seed=seed).words) and sum(counts.values()) == shots


def repetition(distance, rounds):
    c, k = CircuitIR(2 * distance - 1, rounds * (distance - 1) + distance), 0
    for _ in range(rounds):
        for side in (0, 1):
            for a in range(distance - 1):
                c.cx(a + side, distance + a)
        for a in range(distance - 1):
            c.measure(distance + a, k)
            c.reset(distance + a)
            k += 1
    c.measure(list(range(distance)), list(range(k, k + distance)))
    return c


def test_repetition_code_syndromes():
    clean = frame_sample(repetition(5, 3), 1000, seed=0)
    assert not clean.bits().any()
    c = CircuitIR(5, 5)
    c.x(1)
    for side in (0, 1):
        for a in range(2):
            c.cx(a + side, 3 + a)
    c.measure([3, 4], [0, 1])
    assert frame_sample(c, 100).counts() == {"00011": 100}  # an error on the middle qubit lights both checks
    p, n = 0.1, 200_000
    t = frame_sample(repetition(3, 1), n, noise=PauliNoise(readout=p), seed=3)
    assert t.parity([0]).mean() == pytest.approx(p, abs=5 * math.sqrt(p * (1 - p) / n)) and t.parity([0, 1]).mean() == pytest.approx(2 * p * (1 - p), abs=0.005)
    assert np.array_equal(t.parity([0, 2]), t.bits()[:, 0] ^ t.bits()[:, 2])
    with pytest.raises(ValidationError):
        t.parity([99])


def test_bulk_sampling_refuses_what_it_cannot_do():
    for c in (CircuitIR(1, 1).t(0).measure(0, 0), CircuitIR(1, 1).measure(0, 0).append("H", [0], condition=(0, 1))):
        with pytest.raises(FeatureNotAvailableError):
            frame_sample(c, 10)
    for bad in (lambda: frame_sample(CircuitIR(1).h(0), 10), lambda: frame_sample(CircuitIR(1, 1).measure(0, 0), 0), lambda: PauliNoise(1.5), lambda: frame_sample(CircuitIR(1, 1).measure(0, 0), 10, noise=0.1)):
        with pytest.raises(ValidationError):
            bad()
    with pytest.raises(ResourceLimitExceeded):
        frame_sample(CircuitIR(300, 1).measure(0, 0), 1 << 30)
    assert SampleTable(np.zeros((0, 1), np.uint64), 5).counts() == {"": 5}


@pytest.mark.skipif(importlib.util.find_spec("stim") is None, reason="needs stim")
def test_stim_samples_the_same_code():
    import stim
    c, noise, n = repetition(5, 4), PauliNoise(0.002, 0.01, 0.01), 200_000
    ours = frame_sample(c, n, noise=noise, seed=4).bits().astype(float)
    theirs = stim.Circuit(stim_text(c, noise=noise)).compile_sampler(seed=5).sample(n).astype(float)
    assert np.abs(ours.mean(0) - theirs.mean(0)).max() < 5 * math.sqrt(2 * 0.1 / n)
    assert np.abs(ours.T @ ours / n - theirs.T @ theirs / n).max() < 5 * math.sqrt(2 * 0.1 / n)


# ------------------------------------------------------------------------- the report
def test_report_tool_and_page():
    path = ROOT / "tools/structure_report.py"
    page = ROOT / "docs/STRUCTURE_RESULTS.md"
    if not path.is_file() or not page.is_file():
        pytest.skip("the tools or docs folder is not here")
    spec = importlib.util.spec_from_file_location("structure_report", path)
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    report.QUICK = True
    rows = report.products(3)
    assert len(rows) == 6 and all(r["error"] < 1e-9 for r in rows)
    assert all(r["fidelity"] > 1 - 1e-9 for r in report.trains() if r["limit"] == 1024)
    assert {r["chosen"] for r in report.choices(3)} <= {"formula", "csr", "dense"}
    assert [report.span(x) for x in (None, (0, None), (7, None), (0, 1200))] == ["never", "always", "from 7 on", "0 to 1,200"]
    text = page.read_text(encoding="utf-8")
    assert "MQT DDSIM is included, Stim is included" in text and "Nothing here is a claim about other computers" in text and " nan " not in text
    assert text.count("\n## ") == 7 and "beyond the limit" in text and "never" in text


def test_ordered_diagram_is_plain_data():
    d = OrderedDiagram(DDManager().identity(2), (1, 0))
    assert d.node_count == DDManager().identity(2).node_count and d.entry(2, 2) == 1
