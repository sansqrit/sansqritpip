"""Sums of stabilizer states and quasi-probabilities, against full states and an independent implementation."""
import math

import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.magic_a33 import MagicPlanner, StabilizerSum, amplitudes, primitives, quasi_expectation, rank_terms
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.observables import PauliSum

CLIFFORD = ["H", "S", "Sdg", "X", "Y", "Z", "SX", "SXdg", "CNOT", "CZ", "SWAP", "H", "CNOT"]


def random_circuit(rng, n, size, extra=(), first=True):
    """Clifford gates with the given extra gates at random places."""
    c = CircuitIR(n)
    places = set(rng.choice(np.arange(size // 4, size), len(extra), replace=False).tolist()) if extra else set()
    extra = list(extra)
    for q in range(n if first else 0):
        c.append("H", [q])
    for k in range(size):
        if k in places:
            g = extra.pop()
            c.append(g[0], [int(rng.integers(n))], [g[1]] if len(g) > 1 else [])
        else:
            name = str(rng.choice(CLIFFORD))
            c.append(name, [int(q) for q in rng.choice(n, 2 if name in ("CNOT", "CZ", "SWAP") else 1, replace=False)])
    return c


def test_clifford_circuits_have_the_right_amplitudes_and_phase():
    rng = np.random.default_rng(0)
    for k in range(60):
        n = int(rng.integers(2, 6))
        c = random_circuit(rng, n, 40, first=k % 2 == 0)
        r = amplitudes(c, range(2**n))
        assert r.terms == 1 and r.error == 0 and np.allclose(r.amplitudes, c.statevector(), atol=1e-10), k


@pytest.mark.parametrize("extra", [[("T",)], [("T",), ("Tdg",)], [("T",)] * 5, [("Rz", 0.3), ("Rx", -2.2), ("Ry", 1.1), ("Phase", 4.0)], [("T",), ("Rz", 3 * math.pi / 4), ("Tdg",), ("Ry", 0.9), ("Rx", math.pi / 2)]])
def test_circuits_with_rotations_are_exact(extra):
    rng = np.random.default_rng(1)
    for _ in range(4):
        c = random_circuit(rng, 4, 30, extra)
        size, r = rank_terms(c), amplitudes(c, range(16), batch=3)
        assert np.allclose(r.amplitudes, c.statevector(), atol=1e-10) and r.terms == size["terms"]
        t = size["t_gates"]
        assert r.terms == 2 ** (size["rotations"] - t + (t + 1) // 2) and r.qubits == 4 + 2 * (t // 2)
    assert np.allclose(amplitudes(c, ["0110", 6]).amplitudes, c.statevector()[6])


def test_growth_follows_the_t_gates_and_not_the_qubits():
    rng = np.random.default_rng(2)
    few = random_circuit(rng, 40, 120, [("T",)] * 6)
    r = amplitudes(few, [0])
    assert r.terms == 8 and r.peak_bytes < 100_000 and rank_terms(few)["terms_one_by_one"] == 64
    many = random_circuit(rng, 8, 90, [("T",)] * 14)
    s = amplitudes(many, range(0, 256, 17))
    assert s.terms == 128 and np.allclose(s.amplitudes, many.statevector()[::17], atol=1e-9)
    # 40 qubits with a known answer: the circuit followed by its inverse
    back = CircuitIR(40)
    for i in few:
        back.append(i.name, list(i.qubits), list(i.params))
    flip = {"S": "Sdg", "Sdg": "S", "T": "Tdg", "Tdg": "T", "SX": "SXdg", "SXdg": "SX"}
    for i in reversed(list(few)):
        back.append(flip.get(i.name, i.name), list(i.qubits), list(i.params))
    assert abs(amplitudes(back, [0]).amplitudes[0] - 1) < 1e-9
    with pytest.raises(ResourceLimitExceeded, match="1-norm"):
        amplitudes(random_circuit(rng, 5, 200, [("T",)] * 60), [0])


def test_random_choice_of_terms_has_the_stated_error():
    c = random_circuit(np.random.default_rng(3), 6, 60, [("T",)] * 10)
    true, size = c.statevector(), rank_terms(c)
    assert size["norm2"] == pytest.approx(math.cos(math.pi / 8) ** -20)
    for terms in (100, 1600):
        far, stated = [], 0
        for seed in range(6):
            r = amplitudes(c, range(64), terms=terms, seed=seed)
            stated = r.error
            far.append(np.linalg.norm(r.amplitudes - true) ** 2)
        assert stated == pytest.approx(math.sqrt(size["norm2"] / terms)) and 0.6 < math.sqrt(np.mean(far)) / stated < 1.15


def test_against_the_same_form_in_cirq():
    cirq = pytest.importorskip("cirq")
    rng = np.random.default_rng(4)
    ours, theirs = StabilizerSum(5, 1), cirq.StabilizerStateChForm(5)
    for _ in range(300):
        a, b = (int(q) for q in rng.choice(5, 2, replace=False))
        kind = int(rng.integers(5))
        if kind == 0:
            ours.h(a); theirs.apply_h(a)
        elif kind == 1:
            ours.power_s(a, 1); theirs.apply_z(a, 0.5)
        elif kind == 2:
            ours.cx(a, b); theirs.apply_cx(a, b)
        elif kind == 3:
            ours.cz(a, b); theirs.apply_cz(a, b)
        else:
            ours.x(a); theirs.apply_x(a)
    for k in range(32):
        bits = [k >> q & 1 for q in range(5)]
        assert ours.amplitude(bits)[0] == pytest.approx(theirs.inner_product_of_state_and_x(int("".join(map(str, bits)), 2)), abs=1e-9)


# ------------------------------------------------------------------ quasi-probabilities
def test_quasi_probabilities_are_unbiased_and_inside_the_interval():
    rng, pulls, big = np.random.default_rng(5), [], 0
    for k in range(12):
        c = random_circuit(rng, 4, 25, [("T",), ("Rz", 0.7), ("Rx", 2.5), ("Tdg",)])
        words = {"".join(rng.choice(list("IXYZ"), 4)): float(rng.normal()) for _ in range(4)}
        true = PauliSum(4, words).expectation(c.statevector())
        r = quasi_expectation(c, words, samples=40_000, seed=k)
        assert r["interval"][0] <= true <= r["interval"][1] and r["standard_error"] <= r["norm"] / math.sqrt(39_999)
        if r["standard_error"] > 0:
            pulls.append((r["mean"] - true) / r["standard_error"])
        big += abs(true) > 0.05
        assert r["norm"] == pytest.approx(sum(map(abs, words.values())) * 2 * (math.cos(0.7) + math.sin(0.7)) * (abs(math.cos(2.5)) + math.sin(2.5)))
    assert big >= 3 and max(map(abs, pulls)) < 4 and 0.4 < np.std(pulls) < 1.7


def test_quasi_probabilities_reach_many_qubits():
    n = 60  # a chain of 60 qubits: the parity of all X is known
    c = CircuitIR(n).append("H", [0]).append("T", [0])
    for q in range(n - 1):
        c.append("CNOT", [q, q + 1])
    r = quasi_expectation(c, "X" * n, samples=50_000, seed=1)
    assert abs(r["mean"] - math.cos(math.pi / 4)) < 5 * r["standard_error"] < 0.03 and r["norm"] == pytest.approx(math.sqrt(2))
    assert quasi_expectation(c, "I" * (n - 2) + "ZZ", samples=100)["mean"] == 1  # needs no rotation at all: exact


# ------------------------------------------------------------------ prediction
def test_predictions_hold_on_circuits_that_were_not_measured():
    rng = np.random.default_rng(6)
    make = lambda n, size, t: random_circuit(rng, n, size, [("T",)] * t)
    for _ in range(3):  # another program on the computer can spoil measured times; the limits are the same each time
        plan = MagicPlanner().fit([make(n, size, t) for n, size, t in ((4, 40, 2), (8, 60, 6), (12, 60, 10), (16, 80, 4), (18, 50, 12), (6, 100, 16), (20, 60, 8), (14, 120, 14))])
        r = plan.check([make(n, size, t) for n, size, t in ((5, 60, 12), (10, 80, 4), (15, 60, 14), (19, 70, 6), (20, 100, 2), (7, 50, 18))])
        if r["median_factor"] < 2.5 and r["worst_factor"] < 12 and r["right_choice"] >= 0.6 and r["planning_share"] < 0.2:
            break
    assert r["median_factor"] < 2.5 and r["worst_factor"] < 12 and r["right_choice"] >= 0.6 and r["planning_share"] < 0.2
    assert plan.predict(make(50, 100, 4))["use"] == "rank" and plan.predict(make(4, 200, 30))["use"] == "state"
    with pytest.raises(ValidationError):
        MagicPlanner().predict(make(2, 10, 1))


def test_wrong_input_is_refused():
    c = CircuitIR(2).h(0)
    for f in (lambda: amplitudes(c, ["000"]), lambda: amplitudes(c, [4]), lambda: amplitudes(c, [0], terms=0), lambda: quasi_expectation(c, "X"), lambda: quasi_expectation(c, {}), lambda: quasi_expectation(c, {"XX": 0.0}), lambda: quasi_expectation(c, "XX", samples=1)):
        with pytest.raises(ValidationError):
            f()
    with pytest.raises(FeatureNotAvailableError, match="decompose"):
        primitives(CircuitIR(3).append("Toffoli", [0, 1, 2]))
    with pytest.raises(FeatureNotAvailableError, match="only gates"):
        primitives(CircuitIR(1, 1).measure(0, 0))
