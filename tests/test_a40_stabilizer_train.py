"""AR-003: a Clifford circuit applied to a tensor train."""
import itertools

import numpy as np
import pytest

from sansqrit.errors import ValidationError
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.simulator import plain_evolution
from sansqrit.stabilizer_train_a40 import StabilizerTrain

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}


def circuit(rng, n, depth):
    c = CircuitIR(n)
    for _ in range(depth):
        q = [int(x) for x in rng.permutation(n)]
        if rng.random() < 0.3:
            k = int(rng.integers(5))
            if k < 2:
                getattr(c, ["t", "tdg"][k])(q[0])
            else:
                getattr(c, ["rx", "ry", "rz"][k - 2])(float(rng.uniform(-7, 7)), q[0])
        elif n > 1 and rng.random() < 0.5:
            k = int(rng.integers(5 if n > 2 else 4))
            if k == 3:
                c.rzz(float(rng.uniform(-3, 3)), *q[:2])
            elif k == 4:
                c.ccx(*q[:3])
            else:
                getattr(c, ["cx", "cz", "swap"][k])(*q[:2])
        else:
            getattr(c, ["h", "s", "sdg", "x", "y", "z", "sx"][int(rng.integers(7))])(q[0])
    return c

def state_vector(c):
    start = np.zeros(1 << c.n_qubits, complex)
    start[0] = 1
    return np.asarray(plain_evolution(c, start)).ravel()


def test_expectations_and_probabilities_are_exact():
    rng = np.random.default_rng(5)
    for _ in range(40):
        n = int(rng.integers(1, 5))
        c = circuit(rng, n, int(rng.integers(5, 60)))
        v = state_vector(c)
        s = StabilizerTrain.from_circuit(c)
        for word in itertools.product("IXYZ", repeat=n):
            m = np.eye(1)
            for q in range(n):
                m = np.kron(PAULI[word[q]], m)
            got = s.expectation({q: p for q, p in enumerate(word) if p != "I"})
            assert abs(np.vdot(v, m @ v).real - got) < 1e-9
        for b in range(1 << n):
            assert abs(abs(v[b]) ** 2 - s.probability(b)) < 1e-9
        assert s.free_rotations <= s.rotations


def test_sampling_follows_the_probabilities():
    c = circuit(np.random.default_rng(1), 5, 60)
    p = abs(state_vector(c)) ** 2
    counts = StabilizerTrain.from_circuit(c).sample(20000, seed=1)
    assert sum(counts.values()) == 20000
    assert max(abs(counts.get(format(i, "05b"), 0) / 20000 - p[i]) for i in range(32)) < 0.02


def test_hundreds_of_qubits_stay_small():
    c = CircuitIR(300).h(0)
    for q in range(299):
        c.cx(q, q + 1)
    c.t(0).t(150)
    s = StabilizerTrain.from_circuit(c)
    assert abs(s.expectation("Z0 Z299") - 1) < 1e-9
    assert s.report()["bond"] <= 4


def test_measurement():
    s = StabilizerTrain.from_circuit(CircuitIR(2).h(0).cx(0, 1))
    first = s.measure(0, rng=np.random.default_rng(3))
    assert abs(s.probability("11" if first else "00") - 1) < 1e-9


@pytest.mark.parametrize("call", [
    lambda: StabilizerTrain(0),
    lambda: StabilizerTrain(5000),
    lambda: StabilizerTrain(2).expectation("Q0"),
    lambda: StabilizerTrain(2).expectation("Z5"),
    lambda: StabilizerTrain(2).run(CircuitIR(3)),
    lambda: StabilizerTrain(1).rotate({0: "Z"}, float("nan")),
    lambda: StabilizerTrain(1).measure(3),
    lambda: StabilizerTrain(1).measure(0, value=1),
    lambda: StabilizerTrain(2).probability("0"),
    lambda: StabilizerTrain(2).probability(9),
    lambda: StabilizerTrain(1).sample(0),
])
def test_wrong_inputs_and_limits(call):
    with pytest.raises(ValidationError):
        call()


def test_a_small_bond_reports_its_error():
    rng = np.random.default_rng(9)
    c = circuit(rng, 8, 300)
    s = StabilizerTrain.from_circuit(c, max_bond=2)
    assert s.report()["bond"] <= 2 and s.error > 0
