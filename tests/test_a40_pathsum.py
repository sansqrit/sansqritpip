"""AR-199: symbolic execution as sums over paths."""
import numpy as np
import pytest
from a40_circuits import cuccaro, increments, random_circuit

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, UnboundParameterError, ValidationError
from sansqrit.pathsum_a40 import PathSum, prove_equal, turns
from sansqrit.quantum import CircuitIR, Parameter
from sansqrit.quantum.simulator import circuit_unitary


def matrix(c, values=None):
    n = c.n_qubits
    columns = [PathSum.of(c, values=x) for x in range(1 << n)]
    return np.array([[columns[x].amplitude(y).value(values) for x in range(1 << n)] for y in range(1 << n)])


def test_amplitudes_equal_the_matrix():
    rng = np.random.default_rng(1)
    for _ in range(30):
        n = int(rng.integers(1, 4))
        c = random_circuit(rng, n, int(rng.integers(3, 12)))
        c.global_phase = float(rng.uniform(-3, 3))
        assert abs(matrix(c) - circuit_unitary(c)).max() < 1e-9


def test_named_angles_stay_names():
    rng = np.random.default_rng(2)
    a, b = Parameter("a"), Parameter("b")
    values = {a: 0.37, b: -1.21}
    for _ in range(20):
        n = int(rng.integers(1, 4))
        c = random_circuit(rng, n, int(rng.integers(3, 10)), [a, b])
        assert abs(matrix(c, values) - circuit_unitary(c.bind(values))).max() < 1e-9


def test_answers_agree_with_matrices():
    rng = np.random.default_rng(3)
    seen = set()
    for _ in range(80):
        n = int(rng.integers(2, 4))
        a, b = (random_circuit(rng, n, int(rng.integers(1, 9)), kinds=2) for _ in range(2))
        assert prove_equal(a, a.copy()).status == "equal"
        result = prove_equal(a, b)
        seen.add(result.status)
        if result.status != "unknown":
            u, v = circuit_unitary(a), circuit_unitary(b)
            equal = abs(abs(np.trace(u.conj().T @ v)) / (1 << n) - 1) < 1e-9
            assert equal == (result.status == "equal")
    assert "different" in seen


@pytest.mark.parametrize("toffoli, seed", [(False, 1), (False, 7), (True, 4)])
def test_sixty_qubits_with_a_named_angle(toffoli, seed):
    rng = np.random.default_rng(seed)
    a = Parameter("a")
    c = CircuitIR(60)
    for _ in range(400):
        q = [int(x) for x in rng.choice(60, 3, replace=False)]
        k = int(rng.integers(7))
        [lambda: c.h(q[0]), lambda: c.t(q[0]), lambda: c.cx(*q[:2]), lambda: c.ccx(*q) if toffoli else c.cz(*q[:2]),
         lambda: c.rz(a, q[0]), lambda: c.s(q[1]), lambda: c.rx(0.3, q[1])][k]()
    assert prove_equal(c, c.copy()).status == "equal"
    assert prove_equal(c, c.copy().t(5)).status == "different"

def test_global_phase_counts_only_when_asked():
    a, b = CircuitIR(1).rz(0.3, 0), CircuitIR(1).p(0.3, 0)
    assert prove_equal(a, b).status == "equal"
    assert prove_equal(a, b, up_to_phase=False).status == "different"


def test_clean_helpers():
    a = CircuitIR(3).ccx(0, 1, 2)
    b = CircuitIR(3).ccx(0, 1, 2).cx(2, 1).cx(2, 1)
    assert prove_equal(a, b, clean=[2]).status == "equal"
    wrong = CircuitIR(2).cx(1, 0)
    assert prove_equal(CircuitIR(2), wrong).status == "different"
    assert prove_equal(CircuitIR(2), wrong, clean=[1]).status == "equal"


def test_two_adders_of_eight_bits():
    assert prove_equal(cuccaro(4), increments(4)).status == "equal"


def test_description():
    assert "->" in PathSum.of(CircuitIR(2).h(0).cx(0, 1)).describe()


@pytest.mark.parametrize("call, error", [
    (lambda: prove_equal(CircuitIR(1), CircuitIR(2)), ValidationError),
    (lambda: turns(float("nan")), ValidationError),
    (lambda: PathSum.of(CircuitIR(1).h(0)).amplitude(0), ValidationError),
    (lambda: PathSum.of(CircuitIR(2), values=0).amplitude("000"), ValidationError),
    (lambda: PathSum.of(CircuitIR(2), values=0).amplitude(4), ValidationError),
    (lambda: PathSum.of(CircuitIR(1).h(0), values=0).amplitude(0, max_paths=-1), ResourceLimitExceeded),
    (lambda: PathSum.of(cuccaro(6), max_terms=4), ResourceLimitExceeded),
    (lambda: PathSum.of(CircuitIR(1).rz(Parameter("a") * Parameter("b"), 0)), FeatureNotAvailableError),
    (lambda: PathSum.start(2).run(CircuitIR(3)), ValidationError),
    (lambda: PathSum.of(CircuitIR(1, 1).measure(0, 0)), FeatureNotAvailableError),
    (lambda: PathSum.of(CircuitIR(1).rz(Parameter("a"), 0), values=0).amplitude(0).value(), UnboundParameterError),
])
def test_wrong_inputs_and_limits(call, error):
    with pytest.raises(error):
        call()
