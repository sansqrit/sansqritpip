"""AR-176, AR-177, AR-293, AR-298, AR-300 and AR-301 against brute force, matrix exponentials and formulas."""
import itertools
import math

import numpy as np
import pytest

from sansqrit import science_a43 as sci
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.problem.qubo import QUBO
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.parameters import Parameter


@pytest.mark.parametrize("seed", range(10))
def test_qubo_ising_and_truncation_on_every_point(seed):
    rng = np.random.default_rng(seed)
    q = QUBO(np.triu(rng.uniform(-5, 5, (6, 6))), offset=1.5)
    h, J, offset = q.to_ising()
    back = sci.ising_to_qubo(h, J, offset)
    rounded, bound = sci.truncate_qubo(q, 6)
    for x in itertools.product((0, 1), repeat=6):
        z = 1 - 2 * np.array(x)
        assert sci.ising_energy(h, J, offset, z) == pytest.approx(q.energy(x)) == pytest.approx(back.energy(x))
        assert abs(rounded.energy(x) - q.energy(x)) <= bound + 1e-9
    report = sci.model_report(q, bits=8)
    assert report["optimum"]["energy"] == pytest.approx(min(q.energy(x) for x in itertools.product((0, 1), repeat=6)))
    assert report["statevector_bytes"] == 16 * 64 and report["truncation"]["energy_error_bound"] > 0


def test_model_limits_and_wrong_inputs():
    big = QUBO(np.eye(40))
    assert sci.model_report(big)["optimum"] is None
    with pytest.raises(ResourceLimitExceeded):
        sci.model_report(big, max_variables=30)
    for bad in (lambda: sci.ising_to_qubo([1], np.zeros((2, 2))), lambda: sci.ising_to_qubo([1, 1], np.array([[0, 0], [1, 0]])),
                lambda: sci.ising_energy([1], np.zeros((1, 1)), 0, [0]), lambda: sci.truncate_qubo(big, 1), lambda: sci.model_report(None)):
        with pytest.raises(ValidationError):
            bad()


def test_schwinger_trotter_converges_to_the_exact_result():
    out = sci.schwinger_study(4, time_=1.0, steps=(2, 4, 8, 16))
    errors = [r["state_error"] for r in out["trotter"]]
    assert errors == sorted(errors, reverse=True) and errors[-1] < 0.02
    assert errors[0] / errors[-1] > 30  # second order: eight times more steps, about 64 times less error
    assert out["trotter"][-1]["particle_density"] == pytest.approx(out["exact_particle_density"], abs=0.01)
    assert sci.schwinger_study(3, time_=0.0, steps=(1,))["exact_particle_density"] == pytest.approx(0)
    H = sci.schwinger_hamiltonian(4)
    total = sum(sci._on(4, {n: sci._Z}) for n in range(4))
    assert np.allclose(H, H.conj().T) and np.allclose(H @ total, total @ H)
    for bad in (lambda: sci.schwinger_study(1), lambda: sci.schwinger_hamiltonian(4, mass=float("nan")), lambda: sci.schwinger_circuit(4, 1.0, 0)):
        with pytest.raises(ValidationError):
            bad()


def test_optimised_pulse_beats_the_square_pulse():
    out = sci.robust_pulse_study()
    assert out["optimised_mean_infidelity"] < out["square_mean_infidelity"] / 10
    assert out["optimised_worst"] < out["square_worst"] and np.abs(out["amplitudes"]).max() <= 2.0 + 1e-9
    for bad in ({"detunings": ()}, {"steps": 1}, {"duration": 1.0, "bound": 1.0}, {"detunings": (float("inf"),)}):
        with pytest.raises(ValidationError):
            sci.robust_pulse_study(**bad)


@pytest.mark.parametrize("n, p", [(1, 0.0), (4, 0.0), (4, 0.05), (5, 0.2)])
def test_sensing_matches_the_formulas(n, p):
    out = sci.sensing_study(n, dephasing=p, phase=0.2)
    assert out["fisher_ghz"] == pytest.approx(n * n * (1 - 2 * p) ** (2 * n))
    assert out["fisher_single_probes"] == pytest.approx(n * (1 - 2 * p) ** 2)
    if out["ghz_rmse"] is not None and out["ghz_cramer_rao"]:
        assert 0.7 * out["ghz_cramer_rao"] < out["ghz_rmse"] < 1.5 * out["ghz_cramer_rao"]
    for bad in ({"qubits": 0}, {"dephasing": 0.9}, {"phase": 4.0}, {"shots": 0}, {"repeats": 1}):
        with pytest.raises(ValidationError):
            sci.sensing_study(**bad)


def test_symbolic_matrices_identities_and_expectations():
    sp = pytest.importorskip("sympy")
    from sansqrit import symbolic_a43 as sym
    a, b = Parameter("a"), Parameter("b")
    every = CircuitIR(3).h(0).x(1).y(2).z(0).s(1).sdg(2).t(0).rx(a, 1).ry(2 * a + b, 2).rz(b, 0).cx(0, 2).cz(1, 0)
    every.append("SWAP", [0, 2]).append("CP", [2, 1], [a]).append("RZZ", [1, 2], [b]).append("Phase", [0], [a * b]).append("Tdg", [1])
    assert sym.check_numeric(every)["largest_difference"] < 1e-9
    assert sym.prove_equivalent(CircuitIR(1).h(0).rz(a, 0).h(0), CircuitIR(1).rx(a, 0))
    assert sym.prove_equivalent(CircuitIR(1).rz(a, 0).rz(b, 0), CircuitIR(1).rz(a + b, 0))
    assert sym.prove_equivalent(CircuitIR(1).rz(math.pi, 0), CircuitIR(1).z(0))
    assert not sym.prove_equivalent(CircuitIR(1).rz(math.pi, 0), CircuitIR(1).z(0), up_to_phase=False)
    assert not sym.prove_equivalent(CircuitIR(1).rx(a, 0), CircuitIR(1).rx(b, 0))
    value = sym.symbolic_expectation(CircuitIR(2).ry(a, 0).cx(0, 1), "ZZ")
    assert value == 1
    assert sp.simplify(sym.symbolic_expectation(CircuitIR(1).ry(a, 0), "Z") - sp.cos(sp.Symbol("a", real=True))) == 0
    with pytest.raises(ResourceLimitExceeded):
        sym.symbolic_unitary(CircuitIR(5))
    with pytest.raises(FeatureNotAvailableError):
        sym.symbolic_unitary(CircuitIR(1, 1).measure(0, 0))
    with pytest.raises(FeatureNotAvailableError):
        sym.symbolic_unitary(CircuitIR(3).ccx(0, 1, 2))
    with pytest.raises(ValidationError):
        sym.symbolic_expectation(CircuitIR(2), "Z")
    with pytest.raises(VerificationError):
        sym.check_numeric(CircuitIR(1).rx(0.1, 0), tol=-1.0)
