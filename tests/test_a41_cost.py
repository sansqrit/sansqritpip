"""AR-218: the cost model against a density-matrix simulation with noise that is written here."""
import math

import numpy as np
import pytest
from a41_circuits import random_circuit

from sansqrit.cost_a41 import CostModel, choose_circuit, evaluate_cost_model, fit_cost_model, optimize_for
from sansqrit.device_profile import DeviceProfile
from sansqrit.errors import ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.quantum.circuit_ir import CircuitIR

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}


def noisy_success(c, one, two):
    """<psi|rho|psi> where every gate is followed by depolarizing noise on its qubits."""
    n = c.n_qubits
    rho = np.zeros((1 << n, 1 << n), dtype=complex)
    rho[0, 0] = 1
    for i in c:
        part = CircuitIR(n)
        part.append(i.name, i.qubits, i.params)
        u = part.unitary_matrix()
        rho = u @ rho @ u.conj().T
        p = one if len(i.qubits) == 1 else two
        mixed = np.zeros_like(rho)
        words = [""]
        for _ in i.qubits:
            words = [w + s for w in words for s in "IXYZ"]
        for word in words:
            full = np.array([[1]])
            for q in reversed(range(n)):
                full = np.kron(full, PAULI[word[i.qubits.index(q)]] if q in i.qubits else PAULI["I"])
            mixed += full @ rho @ full.conj().T
        rho = (1 - p) * rho + p * mixed / len(words)
    psi = c.statevector()
    return float((psi.conj() @ rho @ psi).real)


def samples(seeds):
    return [(c, noisy_success(c, 0.002, 0.03)) for c in (random_circuit(3, 8 + s % 30, s) for s in seeds)]


def test_fitted_model_predicts_circuits_it_has_not_seen():
    model = fit_cost_model(samples(range(30)))
    assert 0 < model.one_qubit_error < 0.01 and 0.01 < model.two_qubit_error < 0.05
    score = evaluate_cost_model(model, samples(range(100, 130)))
    assert score["rms_error"] < 0.05 and score["rank_correlation"] > 0.9
    assert score["rank_correlation"] > score["gate_count_rank_correlation"]


def test_estimate_counts_time_and_waiting():
    m = CostModel(one_qubit_error=0.01, two_qubit_error=0.1, one_qubit_seconds=1.0, two_qubit_seconds=3.0, idle_rate=0.01)
    e = m.estimate(CircuitIR(2).h(1).h(0).h(0).cx(0, 1))
    assert e["duration_seconds"] == 5.0 and e["idle_seconds"] == 1.0 and e["two_qubit_gates"] == 1
    assert math.isclose(e["predicted_success"], 0.99 ** 3 * 0.9 * math.exp(-0.01))


def test_choose_and_optimize_keep_the_operator():
    model = CostModel()
    source = CircuitIR(2).h(0).h(1).cx(0, 1).h(0).h(1)
    out = choose_circuit(source, {"as written": source, "turned": CircuitIR(2).cx(1, 0)}, model)
    assert out["best"] == "turned" and out["change"]["gates"] == -4 and out["change"]["predicted_success"] > 0 and out["seconds"] > 0
    found = optimize_for(source, model)
    assert found["rewritten"] and found["after"]["gates"] == 1 and found["change"]["depth"] < 0 and found["max_difference"] < 1e-9
    with pytest.raises(VerificationError):
        choose_circuit(source, {"other": CircuitIR(2).cx(0, 1)}, model)
    with pytest.raises(VerificationError):
        choose_circuit(source, {"wider": CircuitIR(3).cx(1, 0)}, model)


def test_from_profile_and_named_gates():
    profile = DeviceProfile("p", 2, ("CNOT", "H"), ((0, 1),), {"CNOT": 3e-7, "H": 2e-8}, (1e-4, 1e-4), (1e-4, 1e-4), gate_errors={"CNOT": 0.02, "H": 0.001})
    m = CostModel.from_profile(profile)
    assert m.error("CNOT", (0, 1)) == 0.02 and m.seconds("H", (0,)) == 2e-8 and math.isclose(m.idle_rate, 1e4)


def test_wrong_inputs():
    for bad in ({"one_qubit_error": 1.0}, {"two_qubit_error": -0.1}, {"idle_rate": math.inf}, {"gate_errors": {"H": 2.0}}):
        with pytest.raises(ValidationError):
            CostModel(**bad)
    c = CircuitIR(1).h(0)
    for bad in ([(c, 0.9)], [(c, 0.9)] * 2 + [(c, 0.0)], [(c, 0.9)] * 2 + [(c, 1.1)], [(CircuitIR(1), 0.9)] * 3):
        with pytest.raises(ValidationError):
            fit_cost_model(bad)
    with pytest.raises(ValidationError):  # equal proportions of one- and two-qubit gates: cannot be told apart
        fit_cost_model([(CircuitIR(2).compose(CircuitIR(2).h(0).cx(0, 1)), 0.9)] * 3)
    with pytest.raises(ValidationError):
        CostModel().estimate(CircuitIR(3).ccx(0, 1, 2))
    with pytest.raises(ValidationError):
        choose_circuit(c, {}, CostModel())
    with pytest.raises(ValidationError):
        choose_circuit(CircuitIR(1, 1).measure(0, 0), {"x": c}, CostModel())
    with pytest.raises(ResourceLimitExceeded):
        choose_circuit(CircuitIR(11), {"x": CircuitIR(11)}, CostModel())
