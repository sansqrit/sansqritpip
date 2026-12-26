"""AR-005: equality saturation, compared with exact matrices."""
import itertools
import math

import numpy as np
import pytest
from a41_circuits import random_circuit

from sansqrit import egraph_a41 as eg
from sansqrit.errors import ResourceLimitExceeded, UnboundParameterError, ValidationError, VerificationError
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.parameters import Parameter


@pytest.mark.parametrize("seed", range(6))
def test_result_has_the_same_matrix_and_is_not_more_expensive(seed):
    c = random_circuit(3 + seed % 2, 30, seed)
    out = eg.saturate_optimize(c, max_seconds=15, max_iterations=6)
    assert np.abs(out.circuit.unitary_matrix() - c.unitary_matrix()).max() < 1e-8
    cost = lambda x: sum(eg.default_cost(i.name, i.qubits) for i in x)
    assert cost(out.circuit) <= cost(c)
    r = out.report
    assert r["max_difference"] < 1e-8 and r["peak_bytes"] > 0 and r["seconds"] > 0 and r["dense_state_bytes"] == 16 << c.n_qubits
    assert r["growth"] and all(g["nodes"] >= g["classes"] > 0 for g in r["growth"]) and r["stopped_by"]


def test_reductions_that_need_reordering():
    c = CircuitIR(3).h(0).t(1).h(0).cx(1, 2).t(1).h(2).h(2).cx(1, 2)
    out = eg.saturate_optimize(c)
    assert [i.name for i in out.circuit] == ["S"] and out.circuit.instructions[0].qubits == (1,)


def test_cnot_turned_by_hadamards_and_global_phase_kept():
    c = CircuitIR(2, global_phase=0.4).h(0).h(1).cx(0, 1).h(0).h(1)
    out = eg.saturate_optimize(c).circuit
    assert [(i.name, i.qubits) for i in out] == [("CNOT", (1, 0))] and out.global_phase == 0.4


def test_measurements_and_conditions_are_walls():
    c = CircuitIR(1, 1).h(0).measure(0, 0).h(0)
    c.append("X", [0], condition=(0, 1))
    c.append("X", [0])
    assert [i.name for i in eg.saturate_optimize(c).circuit] == ["H", "measure", "H", "X", "X"]


def test_every_rule_is_an_equality():
    gates = [(n, q, ()) for n in ("H", "X", "Z", "S", "Sdg", "T", "Tdg") for q in ((0,), (1,))]
    gates += [(n, q, (a,)) for n in ("Rz", "Rx", "Phase") for q in ((0,), (1,)) for a in (0.7, -0.7, 2 * math.pi)]
    gates += [(n, q, ()) for n in ("CNOT", "CZ", "SWAP") for q in ((0, 1), (1, 0), (1, 2))]
    for a, b in itertools.product(gates, repeat=2):
        if eg.commute(a, b):
            assert eg.window_distance((a, b), (b, a)) < 1e-9, (a, b)
        new = eg.rewrite((a, b))
        if new is not None:
            assert eg.window_distance((a, b), new) < 1e-9, (a, b, new)
    small = [g for g in gates if g[0] in ("H", "X", "Z", "CNOT", "CZ")]
    hits = 0
    for window in itertools.product(small, repeat=3):
        new = eg.rewrite(window)
        if new is not None:
            hits += 1
            assert eg.window_distance(window, new) < 1e-9, (window, new)
    assert hits >= 12


def test_a_wrong_rule_stops_the_run(monkeypatch):
    monkeypatch.setattr(eg, "rewrite", lambda w: [] if len(w) == 2 else None)
    with pytest.raises(VerificationError):
        eg.saturate_optimize(CircuitIR(1).h(0).t(0))


def test_limits_and_wrong_inputs():
    c = random_circuit(4, 60, 1)
    stopped = eg.saturate_optimize(c, max_nodes=80, max_rounds=1)
    assert "node limit" in stopped.report["stopped_by"] and max(g["nodes"] for g in stopped.report["growth"]) < 90
    assert np.abs(stopped.circuit.unitary_matrix() - c.unitary_matrix()).max() < 1e-8
    with pytest.raises(ResourceLimitExceeded):
        eg.saturate_optimize(c, max_gates=10)
    for bad in ({"max_nodes": 0}, {"window": 3}, {"max_seconds": 0}, {"cost": lambda n, q: 0.0}, {"cost": lambda n, q: math.inf}):
        with pytest.raises(ValidationError):
            eg.saturate_optimize(c, **bad)
    with pytest.raises(UnboundParameterError):
        eg.saturate_optimize(CircuitIR(1).rz(Parameter("a"), 0))
    with pytest.raises(ResourceLimitExceeded):
        eg.window_distance([("H", (q,), ()) for q in range(9)], [])
    assert len(eg.saturate_optimize(CircuitIR(2)).circuit) == 0
