"""Compiler stack: exact equivalence, an independent check of the source map, pass contracts and export reports."""
import json
from importlib.util import find_spec

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.device_profile import DeviceProfile
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.quantum import Parameter
from sansqrit.quantum.circuit_ir import Instruction
from sansqrit.quantum.simulator import instruction_matrix
from sansqrit.stack_a24 import PASSES, StackPass, Unit, compile_stack


def device(n, edges, basis, directed=False):
    return DeviceProfile("test", n, tuple(basis), tuple(edges), {**{g: 5e-8 for g in basis}, **({"CNOT": 4e-7} if "CNOT" in basis else {})}, (1e-4,) * n, (8e-5,) * n, directed=directed)


LINE = ((0, 1), (1, 2), (2, 3))
DEVICES = {
    "line-sx": device(4, LINE, ("Rz", "SX", "X", "CNOT")),
    "tree-directed": device(5, ((0, 1), (1, 2), (1, 3), (3, 4)), ("U3", "CNOT"), True),
    "ring-cz": device(4, (*LINE, (3, 0)), ("Rz", "Ry", "CZ")),
    "line-ecr": device(4, LINE, ("Rz", "SX", "X", "ECR"), True),
}


def random_circuit(seed, n=None):
    rng = np.random.default_rng(seed)
    n = n or int(rng.integers(2, 5))
    c = sq.CircuitIR(n)
    for _ in range(14):
        a, b = (int(x) for x in rng.permutation(n)[:2])
        [lambda: c.h(a), lambda: c.rz(float(rng.normal()), a), lambda: c.cx(a, b), lambda: c.swap(a, b), lambda: c.t(a), lambda: c.append("Tdg", [a]), lambda: c.cz(a, b),
         lambda: c.append("ECR", [a, b]), lambda: c.barrier(), lambda: c.cp(0.4, a, b), lambda: c.ccx(*(int(x) for x in rng.permutation(n)[:3])) if n > 2 else c.x(a)][int(rng.integers(11))]()
    return c


@pytest.mark.parametrize("name", DEVICES)
def test_random_circuits_stay_exact_and_fit_the_device(name):
    d = DEVICES[name]
    edges = {frozenset(e) for e in d.coupling}
    for seed in range(12):
        r = compile_stack(random_circuit(seed), d, seed=seed)
        assert r.verify()
        for i in r.circuit:
            assert not i.is_gate or i.name in d.basis
            assert not i.is_gate or len(i.qubits) < 2 or (i.qubits in d.coupling if d.directed else frozenset(i.qubits) in edges)
        assert len(r.schedule) == len(r.circuit) and r.duration_seconds == pytest.approx(max((a + b for a, b in r.schedule), default=0))


def test_verify_notices_a_wrong_program():
    r = compile_stack(random_circuit(3, 3), DEVICES["line-sx"])
    r.circuit.instructions.append(Instruction("X", (0,)))
    assert not r.verify()
    with pytest.raises(ResourceLimitExceeded):
        compile_stack(sq.CircuitIR(1, 1).h(0).measure(0, 0)).verify()


@pytest.mark.parametrize("name", DEVICES)
def test_the_source_map_gate_by_gate(name):
    """Without simplification, what each source gate became must itself be that gate, on the wires it had at that moment."""
    d = DEVICES[name]
    for seed in range(8):
        c = random_circuit(seed)
        r = compile_stack(c, d, passes=("two_qubit", "route", "native"), seed=seed)
        where = {p: q for q, p in enumerate(r.initial_layout)}
        parts = {k: [] for k in range(len(c))}
        added = []
        for k, i in enumerate(r.circuit):
            origins = r.origins(k)
            if not origins:  # part of an inserted SWAP; finished once its matrix is one
                added.append(i)
                pair = sorted({q for j in added for q in j.qubits})
                if len(pair) == 2 and same_gate(added, tuple(pair), sq.CircuitIR(2).swap(0, 1).unitary_matrix()) and (k + 1 == len(r.circuit) or r.origins(k + 1) or r.circuit.instructions[k + 1].name in {"CNOT", "CZ", "ECR", "U3", "Rz", "SX", "X", "Ry"}):
                    a, b = pair
                    where[a], where[b] = where.get(b), where.get(a)
                    added = []
                continue
            (o,) = origins
            assert k in r.outputs(o)
            parts[o].append(Instruction(i.name, tuple(where[p] for p in i.qubits), i.params, matrix=i.matrix))
        assert not added
        for k, i in enumerate(c):
            if i.is_gate:
                assert same_gate(parts[k], i.qubits, instruction_matrix(i)), (seed, k, i.name)


def same_gate(parts, qubits, want):
    """Equality up to phase of a list of instructions with one matrix, whose first listed wire is the most significant bit."""
    local = sq.CircuitIR(len(qubits))
    index = {q: len(qubits) - 1 - k for k, q in enumerate(qubits)}
    for i in parts:
        if set(i.qubits) - set(index):
            return False
        local.append(i.name, [index[q] for q in i.qubits], i.params, matrix=i.matrix)
    return abs(np.trace(local.unitary_matrix().conj().T @ want)) == pytest.approx(1 << len(qubits), abs=1e-6)


def test_joined_and_cancelled_gates_are_explained():
    c = sq.CircuitIR(2).h(0).h(0).cx(0, 1).t(1).s(1).x(0).append("I", [0])
    r = compile_stack(c)
    assert r.verify() and r.removed == {0: "cancelled with its inverse", 1: "cancelled with its inverse"}
    assert [(i.name, r.origins(k)) for k, i in enumerate(r.circuit)] == [("CNOT", (2,)), ("U3", (5, 6)), ("U3", (3, 4))] or r.outputs(3) == r.outputs(4) != ()
    nothing = compile_stack(sq.CircuitIR(1).s(0).z(0).s(0))
    assert len(nothing.circuit) == 0 and set(nothing.removed.values()) == {"joined gates are the identity"} and nothing.verify()


@pytest.mark.parametrize("name", ["line-sx", "ring-cz"])
def test_measured_and_conditional_programs_keep_their_outcomes(name):
    from sansqrit.noise_a11 import NoiseModel, exact_noisy
    c = sq.CircuitIR(3, 3).h(0).cx(0, 2).measure(0, 0).ry(0.7, 1).x(2, condition=(0, 1)).cz(1, 2).h(1).reset(0).h(0).cx(0, 1).measure([0, 1, 2], [1, 2, 0])
    r = compile_stack(c, DEVICES[name])
    a, b = (exact_noisy(x, NoiseModel(calibration_id="none"))["probabilities"] for x in (c, r.circuit))
    assert {k: v for k, v in a.items() if v > 1e-9} == pytest.approx({k: v for k, v in b.items() if v > 1e-9}, abs=1e-7)
    assert set(range(len(c))) == set().union(*r.source_map) | set(r.removed)


def test_free_parameters_survive():
    a = Parameter("a")
    r = compile_stack(sq.CircuitIR(2).h(0).rz(a, 0).cx(0, 1).rz(a * 2, 1), DEVICES["line-sx"])
    assert r.circuit.num_parameters == 1
    bound = compile_stack(sq.CircuitIR(2).h(0).rz(0.4, 0).cx(0, 1).rz(0.8, 1), DEVICES["line-sx"])
    x, y = r.circuit.bind([0.4]).unitary_matrix(), bound.circuit.unitary_matrix()
    if r.initial_layout == bound.initial_layout and r.final_layout == bound.final_layout:
        assert np.allclose(x, y, atol=1e-7)


def test_the_manager_enforces_what_passes_declare():
    c, d = random_circuit(1, 3).ccx(0, 1, 2), DEVICES["line-sx"]
    with pytest.raises(ValidationError, match="native needs two_qubit_gates, connected"):
        compile_stack(c, d, passes=("native",))
    with pytest.raises(ValidationError, match="schedule needs native"):
        compile_stack(c, d, passes=("two_qubit", "route", "schedule"))
    order = ("two_qubit", "route", "native")

    def spoil(work, seed):
        work.units.append(Unit(Instruction("H", (0,)), frozenset([0])))

    def forget(work, seed):
        work.units.pop()
    with pytest.raises(ValidationError, match="spoil broke native without declaring it"):
        compile_stack(c, d, passes=(*order, StackPass("spoil", "mapped", spoil)))
    with pytest.raises(ValidationError, match="liar did not establish native"):
        compile_stack(c, d, passes=("two_qubit", "route", StackPass("liar", "mapped", lambda w, s: None, gives=("native",))))
    with pytest.raises(ValidationError, match="forget lost track"):
        compile_stack(sq.CircuitIR(1).h(0).t(0), passes=(StackPass("forget", "dag", forget),))
    with pytest.raises(ValidationError, match="unknown passes"):
        compile_stack(c, d, passes=("polish",))
    with pytest.raises(ValidationError, match="unknown properties"):
        compile_stack(c, passes=(StackPass("p", "dag", forget, gives=("beauty",)),))


def test_the_trace_records_stages_seeds_and_lost_properties():
    c, d = random_circuit(5, 4), DEVICES["line-sx"]
    a, b = compile_stack(c, d, seed=4), compile_stack(c, d, seed=4)
    assert a.manifest() == b.manifest() and json.loads(json.dumps(a.manifest())) == a.manifest()
    assert [t["stage"] for t in a.trace] == ["dag"] * 4 + ["mapped"] * 2 + ["dag", "scheduled"]
    assert {t["pass"]: t["seed"] for t in a.trace}["route"] == 4 and {t["pass"]: t["seed"] for t in a.trace}["native"] is None
    assert a.trace[-1]["properties"] == ["connected", "native", "scheduled", "two_qubit_gates"] and "scheduled" in PASSES["route"].breaks


def test_every_export_reports_what_it_loses():
    c = sq.CircuitIR(2, 2, global_phase=0.3).h(0).cx(0, 1).barrier().measure([0, 1], [0, 1])
    r = compile_stack(c, DEVICES["tree-directed"])
    keep, q3 = r.export("sqir"), r.export("qasm3")
    assert not any("phase" in x for x in keep["losses"]) and any("start times" in x for x in keep["losses"]) and any("source map" in x for x in keep["losses"])
    assert any(x.startswith("global phase of") for x in q3["losses"]) and q3["constructs"]["global phase"] == "left out" and q3["constructs"]["measurement at the end"] == "read and write"
    assert compile_stack(sq.CircuitIR(2).h(0).cx(0, 1)).export("qasm3")["read_back"] is True and "OPENQASM 3" in q3["payload"] and q3["manifest"]["source_map"]
    source = r.export("cirq-py")
    assert "barriers" in source["losses"] and source["read_back"] is None
    with pytest.raises(ValidationError, match="qasm2 cannot carry"):
        compile_stack(sq.CircuitIR(1).rx(Parameter("a"), 0)).export("qasm2")
    with pytest.raises(ValidationError, match="unknown format"):
        r.export("qir")


@pytest.mark.skipif(find_spec("qiskit") is None, reason="needs Qiskit")
def test_qiskit_agrees_with_the_compiled_program():
    from qiskit.quantum_info import Operator
    r = compile_stack(random_circuit(7, 3), DEVICES["line-sx"], seed=1)
    assert np.allclose(Operator(r.export("qiskit")["payload"]).data, r.circuit.unitary_matrix(), atol=1e-7)
