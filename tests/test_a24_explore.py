"""Protected regions and the search over compilers."""
import numpy as np
import pytest

import sansqrit as sq
from sansqrit.compiler import CompilerTarget
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.explore_a24 import METRICS, CompilerRegistry, _same, compile_protected, pareto_search, standard_compilers
from test_a24_egraph import random_circuit

LINE = CompilerTarget(name="line", basis=frozenset({"Rz", "Ry", "Rx", "CNOT"}), coupling=((0, 1), (1, 2)))


def test_a_protected_region_stays_and_the_rest_is_compiled():
    c = sq.CircuitIR(3).h(0).h(0).cx(0, 2)
    c.rx(0.1, 1).rx(-0.1, 1).cx(0, 1).cx(0, 1)  # cancels to nothing, but may not be touched
    c.h(2).cx(2, 0)
    out, r = compile_protected(c, [(3, 7)], target=LINE)
    a, b = r["regions"][0]
    assert out.instructions[a:b] == c.instructions[3:7] and r["verified"] is True
    assert all(i.name in {"Rz", "Ry", "Rx", "CNOT"} and (len(i.qubits) == 1 or abs(i.qubits[0] - i.qubits[1]) == 1) for i in out)
    free, _ = compile_protected(c, [], target=LINE)
    assert len(free) < len(out) and _same(c, free)


def test_illegal_operations_in_a_region_fail():
    for c, text in ((sq.CircuitIR(3).h(0), "not legal"), (sq.CircuitIR(3).cx(0, 2), "not legal")):
        with pytest.raises(ValidationError, match=text):
            compile_protected(c, [(0, 1)], target=LINE)
        compile_protected(c, [], target=LINE)  # outside a region it is translated
    for bad in ([(0, 9)], [(1, 1)], [(0, 1), (0, 1)], [(1, 2), (0, 1)]):
        with pytest.raises(ValidationError):
            compile_protected(sq.CircuitIR(3).x(0).x(1), bad, target=LINE)


def test_native_gates_of_a_device():
    zz = np.diag(np.exp(-0.15j * np.array([1, -1, -1, 1])))
    c = sq.CircuitIR(3).h(0).unitary(zz, [0, 1], label="acme_zz").h(1)
    out, r = compile_protected(c, [(1, 2)], target=LINE, native={"acme_zz": zz})
    assert out.instructions[r["regions"][0][0]].label == "acme_zz" and r["verified"]
    with pytest.raises(ValidationError, match="not legal"):
        compile_protected(c, [(1, 2)], target=LINE)
    with pytest.raises(ValidationError, match="outside"):
        compile_protected(c, [], target=LINE, native={"acme_zz": zz})
    with pytest.raises(ValidationError, match="declared"):
        compile_protected(c, [(1, 2)], target=LINE, native={"acme_zz": np.eye(4)})
    with pytest.raises(ValidationError, match="not coupled"):
        compile_protected(sq.CircuitIR(3).unitary(zz, [0, 2], label="acme_zz"), [(0, 1)], target=LINE, native={"acme_zz": zz})


def test_random_regions():
    rng = np.random.default_rng(3)
    for _ in range(12):
        c = sq.CircuitIR(3)
        marks = []
        for _ in range(3):
            for i in random_circuit(rng, 3, 4):
                c.append(i.name, i.qubits)
            start = len(c)
            c.cx(0, 1).rz(float(rng.uniform(0, 3)), 2).cx(2, 1)
            marks.append((start, len(c)))
        out, r = compile_protected(c, marks, target=LINE, verify=True)
        assert [out.instructions[a:b] for a, b in r["regions"]] == [c.instructions[a:b] for a, b in marks]


def dominated(p, points):
    return any(all(a <= b for a, b in zip(q, p)) and q != p for q in points)


def test_the_frontier_is_exactly_the_undominated_valid_results():
    rng = np.random.default_rng(5)
    for _ in range(4):
        c = random_circuit(rng, 3, 18)
        r = pareto_search(c)
        valid = [x for x in r["candidates"] if x["status"] == "valid"]
        points = [tuple(x["metrics"].values()) for x in valid]
        kept = {tuple(x["metrics"].values()) for x in r["frontier"]}
        assert kept == {p for p in points if not dominated(p, points)} and len(kept) == len(r["frontier"])
        for x in valid:
            assert np.isclose(abs(np.vdot(x["circuit"].unitary_matrix(), c.unitary_matrix())) / 8, 1)
            assert x["metrics"] == {m: METRICS[m](x["circuit"]) for m in r["metrics"]} and x["seconds"] >= 0
        assert {x["status"] for x in r["candidates"]} <= {"valid", "not applicable"}


def test_wrong_and_faulty_compilers_never_reach_the_frontier():
    reg = CompilerRegistry({"unchanged": lambda c: c.copy()})
    reg.add("empty", lambda c: sq.CircuitIR(c.n_qubits))
    reg.add("crash", lambda c: 1 / 0)
    r = pareto_search(sq.CircuitIR(2).h(0).cx(0, 1), registry=reg)
    assert [x["status"] for x in r["candidates"]] == ["valid", "wrong", "failed"] and [x["compiler"] for x in r["frontier"]] == ["unchanged"]
    with pytest.raises(ValidationError):
        reg.add("empty", lambda c: c)
    for bad in ({"metrics": ()}, {"metrics": ("beauty",)}, {"registry": CompilerRegistry()}, {"seconds": 0}):
        with pytest.raises(ValidationError):
            pareto_search(sq.CircuitIR(1).h(0), **bad)
    with pytest.raises(ResourceLimitExceeded):
        pareto_search(sq.CircuitIR(9))


def test_measured_circuits_can_trade_qubits_for_depth():
    c = sq.CircuitIR(4, 3).x(3).h(3)
    for q in range(3):
        c.h(q)
    c.cx(0, 3).cx(2, 3)
    for q in range(3):
        c.h(q).measure(q, q)
    r = pareto_search(c, metrics=("qubits", "depth"))
    assert {x["metrics"]["qubits"] for x in r["frontier"]} == {2, 4} and "qubits reused" in standard_compilers().entries

@pytest.mark.parametrize("basis", [{"U3", "CZ"}, {"Rz", "SX", "ECR"}, {"Rz", "Ry", "CNOT"}, {"Rz", "SX", "RXX"}, {"H", "Rz", "Ry", "CZ"}])
def test_compile_circuit_reaches_every_known_gate_set(basis):
    """Before 2.0.0a24, ``compile_circuit`` refused gates for which it had no written rule in the target's gates."""
    from sansqrit.compiler import CompilerTarget, compile_circuit
    c = sq.CircuitIR(3).h(0).y(1).t(2).cx(0, 1).cz(1, 2).swap(0, 2).ry(0.3, 1).append("Sdg", [2]).append("U3", [0], [0.1, 0.2, 0.3])
    out = compile_circuit(c, target=CompilerTarget(basis=frozenset(basis))).circuit
    assert {i.name for i in out} <= basis
    assert np.allclose(out.unitary_matrix(), c.unitary_matrix(), atol=1e-9)


def test_compile_circuit_still_refuses_an_incomplete_gate_set():
    from sansqrit.compiler import CompilerTarget, compile_circuit
    from sansqrit.errors import FeatureNotAvailableError
    with pytest.raises(FeatureNotAvailableError):
        compile_circuit(sq.CircuitIR(2).h(0).cx(0, 1), target=CompilerTarget(basis=frozenset({"Rz", "CNOT"})))
