"""Direct tests for built rows that no earlier test used (found by the coverage map)."""
import json
import math
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.quantum import CircuitIR, Parameter, PauliSum

ROOT = Path(__file__).resolve().parents[1]


def test_canonical_names_and_unknown_gate():
    from sansqrit.quantum import canonical_name
    assert [canonical_name(x) for x in ("cx", "CX", "ccx", "h", "Measure")] == ["CNOT", "CNOT", "Toffoli", "H", "measure"]
    with pytest.raises(ValidationError):
        canonical_name("warp")


@pytest.mark.parametrize("wires", [3, 4, 5])
@pytest.mark.parametrize("gate", ["MCX", "MCZ"])
def test_lower_multicontrol_is_exact(gate, wires):
    from sansqrit.compiler_a7 import lower_multicontrol
    c = CircuitIR(wires).append(gate, list(range(wires)))
    out = lower_multicontrol(c)
    assert {i.name for i in out} <= {"H", "CNOT", "Phase"}
    assert np.allclose(out.unitary_matrix(), c.unitary_matrix(), atol=1e-10)
    with pytest.raises(ResourceLimitExceeded):
        lower_multicontrol(c, max_wires=2)


def test_circuit_svg_is_escaped_xml():
    from sansqrit.compiler_a7 import circuit_svg
    c = CircuitIR(2, 1).h(0).measure(0, 0).x(1, condition=(0, 1))
    root = ET.fromstring(circuit_svg(c))
    text = [e.text for e in root.iter() if e.tag.endswith("text")]
    assert {"H", "X", "measure", "q0", "c0"} <= set(text)
    with pytest.raises(ResourceLimitExceeded):
        circuit_svg(c, max_ops=1)


def test_pass_manager_enforces_conditions():
    from sansqrit.compiler_passes import CompilerPass, PassManager
    c = CircuitIR(1).x(0).x(0)
    drop = lambda c: CircuitIR(c.n_qubits, c.n_clbits)
    out, trace = PassManager([CompilerPass("cancel", drop, lambda c: len(c) == 2, lambda c: len(c) == 0)]).run(c)
    assert len(out) == 0 and trace[0]["before"] == 2 and len(c) == 2
    with pytest.raises(ValidationError, match="precondition"):
        PassManager([CompilerPass("p", drop, precondition=lambda c: False)]).run(c)
    with pytest.raises(ValidationError, match="postcondition"):
        PassManager([CompilerPass("p", drop, postcondition=lambda c: False)]).run(c)


def test_transitions_share_structure_but_not_values():
    from sansqrit.matrix_engine import MatrixEngine
    e = MatrixEngine()
    ry = lambda t: np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    for t in (0.2, 0.9):
        got = np.zeros((2, 2), complex)
        for col, rows in enumerate(e.transitions(ry(t))):
            for row, value in rows:
                got[row, col] = value
        assert np.allclose(got, ry(t))
    assert e.stats["recipe_misses"] == 1 and e.stats["recipe_hits"] == 1


def test_product_backend_matches_statevector():
    c = CircuitIR(4).h(0).ry(0.7, 1).t(0).swap(0, 3).rx(1.1, 2)
    shots = 20000
    counts = sq.Emulator().run(c, backend="product", shots=shots, seed=3).counts
    exact = c.probabilities()
    assert sum(counts.values()) == shots
    for k in map("".join, product("01", repeat=4)):
        p = exact.get(k, 0.0)
        assert abs(counts.get(k, 0) / shots - p) < 5 * math.sqrt(p * (1 - p) / shots) + 1e-9
    with pytest.raises(Exception):
        sq.Emulator().run(CircuitIR(2).h(0).cx(0, 1), backend="product", shots=10)


def test_formula_plan_and_palette_rebind():
    from sansqrit.matrix_engine import FormulaPlan, MatrixEngine, SparseMatrix
    e = MatrixEngine()
    sparse = lambda m: SparseMatrix.from_entries(m.shape, {(int(i), int(j)): m[i, j] for i, j in zip(*np.nonzero(m))})
    dense = lambda s: s.to_dense()
    a, b = np.array([[1, 2], [3, 4j]]), np.array([[5, 6], [0, 8]])
    plan = e.plan(sparse(a), sparse(b))
    assert isinstance(plan, FormulaPlan) and np.allclose(dense(plan.evaluate(sparse(a), sparse(b))), a @ b)
    assert np.allclose(dense(plan.evaluate(sparse(a * 2), sparse(b + (b != 0)))), (a * 2) @ (b + (b != 0)))
    with pytest.raises(ValidationError):
        plan.evaluate(sparse(b), sparse(a))
    a, b = np.array([[2, 3], [3, 2]]), np.array([[5, 7], [7, 5]])
    plan = e.plan(sparse(a), sparse(b))
    slots = lambda s: [v for _, _, v in s.entries]
    from sansqrit.palette_engine import PaletteFormula, prepare_palette
    palette = prepare_palette(plan, slots(sparse(a)), slots(sparse(b)))
    assert isinstance(palette, PaletteFormula) and len(palette.pairs) == 4 < len(plan.terms)
    coords, values = palette.bind()
    assert np.allclose([(a @ b)[i, j] for i, j in coords], values)
    coords, values = palette.bind(palette.left_palette * 10)
    assert np.allclose([(10 * a @ b)[i, j] for i, j in coords], values)


def test_vqd_finds_ground_and_excited_state():
    from sansqrit.quantum import vqd
    h = PauliSum(1, {"Z": 0.7, "X": 0.4})
    c = CircuitIR(1).ry(Parameter("a"), 0).rz(Parameter("b"), 0)
    r = vqd(h, c, states=2, seed=1)
    records = r["states"] if isinstance(r, dict) else r
    assert np.allclose([x["energy"] for x in records], np.linalg.eigvalsh(h.to_matrix()), atol=1e-4)
    assert max(records[1]["overlaps"]) < 1e-4


def test_rhf_and_fci_against_closed_forms():
    from sansqrit.quantum import fci, rhf
    # One orbital, two electrons: E = 2h + (11|11).
    r = rhf([[-1.25]], [[1.0]], np.full((1, 1, 1, 1), 0.67), 2, nuclear_energy=0.7)
    assert r["energy"] == pytest.approx(-2.5 + 0.67 + 0.7)
    with pytest.raises(ValidationError):
        rhf([[-1.25]], [[1.0]], np.full((1, 1, 1, 1), 0.67), 1)
    h = np.array([[-1.0, 0.3], [0.3, 0.5]])
    terms = [(h[i, j], ((i, True), (j, False))) for i in range(2) for j in range(2)]
    assert np.allclose(fci(2, 1, terms, constant=0.2)["energies"], np.linalg.eigvalsh(h) + 0.2)


def test_discrete_expectation_reports_exact_mean():
    from sansqrit.science_experiments import discrete_expectation
    r = discrete_expectation([0, 1, 4], [0.5, 0.3, 0.2], shots=2000, seed=2)
    assert r["exact_mean"] == pytest.approx(1.1)
    assert abs(r["estimate"] - 1.1) < 0.1 and abs(r["mc_mean"] - 1.1) < 5 * r["mc_standard_error"]
    with pytest.raises(ValidationError):
        discrete_expectation([0, 1], [0.5, 0.6])


def test_event_windows_backpressure_and_duplicates():
    w = sq.EventWindows(10, max_events=2)
    assert w.add("a", 1, 2.0) and w.add("b", 12, 3.0)
    assert w.add("a", 1, 2.0) is False
    with pytest.raises(ValidationError):
        w.add("a", 1, 9.0)
    with pytest.raises(ResourceLimitExceeded):
        w.add("c", 13, 1.0)


def test_shot_executor_checks_provider_counts():
    from sansqrit.provider_contracts import ProviderCapability
    from sansqrit.qml_a9 import ShotExecutor
    cap = ProviderCapability("local", "1", 4, 100, 1000, ("H", "CNOT"))
    c = CircuitIR(2).h(0).cx(0, 1)
    assert ShotExecutor(cap, lambda c, shots, seed: {"00": shots}).run(c, 100) == {"00": 100}
    for bad in ({"00": 1}, {"0": 100}, {"00": -1, "11": 101}):
        with pytest.raises(ValidationError):
            ShotExecutor(cap, lambda c, shots, seed, bad=bad: bad).run(c, 100)


def test_qiskit_sampler_executor_and_conformance():
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorSampler
    from sansqrit.interop_a9 import external_conformance, qiskit_sampler_executor
    from sansqrit.provider_contracts import ProviderCapability
    c = CircuitIR(3).x(0).swap(0, 2).cp(0.3, 0, 2).p(0.2, 1)
    cap = ProviderCapability("local", "1", 4, 100, 1000, ("X", "SWAP", "CP", "Phase"))
    assert qiskit_sampler_executor(StatevectorSampler(seed=1), cap).run(c, 50) == {"100": 50}
    assert external_conformance(c, "qiskit")["status"] == "passed"


def test_cirq_conformance():
    pytest.importorskip("cirq")
    from sansqrit.interop_a9 import external_conformance
    c = CircuitIR(3).x(0).h(1).swap(0, 2).cp(0.3, 0, 2).p(0.2, 1)
    assert external_conformance(c, "cirq")["status"] == "passed"


def test_generated_qiskit_source_and_qpy():
    from sansqrit.compiler_exports import qpy_bytes, sdk_source
    c = CircuitIR(3).x(0).swap(0, 2).cp(0.3, 0, 2)
    source = sdk_source(c, "qiskit")
    compile(source, "generated", "exec")
    assert "LEGACY_CUSTOM_INSTRUCTIONS" in source  # p, cp and swap need Qiskit's extended qelib1
    pytest.importorskip("qiskit")
    import io
    from qiskit import qpy
    from qiskit.quantum_info import Operator
    ns = {}
    exec(source, ns)
    for qc in (ns["circuit"], qpy.load(io.BytesIO(qpy_bytes(c)))[0]):
        assert np.allclose(Operator(qc).data, c.unitary_matrix())


def test_one_line_run_and_workshop_notebook():
    assert sq.registry.run("optimization.maxcut", edges=[(0, 1), (1, 2), (2, 0)]).objective == 2
    path = ROOT / "examples" / "v2" / "alpha6_workshop.ipynb"
    cells = [c for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    assert len(cells) >= 4
    ns = {}
    for cell in cells:
        exec(compile("".join(cell["source"]), path.name, "exec"), ns)  # each cell holds its own assertions
