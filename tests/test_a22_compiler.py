"""Alpha 22 synthesis, native gate sets, routing and scheduling, checked against dense matrices and exact counts."""
import math

import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.quantum import CircuitIR, qft_circuit
from sansqrit.routing_a22 import (baseline_route, compare_routing, idle_noise_fidelity, interaction_layout, layout_cost, pauli_twirl, sabre_route,
                                  swap_network, timeline, undo_routing)
from sansqrit.synthesis_a22 import (NATIVE_SETS, CliffordTableau, approximate_one_qubit, clifford_equivalent, kak_decompose,
                                    lower_clifford_t, lower_to_cnot, phase_distance, prepare_state, synthesize_clifford,
                                    synthesize_isometry, synthesize_unitary, t_depth, translate_basis, two_qubit_circuit)


def haar(d, rng):
    q, r = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    return q * (np.diag(r) / abs(np.diag(r)))


def random_clifford(n, size, rng):
    c = CircuitIR(n)
    for _ in range(size):
        g = rng.choice(["H", "S", "Sdg", "X", "Y", "Z", "SX", "SXdg", "CNOT", "CZ", "CY", "SWAP"])
        two = g in {"CNOT", "CZ", "CY", "SWAP"}
        c.append(str(g), [int(q) for q in rng.choice(n, 2 if two else 1, replace=False)])
    return c


def random_circuit(n, size, rng):
    c = CircuitIR(n)
    for _ in range(size):
        a, b = (int(q) for q in rng.choice(n, 2, replace=False))
        c.u(*rng.uniform(0, 6, 3), a)
        c.append(str(rng.choice(["CNOT", "CZ", "SWAP"])), [a, b]) if rng.random() < 0.7 else c.rzz(rng.uniform(0, 6), a, b)
    return c


# ------------------------------------------------------------------ synthesis
def test_kak_random_and_known_cnot_counts():
    rng = np.random.default_rng(1)
    for _ in range(40):
        u = haar(4, rng)
        c, r = two_qubit_circuit(u)
        assert np.allclose(c.unitary_matrix(), u, atol=1e-8)
        assert r["cnots"] == c.count_ops().get("CNOT", 0) == 3
        a, b, z = r["coordinates"]
        assert math.pi / 4 + 1e-9 >= a >= b - 1e-9 and b >= abs(z) - 1e-9
    known = {"CNOT": 1, "CZ": 1, "CY": 1, "CH": 1, "ECR": 1, "MS": 1, "iSWAP": 2, "DCX": 2, "SWAP": 3}
    for name, count in known.items():
        u = CircuitIR(2).append(name, [0, 1]).unitary_matrix()
        c, r = two_qubit_circuit(u)
        assert r["cnots"] == count, name
        assert np.allclose(c.unitary_matrix(), u, atol=1e-8)
    for name in ("RXX", "RYY", "RZZ", "CP", "CRy"):
        u = CircuitIR(2).append(name, [1, 0], [0.7]).unitary_matrix()
        c, r = two_qubit_circuit(u)
        assert r["cnots"] == 2 and np.allclose(c.unitary_matrix(), u, atol=1e-8)
    u = np.kron(haar(2, rng), haar(2, rng))
    c, r = two_qubit_circuit(u)
    assert r["cnots"] == 0 and np.allclose(c.unitary_matrix(), u, atol=1e-8)
    with pytest.raises(ValidationError):
        kak_decompose(np.ones((4, 4)))


@pytest.mark.parametrize("n,count,bound", [(1, 0, 0), (2, 3, 3), (3, 24, 24), (4, 120, 120)])
def test_recursive_unitary_synthesis(n, count, bound):
    rng = np.random.default_rng(n)
    for _ in range(4):
        u = haar(1 << n, rng)
        c, r = synthesize_unitary(u)
        assert np.allclose(c.unitary_matrix(), u, atol=1e-7)
        assert {i.name for i in c} <= {"CNOT", "U3", "Ry", "Rz", "Rx"}
        assert r["cnots"] <= r["cnot_bound"] == bound and r["cnots"] == count
    qft = qft_circuit(3).unitary_matrix()
    assert np.allclose(synthesize_unitary(qft)[0].unitary_matrix(), qft, atol=1e-7)


def test_unitary_synthesis_limits():
    with pytest.raises(ResourceLimitExceeded):
        synthesize_unitary(np.eye(128))
    with pytest.raises(ValidationError):
        synthesize_unitary(np.eye(3))


def test_zyz_angles_near_diagonal_precision():
    from sansqrit.synthesis_a22 import zyz_angles
    theta = 2 * np.arcsin(1.5e-12)
    u = CircuitIR(1).append("U3", [0], [theta, 0.7, -1.3]).unitary_matrix() * np.exp(0.4j)
    th, ph, lm, ps = zyz_angles(u)
    rebuilt = CircuitIR(1).append("U3", [0], [th, ph, lm]).unitary_matrix() * np.exp(1j * ps)
    assert np.linalg.norm(rebuilt - u, 2) < 1e-11


def test_approximate_synthesis_meets_budget_and_falls_back():
    rng = np.random.default_rng(3)
    weak = CircuitIR(2).rxx(0.6, 0, 1).rzz(0.02, 0, 1).ryy(0.3, 0, 1).unitary_matrix()
    c, r = two_qubit_circuit(weak, max_error=0.05)
    assert r["cnots"] == 2 < r["exact_cnots"] and r["approximate"]
    assert r["error"] == pytest.approx(phase_distance(c.unitary_matrix(), weak)) and 0 < r["error"] <= 0.05
    c, r = two_qubit_circuit(weak, max_error=1e-4)
    assert r["cnots"] == 3 and not r["approximate"] and r["error"] < 1e-7
    near = CircuitIR(2).rzz(0.01, 0, 1).unitary_matrix()
    assert two_qubit_circuit(near, max_error=0.02)[1]["cnots"] == 0
    for _ in range(20):  # phase_distance against a direct minimisation over phase
        u, v = haar(4, rng), haar(4, rng)
        grid = min(np.linalg.norm(u - np.exp(1j * t) * v, 2) for t in np.linspace(0, 2 * math.pi, 721))
        assert abs(grid - phase_distance(u, v)) < 0.01


def test_state_preparation_and_isometry():
    rng = np.random.default_rng(4)
    for n in (1, 2, 3, 5, 7):
        v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
        v /= np.linalg.norm(v)
        c, r = prepare_state(v)
        assert np.allclose(c.statevector(), v, atol=1e-9) and r["cnots"] <= 2 ** (n + 1)
    sparse = np.zeros(16); sparse[[3, 12]] = 0.6, -0.8
    assert np.allclose(prepare_state(sparse)[0].statevector(), sparse, atol=1e-10)
    v = haar(8, rng)[:, :2]
    c, r = synthesize_isometry(v)
    assert np.allclose(c.unitary_matrix()[:, :2], v, atol=1e-7) and r["error"] < 1e-7
    with pytest.raises(ResourceLimitExceeded):
        prepare_state(np.eye(1 << 13)[0])
    with pytest.raises(ValidationError):
        prepare_state([1, 1])
    with pytest.raises(ValidationError):
        synthesize_isometry(np.ones((4, 2)))


def test_clifford_synthesis_and_tableau_checker():
    rng = np.random.default_rng(5)
    for n in (1, 2, 3, 4):
        for _ in range(8):
            c = random_clifford(n, 25, rng) if n > 1 else CircuitIR(1).h(0).s(0).sx(0).y(0)
            out, r = synthesize_clifford(c)
            assert phase_distance(out.unitary_matrix(), c.unitary_matrix()) < 1e-7
            assert r["gates"] == len(out)
    # Tableau verdict agrees with dense matrices, for equal and unequal pairs.
    for _ in range(30):
        a = random_clifford(3, 12, rng)
        b = a.copy().x(0) if rng.random() < 0.5 else synthesize_clifford(a)[0]
        assert clifford_equivalent(a, b) == (phase_distance(a.unitary_matrix(), b.unitary_matrix()) < 1e-7)
    with pytest.raises(FeatureNotAvailableError):
        CliffordTableau.from_circuit(CircuitIR(1).t(0))


def test_large_clifford_check_needs_no_statevector():
    rng = np.random.default_rng(6)
    c = random_clifford(120, 3000, rng)
    out, r = synthesize_clifford(c)
    assert clifford_equivalent(c, out) and not clifford_equivalent(c, out.copy().z(77))


def test_clifford_t_words_and_circuits():
    rng = np.random.default_rng(7)
    gates = {"H": np.array([[1, 1], [1, -1]]) / 2 ** 0.5, "S": np.diag([1, 1j]), "T": np.diag([1, np.exp(0.25j * math.pi)])}
    counts = {}
    for eps in (0.1, 0.02):
        for _ in range(6):
            u = haar(2, rng)
            word, error = approximate_one_qubit(u, eps)
            m = np.eye(2)
            for g in word:
                m = m @ gates[g]
            assert phase_distance(m, u) == pytest.approx(error, abs=1e-9) and error <= eps
            counts.setdefault(eps, []).append(word.count("T"))
    assert np.mean(counts[0.02]) > np.mean(counts[0.1])
    with pytest.raises(ResourceLimitExceeded):
        approximate_one_qubit(np.eye(2), 1e-6)
    c = CircuitIR(3).h(0).rz(0.3, 0).cx(0, 1).ry(1.1, 1).ccx(0, 1, 2).cp(0.7, 1, 2)
    out, r = lower_clifford_t(c, epsilon=0.1)
    assert {i.name for i in out} <= {"H", "S", "Sdg", "T", "Tdg", "X", "Z", "CNOT"}
    error = phase_distance(out.unitary_matrix(), c.unitary_matrix())
    assert error <= r["error_bound"] + 1e-9 <= 0.1 + 1e-9
    assert r["t_depth"] == t_depth(out) <= r["t_count"] == sum(i.name in {"T", "Tdg"} for i in out)
    exact, r = lower_clifford_t(CircuitIR(3).ccx(0, 1, 2).cswap(0, 1, 2), epsilon=0.01)
    assert r["error_bound"] == 0 and r["t_count"] == 14
    assert phase_distance(exact.unitary_matrix(), CircuitIR(3).ccx(0, 1, 2).cswap(0, 1, 2).unitary_matrix()) < 1e-8


@pytest.mark.parametrize("native", sorted(NATIVE_SETS))
def test_native_translation(native):
    rng = np.random.default_rng(8)
    c = random_circuit(3, 6, rng).ccx(0, 1, 2).cp(0.4, 0, 2)
    c.global_phase = 0.3
    out, r = translate_basis(c, native)
    single, two, params = NATIVE_SETS[native]
    assert {i.name for i in out} <= single | {two}
    assert all(i.params == params for i in out if i.name == two)
    assert np.allclose(out.unitary_matrix(), c.unitary_matrix(), atol=1e-7)
    line = CircuitIR(3).cx(1, 0).cx(1, 2)
    out, _ = translate_basis(line, native, directed_edges=[(0, 1), (1, 2)])
    assert {i.qubits for i in out if len(i.qubits) == 2} == {(0, 1), (1, 2)}
    assert np.allclose(out.unitary_matrix(), line.unitary_matrix(), atol=1e-7)
    with pytest.raises(ValidationError):
        translate_basis(CircuitIR(3).cx(0, 2), native, directed_edges=[(0, 1), (1, 2)])


def test_ion_convention_fixture():
    # RXX(t) = exp(-i t XX/2): the matrix fixed by the Molmer-Sorensen convention at t = pi/2.
    s = 1 / math.sqrt(2)
    expected = s * np.array([[1, 0, 0, -1j], [0, 1, -1j, 0], [0, -1j, 1, 0], [-1j, 0, 0, 1]])
    assert np.allclose(CircuitIR(2).rxx(math.pi / 2, 0, 1).unitary_matrix(), expected)


def test_translation_keeps_feed_forward():
    from sansqrit.compiler_a7 import equivalent_instrument
    c = CircuitIR(2, 1).h(0).measure(0, 0).append("H", [1], condition=(0, 1)).append("CNOT", [1, 0], condition=(0, 0)).rz(0.3, 1)
    for native in NATIVE_SETS:
        assert equivalent_instrument(c, translate_basis(c, native)[0])
    assert equivalent_instrument(c, lower_to_cnot(c))


def test_ecr_is_the_standard_entangling_gate_everywhere():
    # (IX - XY)/sqrt(2) in Qiskit's little-endian order. Releases up to 2.0.0a21 used a matrix that never entangled.
    x, y = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])
    want = (np.kron(np.eye(2), x) - np.kron(x, y)) / 2 ** 0.5
    assert np.allclose(CircuitIR(2).append("ECR", [0, 1]).unitary_matrix(), want)
    assert two_qubit_circuit(want)[1]["cnots"] == 1


def test_legacy_and_v2_two_qubit_matrices_agree():
    from sansqrit.gates import matrix_4x4
    from sansqrit.lookup import _load_packaged_two_matrices
    from sansqrit.quantum.circuit_ir import INSTRUCTION_SET
    from sansqrit.quantum.matrices import gate_matrix
    for name, (qubits, params) in INSTRUCTION_SET.items():
        if qubits != 2:
            continue
        values = (0.3, 0.5, 0.7)[:params]
        want = np.array(gate_matrix(name, values, 2))
        if name != "CU":
            assert np.allclose(np.array(matrix_4x4(name, values)), want), name
        if not params:
            assert np.allclose(np.array(_load_packaged_two_matrices()[name]), want), name


# ------------------------------------------------------------------ routing
GRID = [(r * 3 + k, r * 3 + k + 1) for r in range(3) for k in range(2)] + [(k, k + 3) for k in range(6)]
LINE = [(k, k + 1) for k in range(5)]


@pytest.mark.parametrize("edges,width", [(LINE, 6), (GRID, 9), ([(0, 1), (0, 2), (0, 3), (3, 4), (4, 5)], 6)])
def test_sabre_is_exact_and_beats_the_baseline(edges, width):
    rng = np.random.default_rng(9)
    links = {tuple(sorted(e)) for e in edges}
    ours = base = 0
    for k in range(4):
        c = random_circuit(6, 20, rng)
        r = sabre_route(c, edges, seed=k)
        b = baseline_route(c, edges)
        for routed in (r, b):
            assert all(tuple(sorted(i.qubits)) in links for i in routed.circuit if len(i.qubits) == 2)
            flat = undo_routing(c, routed)
            probe = CircuitIR(width)
            for q in range(6):
                probe.u(0.3 + q, 0.7 * q, 0.2, q)
            want = CircuitIR(width).compose(probe).compose(c, range(6)).statevector()
            assert np.allclose(probe.copy().compose(flat).statevector(), want, atol=1e-8)
        ours += r.swaps; base += b.swaps
        assert r.report["swaps"] == r.swaps and r.report["depth"] == r.circuit.depth()
    assert ours < base


def test_routing_comparison_lists_regressions():
    rng = np.random.default_rng(13)
    circuits = [random_circuit(6, 15, rng) for _ in range(6)]
    r = compare_routing(circuits, GRID, seeds=(0, 1), trials=1, passes=1)
    assert len(r["rows"]) == 12 and r["total_swaps"] < r["baseline_total_swaps"]
    for row in r["rows"]:
        worse = row["swaps"] > row["baseline_swaps"] or row["depth"] > row["baseline_depth"]
        assert (row in r["regressions"]) == worse
    # The layout search is not guaranteed to win; a circuit that already fits must cost nothing.
    line = CircuitIR(6)
    for q in range(5):
        line.cx(q, q + 1)
    assert compare_routing([line], LINE)["regressions"] == [] and compare_routing([line], LINE)["total_swaps"] == 0


def test_placement_lowers_distance_cost():
    rng = np.random.default_rng(10)
    from sansqrit.routing_a22 import _device
    _, cost, _ = _device(9, GRID, None)
    c = CircuitIR(6)
    for a, b in [(0, 5), (5, 2), (2, 4), (4, 1), (1, 3)] * 3:
        c.cx(a, b)
    placed = interaction_layout(c, cost, rng)
    assert len(set(placed)) == 6
    assert layout_cost(c, placed, GRID) < layout_cost(c, range(6), GRID)
    assert layout_cost(c, placed, GRID) >= 15


def test_calibration_prefers_good_links():
    ring = [(k, (k + 1) % 6) for k in range(6)]
    errors = {e: 0.001 for e in ring}
    errors[(0, 1)] = 0.2
    c = CircuitIR(3)
    for _ in range(5):
        c.cx(0, 1).cx(1, 2)
    good = sabre_route(c, ring, errors=errors, seed=1)
    assert not any(set(i.qubits) == {0, 1} for i in good.circuit if len(i.qubits) == 2)
    blind = sabre_route(c, ring, layout=[0, 1, 2])
    lost = math.prod(1 - errors.get(tuple(i.qubits), errors.get(tuple(i.qubits)[::-1])) for i in blind.circuit if len(i.qubits) == 2)
    assert good.report["estimated_success"] > 0.98 > lost
    assert blind.report["calibration"] == "none supplied"
    del errors[(2, 3)]
    assert sabre_route(c, ring, errors=errors).report["links_without_calibration"] == [(2, 3)]


def test_dynamic_routing_keeps_the_measurement_map():
    from sansqrit.compiler_a7 import equivalent_instrument
    c = CircuitIR(4, 2).h(0).cx(0, 3).cx(0, 1).cx(0, 2).cx(1, 3).measure(0, 0).append("CNOT", [3, 1], condition=(0, 1)).x(2, condition=(0, 0)).cx(1, 2).measure(2, 1)
    r = sabre_route(c, [(0, 1), (1, 2), (2, 3)], seed=2)
    assert r.swaps and equivalent_instrument(c, undo_routing(c, r))


def test_routing_refusals():
    with pytest.raises(FeatureNotAvailableError):
        sabre_route(CircuitIR(3).ccx(0, 1, 2), LINE)
    with pytest.raises(ValidationError):
        sabre_route(CircuitIR(4).cx(0, 3), [(0, 1), (2, 3)])


def test_swap_networks_are_parallel_and_correct():
    rng = np.random.default_rng(11)
    tree = [(0, 1), (0, 2), (0, 3), (3, 4), (4, 5), (4, 6), (6, 7), (7, 8)]
    for edges, n in (([(k, k + 1) for k in range(8)], 9), (GRID, 9), (tree, 9)):
        links = {tuple(sorted(e)) for e in edges}
        for _ in range(10):
            p = [int(x) for x in rng.permutation(n)]
            net = swap_network(p, edges, swap_seconds=3e-7)
            state = list(range(n))
            for layer in net["layers"]:
                wires = [w for e in layer for w in e]
                assert len(wires) == len(set(wires)) and set(layer) <= links
                for a, b in layer:
                    state[a], state[b] = state[b], state[a]
            assert all(state[p[i]] == i for i in range(n))
            assert net["seconds_estimate"] == pytest.approx(net["depth"] * 3e-7)
        if edges[0] == (0, 1) and len(edges) == 8 and edges != tree:
            assert net["depth"] <= n


# ------------------------------------------------------------------ schedules
DURATIONS = {"H": 1.0, "X": 1.0, "CNOT": 4.0, "Rz": 0.0, "Ry": 1.0}


def test_timeline_accounts_for_all_time():
    c = CircuitIR(3).h(0).cx(0, 1).cx(1, 2).h(2).cx(0, 1)
    t = timeline(c, DURATIONS)
    assert t["duration"] == 1 + 4 + 4 + 4
    for q in range(3):
        spans = sorted((s.start, s.start + s.duration) for s in t["segments"] if q in s.qubits)
        assert spans[-1][1] == t["duration"]
        assert all(abs(a[1] - b[0]) < 1e-12 for a, b in zip(spans, spans[1:]))  # no gap, no overlap
    with pytest.raises(ValidationError):
        timeline(CircuitIR(1).t(0), DURATIONS)


def test_decoupling_is_exact_without_noise_and_helps_with_it():
    c = CircuitIR(3).h(0).cx(0, 2).cx(0, 1).cx(0, 1).cx(0, 1).cx(0, 2).h(0)  # wire 2 waits while entangled
    result = {}
    for mode in (None, "XX", "XY4"):
        t = timeline(c, DURATIONS, decouple=mode)
        assert t["duration"] == timeline(c, DURATIONS)["duration"]
        assert idle_noise_fidelity(c, t, detuning=0, samples=1)["fidelity"] == pytest.approx(1)
        result[mode] = idle_noise_fidelity(c, t, detuning=0.2, samples=150, seed=1)["fidelity"]
    assert result[None] < 0.9 and result["XX"] > 0.999999 and result["XY4"] > 0.999999


def test_twirling_preserves_the_circuit_and_removes_coherence():
    rng = np.random.default_rng(12)
    c = random_circuit(3, 6, rng)
    for s in range(6):
        assert phase_distance(pauli_twirl(c, seed=s).unitary_matrix(), c.unitary_matrix()) < 1e-7
    # A coherent ZZ over-rotation on each CNOT becomes a Pauli channel: off-diagonal transfer entries vanish.
    paulis = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    basis = np.array([(np.kron(a, b) / 2).reshape(-1) for a in paulis for b in paulis]).T
    cnot, error = CircuitIR(2).cx(0, 1).unitary_matrix(), CircuitIR(2).rzz(0.4, 0, 1).rx(0.3, 0).unitary_matrix()

    def transfer(circuits):
        total = np.zeros((16, 16))
        for t in circuits:
            u = np.eye(4)
            for i in t:
                g = CircuitIR(2).append(i.name, i.qubits).unitary_matrix()
                u = (error @ g if i.name == "CNOT" else g) @ u
            u = cnot.conj().T @ u
            total += (basis.conj().T @ np.kron(u, u.conj()) @ basis).real
        return total / len(circuits)
    off = lambda m: np.abs(m - np.diag(np.diag(m))).max()
    plain = transfer([CircuitIR(2).cx(0, 1)])
    twirled = transfer([pauli_twirl(CircuitIR(2).cx(0, 1), seed=s) for s in range(1500)])
    assert off(plain) > 0.25 and off(twirled) < 0.05


# ------------------------------------------------------------------ generated files in the real SDKs
def run_script(source, tail):
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-I", "-c", source + tail], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-1500:]
    import json
    return np.array([complex(*x) for x in json.loads(r.stdout.strip().splitlines()[-1])])


def exportable():
    c = CircuitIR(3).h(0).cx(0, 2).rx(0.3, 1).ry(0.8, 2).rz(1.1, 0).cz(1, 2).s(1).t(2).ccx(0, 1, 2)
    return c.sx(1).cx(2, 1).u(0.4, 0.2, -0.7, 0)


def test_generated_qiskit_script_runs_on_its_own():
    pytest.importorskip("qiskit")
    from sansqrit.compiler_exports import sdk_source
    c = exportable()
    v = run_script(sdk_source(c, "qiskit"), """
import json
from qiskit.quantum_info import Statevector
print(json.dumps([[complex(x).real, complex(x).imag] for x in Statevector(circuit).data]))
""")
    assert abs(np.vdot(v, c.statevector())) == pytest.approx(1, abs=1e-9)


def test_the_cirq_extra_covers_what_the_script_needs():
    """Up to 2.0.0a22 neither the extra nor the script named ``ply``, which Cirq's QASM reader imports."""
    import re
    from pathlib import Path
    from sansqrit.compiler_exports import sdk_source
    project = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    for extra in ("cirq", "interop", "all"):
        [line] = re.findall(rf"^{extra} = (.*)$", project, re.M)
        assert "cirq-core" in line and '"ply' in line
    assert "pip install cirq-core ply" in sdk_source(exportable(), "cirq").splitlines()[0]


def test_generated_cirq_script_runs_on_its_own():
    pytest.importorskip("cirq")
    from sansqrit.compiler_exports import sdk_source
    c = exportable()
    v = run_script(sdk_source(c, "cirq"), """
import json
import cirq
wires = [cirq.NamedQubit(f"q_{k}") for k in (2, 1, 0)]
state = cirq.Simulator(dtype=complex).simulate(circuit, qubit_order=wires).final_state_vector
print(json.dumps([[complex(x).real, complex(x).imag] for x in state]))
""")
    assert abs(np.vdot(v, c.statevector())) == pytest.approx(1, abs=1e-9)


def test_qpy_round_trip_and_version_errors():
    pytest.importorskip("qiskit")
    from qiskit.qpy import common
    from sansqrit.compiler_exports import load_qpy, qpy_bytes
    c = exportable()
    for version in (None, common.QPY_VERSION, common.QPY_COMPATIBILITY_VERSION):
        data = qpy_bytes(c, version)
        assert version is None or data[6] == version
        (back,) = load_qpy(data)
        assert np.allclose(back.unitary_matrix(), c.unitary_matrix(), atol=1e-9)
    with pytest.raises(FeatureNotAvailableError, match="QPY version 200"):
        load_qpy(data[:6] + bytes([200]) + data[7:])
    with pytest.raises(ValidationError, match="writes QPY versions"):
        qpy_bytes(c, common.QPY_VERSION + 1)
    for bad in (b"", b"PK34 not a circuit", data[:40]):
        with pytest.raises(ValidationError):
            load_qpy(bad)
