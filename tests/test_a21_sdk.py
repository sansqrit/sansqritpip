"""Alpha 21 checks against the real SDKs. Each test skips only when its SDK is not installed."""
import math

import numpy as np
import pytest

from sansqrit.circuit import Circuit
from sansqrit.errors import FeatureNotAvailableError, SansqritError
from sansqrit.noise_a11 import NoiseModel, exact_noisy
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum.parameters import Parameter, cos, sin

ANGLES = (0.37, -1.21, 2.05)
GATES = sorted(INSTRUCTION_SET)


def one_gate(name):
    """The gate on scrambled wires of a 4-qubit register."""
    width, k = INSTRUCTION_SET[name]
    width = width or 4
    return CircuitIR(4).append(name, [2, 0, 3, 1][:width], ANGLES[:k])


def mixed(n=4, seed=3, gates=24):
    rng = np.random.default_rng(seed)
    c = CircuitIR(n)
    for _ in range(gates):
        name = GATES[int(rng.integers(len(GATES)))]
        width, k = INSTRUCTION_SET[name]
        c.append(name, [int(q) for q in rng.permutation(n)[:width or 3]], [float(x) for x in rng.uniform(-3, 3, k)])
    return c


def symbolic():
    a, b = Parameter("a"), Parameter("b")
    return CircuitIR(3).rx(2 * a + 0.3, 0).ry(sin(b), 1).cx(0, 2).append("U3", [1], [a * b, b / 2, a - 1]).append("CU", [2, 1], [a, b, a + b]) \
        .rzz(cos(a), 0, 1).append("RZX", [1, 2], [b]).append("U2", [0], [a, b]).crz(a ** 2, 2, 0)


VALUES = {"a": 0.71, "b": -0.42}


def same_up_to_phase(u, v, tol=1e-7):
    return abs(abs(np.vdot(u, v)) - np.linalg.norm(u) * np.linalg.norm(v)) < tol


def feed_forward():
    """Teleport cos|0>+sin|1>; output bit 2 is one with probability sin(0.6)^2."""
    c = CircuitIR(3, 3).ry(1.2, 0).h(1).cx(1, 2).cx(0, 1).h(0).measure([0, 1], [0, 1])
    return c.append("X", [2], condition=(1, 1)).append("Z", [2], condition=(0, 1)).measure(2, 2)


def marginal(counts, bit):
    return sum(v for k, v in counts.items() if k[::-1][bit] == "1") / sum(counts.values())


def close(rate, p, shots):
    return abs(rate - p) < 5 * math.sqrt(p * (1 - p) / shots) + 1e-9


NOISE = NoiseModel(calibration_id="test", readout={0: [[0.95, 0.1], [0.05, 0.9]]}, gate_channels={
    "H": [math.sqrt(0.9) * np.eye(2), math.sqrt(0.1) * np.diag([1, -1])],
    # Asymmetric: only the control wire is damped, so a wire-order mistake changes the state.
    "CNOT": [np.kron(np.diag([1, math.sqrt(0.7)]), np.eye(2)), np.kron([[0, math.sqrt(0.3)], [0, 0]], np.eye(2))]})


def noisy_circuit():
    return CircuitIR(3).h(0).ry(0.8, 1).cx(0, 2).cx(2, 1).h(1)


# ------------------------------------------------------------------ Qiskit
@pytest.mark.parametrize("name", GATES)
def test_qiskit_every_gate_is_exact(name):
    qi = pytest.importorskip("qiskit.quantum_info")
    from sansqrit.interop import from_qiskit, to_qiskit
    c = one_gate(name)
    qc = to_qiskit(c)
    assert np.allclose(qi.Operator(qc).data, c.unitary_matrix(), atol=1e-9)
    assert np.allclose(from_qiskit(qc).unitary_matrix(), c.unitary_matrix(), atol=1e-9)


def test_qiskit_symbolic_phase_dynamic_and_refusals():
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    from sansqrit.interop import from_qiskit, to_qiskit
    c = symbolic()
    c.global_phase = 0.4
    qc = to_qiskit(c)
    bound = qc.assign_parameters({p: VALUES[p.name] for p in qc.parameters})
    assert np.allclose(Operator(bound).data, c.bind(VALUES).unitary_matrix(), atol=1e-9)
    back = from_qiskit(to_qiskit(feed_forward()))
    flat = lambda c: [x for i in c for x in ([("measure", q, b) for q, b in zip(i.qubits, i.clbits)] if i.name == "measure" else [(i.name, i.qubits, i.condition)])]
    assert flat(back) == flat(feed_forward())
    loop = QuantumCircuit(1)
    with loop.for_loop(range(2)):
        loop.x(0)
    delay = QuantumCircuit(1)
    delay.delay(10, 0)
    for bad in (loop, delay):
        with pytest.raises(FeatureNotAvailableError):
            from_qiskit(bad)
    zero_control = QuantumCircuit(2)
    zero_control.cx(0, 1, ctrl_state=0)
    assert np.allclose(from_qiskit(zero_control).unitary_matrix(), Operator(zero_control).data)


def test_qpy_and_generated_source_load():
    pytest.importorskip("qiskit")
    import io
    from qiskit import qpy
    from qiskit.quantum_info import Operator
    from sansqrit.compiler import export_circuit
    c = CircuitIR(3).h(0).swap(0, 2).cp(0.3, 2, 1).p(0.2, 0)
    ns = {}
    exec(export_circuit(c, "qiskit-py"), ns)
    for qc in (qpy.load(io.BytesIO(export_circuit(c, "qpy")))[0], ns["circuit"], export_circuit(c, "qiskit")):
        assert np.allclose(Operator(qc).data, c.unitary_matrix())


def test_aer_matches_reference_and_reports_instructions():
    pytest.importorskip("qiskit_aer")
    from sansqrit.sdk_a21 import aer_density, run_aer
    c = mixed()
    psi = c.statevector()
    assert np.allclose(aer_density(c), np.outer(psi, psi.conj()), atol=1e-8)
    r = run_aer(feed_forward(), shots=20000, seed=5)
    assert close(marginal(r["counts"], 2), math.sin(0.6) ** 2, 20000)
    assert r["counts"] == run_aer(feed_forward(), shots=20000, seed=5)["counts"]
    r = run_aer(CircuitIR(2).x(0).append("DCX", [0, 1]), shots=10)
    ref = CircuitIR(2).x(0).append("DCX", [0, 1]).probabilities()
    assert {k: v / 10 for k, v in r["counts"].items()} == pytest.approx(ref)
    assert "dcx" in r["instructions"]["decomposed"] and "x" in r["instructions"]["native"]
    with pytest.raises(SansqritError):
        run_aer(symbolic())
    with pytest.raises(FeatureNotAvailableError):
        run_aer(CircuitIR(1).t(0), method="stabilizer")


def test_aer_noise_matches_exact_density():
    pytest.importorskip("qiskit_aer")
    from sansqrit.sdk_a21 import aer_density, run_aer
    c = noisy_circuit()
    ours = exact_noisy(c, NOISE)
    assert np.allclose(aer_density(c, NOISE), ours["density"], atol=1e-8)
    counts = run_aer(c, model=NOISE, shots=40000, seed=1)["counts"]
    for k, p in ours["probabilities"].items():
        assert close(counts.get(k, 0) / 40000, p, 40000)


@pytest.mark.parametrize("name", GATES)
def test_reference_parser_accepts_our_qasm(name):
    pytest.importorskip("qiskit")
    pytest.importorskip("qiskit_qasm3_import")
    import qiskit.qasm2
    import qiskit.qasm3
    from qiskit.quantum_info import Operator
    # Qiskit's own qelib1.inc defines p, cp, swap and others that the 2017 paper's file lacks.
    load2 = lambda text: qiskit.qasm2.loads(text, custom_instructions=qiskit.qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    c = one_gate(name)
    exported = 0
    for text, load in ((c.to_qasm3, qiskit.qasm3.loads), (c.to_qasm2, load2)):
        try:
            text = text()
        except SansqritError as exc:
            assert exc.code in {"SQ-231", "SQ-232"}
            continue
        exported += 1
        assert same_up_to_phase(Operator(load(text)).data, c.unitary_matrix())
        assert same_up_to_phase(CircuitIR.from_qasm(text).unitary_matrix(), c.unitary_matrix())
    assert exported or name in {"iSWAP", "SqrtSWAP", "fSWAP", "ECR"}


def test_qasm3_conditional_and_symbolic_with_reference_parser():
    pytest.importorskip("qiskit_qasm3_import")
    import qiskit.qasm3
    from qiskit.quantum_info import Operator
    from sansqrit.interop import from_qiskit
    c = feed_forward()
    c.append("RZZ", [0, 2], [0.4], condition=(1, 0))
    for back in (from_qiskit(qiskit.qasm3.loads(c.to_qasm3())), CircuitIR.from_qasm(c.to_qasm3())):
        r = back.copy()
        from sansqrit.quantum.simulator import run_counts
        assert close(marginal(run_counts(r, 4000, seed=2), 2), math.sin(0.6) ** 2, 4000)
        assert sum(i.condition == (1, 0) for i in back) == 3
    a, b = Parameter("a"), Parameter("b")
    s = CircuitIR(2).rx(2 * a + b, 0).append("RXX", [0, 1], [a * b])
    qc = qiskit.qasm3.loads(s.to_qasm3())
    got = Operator(qc.assign_parameters({p: VALUES[p.name] for p in qc.parameters})).data
    assert same_up_to_phase(got, s.bind(VALUES).unitary_matrix())
    s.ry(sin(a), 1)  # valid OpenQASM 3, but the reference importer does not implement function calls
    assert same_up_to_phase(CircuitIR.from_qasm(s.to_qasm3()).bind(VALUES).unitary_matrix(), s.bind(VALUES).unitary_matrix())


def test_qiskit_primitives_variational_example():
    pytest.importorskip("qiskit")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import Parameter as QP
    from qiskit.primitives import StatevectorEstimator
    from qiskit.quantum_info import SparsePauliOp
    from scipy.optimize import minimize
    from sansqrit.qiskit_primitives_a21 import SansqritEstimator, SansqritSampler
    h = SparsePauliOp.from_list([("II", -1.0523), ("IZ", 0.3979), ("ZI", -0.3979), ("ZZ", -0.0112), ("XX", 0.1809)])
    t = [QP(f"t{k}") for k in range(4)]
    qc = QuantumCircuit(2)
    qc.ry(t[0], 0); qc.ry(t[1], 1); qc.cx(0, 1); qc.ry(t[2], 0); qc.ry(t[3], 1)
    est = SansqritEstimator()
    fit = minimize(lambda x: float(est.run([(qc, h, x)]).result()[0].data.evs), [0.1, 0.2, 0.3, 0.4], method="BFGS")
    ground = np.linalg.eigvalsh(h.to_matrix())[0]
    assert fit.fun == pytest.approx(ground, abs=1e-5)
    grid = np.random.default_rng(0).uniform(-3, 3, (3, 4))
    obs = [["ZI"], ["IX"]]
    assert np.allclose(est.run([(qc, obs, grid)]).result()[0].data.evs, StatevectorEstimator().run([(qc, obs, grid)]).result()[0].data.evs)
    d = SansqritEstimator(seed=4).run([(qc, h, fit.x)], precision=0.02).result()[0].data
    assert 0 < float(d.stds) < 0.05 and abs(float(d.evs) - ground) < 5 * float(d.stds) + 1e-3
    q, a, b = QuantumRegister(3), ClassicalRegister(2, "a"), ClassicalRegister(1, "b")
    m = QuantumCircuit(q, a, b)
    m.ry(t[0], 0); m.cx(0, 2); m.x(1); m.measure([0, 1], a); m.measure(2, b)
    data = SansqritSampler(seed=7).run([(m, [[1.0], [2.0]])], shots=4000).result()[0].data
    assert data.a.shape == (2,) and data.a.num_shots == 4000
    for k, x in enumerate((1.0, 2.0)):
        pairs = list(zip(data.a[k].get_bitstrings(), data.b[k].get_bitstrings()))
        assert {p for p in pairs} == {("10", "0"), ("11", "1")}  # registers stay correlated
        assert close(sum(v == "1" for _, v in pairs) / 4000, math.sin(x / 2) ** 2, 4000)


# ------------------------------------------------------------------ Cirq and qsim
@pytest.mark.parametrize("name", GATES)
def test_cirq_every_gate_is_exact(name):
    cirq = pytest.importorskip("cirq")
    from sansqrit.interop import to_cirq
    c = one_gate(name)
    order = cirq.LineQubit.range(4)[::-1]
    u = to_cirq(c).unitary(qubit_order=order, qubits_that_should_be_present=order, dtype=np.complex128)
    assert np.allclose(u, c.unitary_matrix(), atol=1e-7)


@pytest.mark.parametrize("simulator", ["cirq", "qsim"])
def test_cirq_sweep_feed_forward_and_trajectories(simulator):
    pytest.importorskip("cirq")
    if simulator == "qsim":
        pytest.importorskip("qsimcirq")
    from sansqrit.sdk_a21 import cirq_sweep, run_cirq
    c = symbolic()
    rows = [{"a": x, "b": x / 2 - 1} for x in np.linspace(-1, 1, 5)]
    for row, got in zip(rows, cirq_sweep(c, rows, simulator=simulator)):
        ref = c.bind(row).probabilities()
        assert all(abs(ref.get(k, 0) - got.get(k, 0)) < 2e-5 for k in set(ref) | set(got))
    with pytest.raises(SansqritError):
        cirq_sweep(c, [{"a": 1.0}])
    ours = exact_noisy(noisy_circuit(), NoiseModel(calibration_id="gates", gate_channels=NOISE.channels))["probabilities"]
    counts = run_cirq(noisy_circuit(), model=NoiseModel(calibration_id="gates", gate_channels=NOISE.channels), shots=6000, seed=3,
                      simulator=simulator)["counts"]
    for k, p in ours.items():
        assert close(counts.get(k, 0) / 6000, p, 6000)


def test_cirq_dynamic_noise_density_and_verifier():
    pytest.importorskip("cirq")
    from sansqrit.sdk_a21 import cirq_density, run_cirq
    from sansqrit.verification import verify_with_cirq
    assert close(marginal(run_cirq(feed_forward(), shots=4000, seed=1)["counts"], 2), math.sin(0.6) ** 2, 4000)
    zero = CircuitIR(2, 2).x(0).measure(0, 0).append("X", [1], condition=(0, 0)).append("X", [1], condition=(1, 0)).measure(1, 1)
    assert run_cirq(zero, shots=20)["counts"] == {"11": 20}
    assert np.allclose(cirq_density(noisy_circuit(), NOISE), exact_noisy(noisy_circuit(), NOISE)["density"], atol=1e-6)
    ours = exact_noisy(noisy_circuit(), NOISE)["probabilities"]
    counts = run_cirq(noisy_circuit(), model=NOISE, shots=8000, seed=2, simulator="density")["counts"]
    assert all(close(counts.get(k, 0) / 8000, p, 8000) for k, p in ours.items())
    # Qubit order: 0.3.6 to 2.0.0a20 compared reversed bitstrings and failed here.
    r = verify_with_cirq(Circuit(3).X(0).Ry(1, 0.7).CNOT(1, 2).Tdg(0), atol=1e-6)
    assert r.passed, r


# ------------------------------------------------------------------ PennyLane
@pytest.mark.parametrize("name", GATES)
def test_pennylane_every_gate_is_exact(name):
    qml = pytest.importorskip("pennylane")
    from sansqrit.interop import apply_to_pennylane
    c = one_gate(name)
    f = apply_to_pennylane(c)
    assert np.allclose(qml.matrix(f, wire_order=[3, 2, 1, 0])(), c.unitary_matrix(), atol=1e-8)


OBS = PauliSum.from_dict({"XIZ": 0.7, "IYY": -0.4, "ZII": 1.1})


@pytest.mark.parametrize("device", ["default.qubit", "sansqrit.statevector"])
def test_pennylane_expectation_and_gradient(device):
    qml = pytest.importorskip("pennylane")
    from pennylane import numpy as pnp
    from sansqrit.interop import to_pennylane_qnode
    from sansqrit.pennylane_a21 import SansqritDevice
    from sansqrit.quantum.primitives import expectation
    c = symbolic()
    dev = SansqritDevice(wires=3) if device.startswith("sansqrit") else qml.device(device, wires=3)
    node = to_pennylane_qnode(c, OBS, device=dev, diff_method="parameter-shift")
    x = [VALUES[p.name] for p in c.parameters]
    assert float(node(*x)) == pytest.approx(expectation(c, OBS, x), abs=1e-8)
    grad = qml.grad(node)(*[pnp.array(v, requires_grad=True) for v in x])
    e = 1e-5
    ref = [(expectation(c, OBS, [v + e * (j == k) for j, v in enumerate(x)]) - expectation(c, OBS, [v - e * (j == k) for j, v in enumerate(x)])) / (2 * e)
           for k in range(2)]
    assert np.allclose([float(g) for g in grad], ref, atol=1e-6)


def test_pennylane_device_measurements_shots_and_policy():
    qml = pytest.importorskip("pennylane")
    from sansqrit.pennylane_a21 import SansqritDevice

    def body(x):
        qml.StatePrep(np.array([0.6, 0.8]), wires=0)
        qml.RY(x, wires=1); qml.CNOT([0, 2]); qml.IsingXY(0.4, wires=[1, 2]); qml.QFT(wires=[0, 1])
        return qml.probs(wires=[2, 0]), qml.var(qml.PauliX(1)), qml.expval(qml.Hamiltonian([0.5, -2.0], [qml.PauliZ(0) @ qml.PauliY(2), qml.PauliX(0)])), qml.state()
    ours = qml.QNode(body, SansqritDevice(wires=3))(0.9)
    ref = qml.QNode(body, qml.device("default.qubit", wires=3))(0.9)
    assert all(np.allclose(a, b, atol=1e-8) for a, b in zip(ours, ref))

    def sampled():
        qml.RY(1.0, wires=0); qml.CNOT([0, 1])
        return qml.expval(qml.PauliZ(0)), qml.counts(wires=[0, 1]), qml.expval(qml.PauliX(0) @ qml.PauliX(1))
    def with_shots(node, shots):  # PennyLane before 0.42 takes the shots in the call
        return qml.set_shots(node, shots=shots)() if hasattr(qml, "set_shots") else node(shots=shots)
    z, counts, xx = with_shots(qml.QNode(sampled, SansqritDevice(wires=2, seed=1)), 20000)
    assert set(counts) == {"00", "11"} and sum(counts.values()) == 20000
    assert abs(z - math.cos(1)) < 0.04 and abs(xx - math.sin(1)) < 0.04
    vec = with_shots(qml.QNode(lambda: (qml.Hadamard(0), qml.expval(qml.PauliX(0)))[1], SansqritDevice(wires=1, seed=1)), [10, 20])
    assert np.allclose(vec, 1) and len(vec) == 2

    def mid():
        qml.Hadamard(0)
        m = qml.measure(0)
        qml.cond(m, qml.PauliX)(1)
        return qml.probs(wires=1)
    assert np.allclose(qml.QNode(mid, SansqritDevice(wires=3))(), [0.5, 0.5])
    with pytest.raises(Exception, match="(?i)backprop|does not support"):
        qml.grad(qml.QNode(lambda x: (qml.RX(x, 0), qml.expval(qml.PauliZ(0)))[1], SansqritDevice(wires=1), diff_method="backprop"))(
            qml.numpy.array(0.1, requires_grad=True))
    with pytest.raises(Exception):
        qml.QNode(lambda: (qml.AmplitudeDamping(0.1, 0), qml.expval(qml.PauliZ(0)))[1], SansqritDevice(wires=1))()


def test_pennylane_refuses_measured_circuits():
    pytest.importorskip("pennylane")
    from sansqrit.interop import apply_to_pennylane
    with pytest.raises(FeatureNotAvailableError):
        apply_to_pennylane(feed_forward())


# ------------------------------------------------------------------ Braket
@pytest.mark.parametrize("name", GATES)
def test_braket_every_gate_is_exact(name):
    pytest.importorskip("braket.circuits")
    from sansqrit.interop import to_braket
    c = one_gate(name)
    u = to_braket(c).to_unitary().reshape((2,) * 8).transpose(3, 2, 1, 0, 7, 6, 5, 4).reshape(16, 16)
    assert np.allclose(u, c.unitary_matrix(), atol=1e-8)


def test_braket_local_end_to_end_and_verifier():
    pytest.importorskip("braket.devices")
    from sansqrit.interop import to_braket
    from sansqrit.sdk_a21 import run_braket_local
    from sansqrit.verification import verify_with_braket
    c = mixed(seed=8)
    ref, got = c.probabilities(), run_braket_local(c, shots=0)["probabilities"]
    assert all(abs(ref.get(k, 0) - got.get(k, 0)) < 1e-8 for k in set(ref) | set(got))
    m = CircuitIR(3, 4).x(0).ry(0.9, 2).measure([2, 0], [0, 3])
    counts = run_braket_local(m, shots=4000)["counts"]
    assert set(counts) == {"1000", "1001"} and close(counts["1001"] / 4000, math.sin(0.45) ** 2, 4000)
    assert len(to_braket(m).instructions) == 5  # two gates, one idle wire, two measurements
    for bad in (feed_forward(), symbolic()):
        with pytest.raises(FeatureNotAvailableError):
            to_braket(bad)
    lopsided = Circuit(3).X(0).Ry(1, 0.7).CNOT(1, 2)
    assert verify_with_braket(lopsided).passed and verify_with_braket(lopsided, shots=2000).passed
    assert not verify_with_braket(Circuit(2).add("H", 0), atol=-1).passed


# ------------------------------------------------------------------ Stim and PyMatching
def test_stim_clifford_states_detectors_and_refusals():
    stim = pytest.importorskip("stim")
    from sansqrit.sdk_a21 import _STIM, run_stim, to_stim
    from sansqrit.verification import verify_with_stim
    rng = np.random.default_rng(4)
    for _ in range(15):
        c = CircuitIR(4)
        for _ in range(20):
            name = sorted(_STIM)[int(rng.integers(len(_STIM)))]
            c.append(name, [int(q) for q in rng.permutation(4)[:INSTRUCTION_SET[name][0]]])
        sim = stim.TableauSimulator()
        sim.set_num_qubits(4)
        sim.do(to_stim(c))
        assert same_up_to_phase(sim.state_vector(endian="little"), c.statevector(), 1e-5)
    tele = CircuitIR(3, 3).x(0).h(1).cx(1, 2).cx(0, 1).h(0).measure([0, 1], [0, 1])
    tele.append("X", [2], condition=(1, 1)).append("Z", [2], condition=(0, 1)).measure(2, 2)
    assert marginal(run_stim(tele, shots=500)["counts"], 2) == 1
    unset = CircuitIR(1, 2).append("X", [0], condition=(1, 0)).append("X", [0], condition=(1, 1)).measure(0, 0)
    assert run_stim(unset, shots=5)["counts"] == {"01": 5}
    for bad in (CircuitIR(1).t(0), CircuitIR(1).rx(0.1, 0), CircuitIR(2, 1).append("H", [0], condition=(0, 1))):
        with pytest.raises(FeatureNotAvailableError):
            to_stim(bad)
    assert verify_with_stim(Circuit(3).X(0).H(1).CNOT(1, 2)).passed
    assert not verify_with_stim(Circuit(1).add("T", 0)).passed


@pytest.mark.parametrize("task,name,rounds,p", [("surface_code:rotated_memory_z", "surface3", 3, 0.02), ("surface_code:rotated_memory_x", "surface3", 3, 0.02),
                                                ("repetition_code:memory", "repetition3", 4, 0.06)])
def test_memory_experiments_match_native_stim(task, name, rounds, p):
    stim = pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    from sansqrit.qec_a21 import decode_memory, memory_circuit
    ours = memory_circuit(name, rounds=rounds, data_error=p, basis="X" if task.endswith("_x") else "Z")
    native = stim.Circuit.generated(task, distance=3, rounds=rounds, before_round_data_depolarization=p)
    assert ours.num_detectors == native.num_detectors and ours.num_observables == native.num_observables == 1
    assert len(ours.shortest_graphlike_error()) == len(native.shortest_graphlike_error()) == 3
    a, b = decode_memory(ours, shots=60000, seed=1), decode_memory(native, shots=60000, seed=2)
    pa, pb = a["logical_error_rate"], b["logical_error_rate"]
    assert pa > 0 and abs(pa - pb) < 5 * math.sqrt((pa + pb) / 60000)
    assert pa < a["raw_observable_flips"] / 60000 / 2  # decoding helps
    assert decode_memory(memory_circuit(name, rounds=rounds, data_error=0.0), shots=100)["logical_errors"] == 0


def test_pymatching_corrects_known_faults_and_refuses_correlations():
    stim = pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    from itertools import combinations
    from sansqrit.qec import PyMatchingSurfaceDecoder, get_code, pymatching_decode_surface, surface_code
    from sansqrit.qec_a21 import matching_from_dem, memory_circuit
    from test_a21_development import residual_is_trivial, syndrome_of
    for d in (3, 5):
        code = surface_code(d)
        for weight in range((d - 1) // 2 + 1):
            for qs in combinations(range(code.n), weight):
                for p in "XZ":
                    err = [(p, q) for q in qs]
                    fix = PyMatchingSurfaceDecoder().decode(code, syndrome_of(code, err))
                    assert residual_is_trivial(code, err + fix)
    assert pymatching_decode_surface(surface_code(3), [0] * 8).decoder == "pymatching"
    with pytest.raises(FeatureNotAvailableError, match="more than two"):
        matching_from_dem(stim.DetectorErrorModel("error(0.1) D0 D1 D2"))
    matching_from_dem(stim.DetectorErrorModel("error(0.1) D0 D1 ^ D2 L0"))
    with pytest.raises(SansqritError):
        PyMatchingSurfaceDecoder().decode(get_code("steane7"), [1, 0, 0, 0, 0, 0])
    with pytest.raises(FeatureNotAvailableError):
        memory_circuit("five_qubit")
