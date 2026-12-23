"""PennyLane device ``sansqrit.statevector`` backed by Sansqrit's reference simulator.

    import pennylane as qml
    dev = qml.device("sansqrit.statevector", wires=2)

Gradient policy: the device is a black box, so PennyLane's parameter-shift and finite-difference rules
work (``diff_method="best"`` picks parameter-shift). Backpropagation, adjoint and device derivatives are
not offered, and PennyLane reports an error if they are requested. Mid-circuit measurements are deferred,
so each one needs a spare wire.
"""
from __future__ import annotations

import numpy as np

from .errors import FeatureNotAvailableError

try:
    import pennylane as qml
    from pennylane.devices import Device
    from pennylane.devices.preprocess import decompose, validate_device_wires, validate_measurements
except ImportError as exc:  # pragma: no cover - exercised only without PennyLane
    raise FeatureNotAvailableError("Install PennyLane with: pip install sansqrit[pennylane]") from exc

from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import apply_matrix

NATIVE = {"Identity": "I", "PauliX": "X", "PauliY": "Y", "PauliZ": "Z", "Hadamard": "H", "S": "S", "T": "T", "SX": "SX", "RX": "Rx",
          "RY": "Ry", "RZ": "Rz", "PhaseShift": "Phase", "U3": "U3", "CNOT": "CNOT", "CZ": "CZ", "CY": "CY", "SWAP": "SWAP",
          "ISWAP": "iSWAP", "CRX": "CRx", "CRY": "CRy", "CRZ": "CRz", "ControlledPhaseShift": "CP", "IsingXX": "RXX",
          "IsingYY": "RYY", "IsingZZ": "RZZ", "Toffoli": "Toffoli", "CCZ": "CCZ", "CSWAP": "Fredkin"}
MAX_MATRIX_WIRES = 8


def _supported(op) -> bool:
    return op.name in NATIVE or op.name in {"GlobalPhase", "Barrier"} or (op.has_matrix and len(op.wires) <= MAX_MATRIX_WIRES)


def _analytic(mp) -> bool:
    return isinstance(mp, qml.measurements.StateMeasurement)


def _sampled(mp) -> bool:
    return isinstance(mp, qml.measurements.SampleMeasurement)


class SansqritDevice(Device):
    """Exact and finite-shot state-vector execution for PennyLane QNodes."""

    name = "sansqrit.statevector"

    def __init__(self, wires=None, shots=None, seed: int | None = None) -> None:
        super().__init__(wires=wires, shots=shots)
        self._rng = np.random.default_rng(seed)

    def preprocess_transforms(self, execution_config=None):
        pipeline = getattr(qml, "CompilePipeline", None)
        if pipeline is None:  # its name before PennyLane 0.44, the last versions for Python 3.10
            from pennylane.transforms.core import TransformProgram as pipeline
        program = pipeline()
        program.add_transform(qml.defer_measurements, allow_postselect=False)
        program.add_transform(validate_device_wires, self.wires, name=self.name)
        program.add_transform(decompose, stopping_condition=_supported, skip_initial_state_prep=False, name=self.name)
        program.add_transform(validate_measurements, analytic_measurements=_analytic, sample_measurements=_sampled, name=self.name)
        program.add_transform(qml.transforms.split_non_commuting)
        program.add_transform(qml.transforms.broadcast_expand)
        return program

    def execute(self, circuits, execution_config=None):
        if isinstance(circuits, qml.tape.QuantumScript):
            return self._run(circuits)
        return tuple(self._run(t) for t in circuits)

    @staticmethod
    def circuit_ir(tape, wires) -> CircuitIR:
        """Lower a preprocessed tape to Sansqrit IR."""
        index = {w: i for i, w in enumerate(wires)}
        c = CircuitIR(max(1, len(wires)), name="pennylane")
        for op in tape.operations:
            q = [index[w] for w in op.wires]
            if op.name == "Barrier": continue
            if op.name == "GlobalPhase": c.global_phase -= float(op.parameters[0])
            elif op.name in NATIVE: c.append(NATIVE[op.name], q, [float(p) for p in op.parameters])
            else: c.append("unitary", q, matrix=np.asarray(qml.matrix(op, wire_order=op.wires)), label=op.name)
        return c

    def _run(self, tape):
        wires = self.wires or tape.wires
        c = self.circuit_ir(tape, wires)
        n = c.n_qubits
        psi = c.statevector()

        def rotated(gates):
            state = psi
            for g in gates:
                state = apply_matrix(state, n, np.asarray(qml.matrix(g, wire_order=g.wires)),
                                     tuple(wires.index(w) for w in g.wires))
            return state

        def big_endian(state):  # PennyLane puts wire 0 first
            return state.reshape((2,) * n).transpose(range(n)[::-1]).reshape(-1)
        if not tape.shots:
            res = tuple(mp.process_state(big_endian(rotated(mp.diagonalizing_gates())), wires) for mp in tape.measurements)
            return res[0] if len(res) == 1 else res
        p = np.abs(big_endian(rotated(tape.diagonalizing_gates))) ** 2
        draws = self._rng.choice(len(p), size=tape.shots.total_shots, p=p / p.sum())
        samples = (draws[:, None] >> np.arange(n)[::-1]) & 1
        out = []
        for lo, hi in tape.shots.bins():
            res = tuple(mp.process_samples(samples[lo:hi], wires) for mp in tape.measurements)
            out.append(res[0] if len(res) == 1 else res)
        return tuple(out) if tape.shots.has_partitioned_shots else out[0]


__all__ = ["SansqritDevice"]
