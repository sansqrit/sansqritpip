"""What each circuit format can carry, as data that the tests compare with the real exporters and readers."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .errors import ValidationError
from .quantum import CircuitIR, Parameter


def _phase() -> CircuitIR:
    c = CircuitIR(1).h(0)
    c.global_phase = 0.3
    return c


def _condition() -> CircuitIR:
    return CircuitIR(2, 1).h(0).measure(0, 0).x(1, condition=(0, 1))


CONSTRUCTS: dict[str, Callable[[], CircuitIR]] = {
    "Clifford gates": lambda: CircuitIR(3).h(0).cx(0, 1).s(1).cz(1, 2).swap(0, 2),
    "rotations and Toffoli": lambda: CircuitIR(3).h(0).rz(0.3, 0).cp(0.2, 0, 1).ccx(0, 1, 2),
    "ECR, iSWAP and MS": lambda: CircuitIR(2).append("ECR", [0, 1]).append("iSWAP", [0, 1]).append("MS", [0, 1]),
    "free parameters": lambda: CircuitIR(1).rx(Parameter("a") * 2 + 0.1, 0),
    "four or more controls": lambda: CircuitIR(5).h(0).mcx([0, 1, 2, 3], 4),
    "custom unitary": lambda: CircuitIR(1).unitary(np.array([[0.6, 0.8], [-0.8, 0.6]]), [0]),
    "measurement at the end": lambda: CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1]),
    "measurement in the middle": lambda: CircuitIR(1, 2).h(0).measure(0, 0).h(0).measure(0, 1),
    "reset": lambda: CircuitIR(1, 1).h(0).reset(0).measure(0, 0),
    "condition on one bit": _condition,
    "global phase": _phase,
    "barrier": lambda: CircuitIR(2).h(0).barrier().h(1),
}

# B: written and read back unchanged. E: written only. -: refused with an error before anything is written.
_TABLE = {
    "sqir": ("BBBBBBBBBBBB", None, "Sansqrit JSON; keeps everything"),
    "sq": ("BBBBBBBBBBBB", None, "Sansqrit language; keeps everything"),
    "qasm2": ("BB----BBBB-B", None, "OpenQASM 2.0"),
    "qasm3": ("BB-BB-BBBB-B", None, "OpenQASM 3 with stdgates.inc. MS is written as standard gates; ECR and iSWAP are refused"),
    "qiskit": ("BBBEBBBBBBBB", "qiskit", "QuantumCircuit object"),
    "qpy": ("BBBEBBBBBBBB", "qiskit", "Qiskit's binary file"),
    "qiskit-py": ("EE----EEEE-E", "qiskit", "Python source that builds the circuit in Qiskit"),
    "cirq": ("EEEEEEEEEEEE", "cirq", "cirq.Circuit object"),
    "cirq-py": ("EE----EEEE-E", "cirq", "Python source that builds the circuit in Cirq; barriers become a comment"),
    "braket": ("EEE-EEE---EE", "braket", "braket.circuits.Circuit object; bind parameters first"),
    "pennylane": ("EEEEEE----EE", "pennylane", "quantum function for a QNode; add measurements in PennyLane"),
    "stim": ("E-----EEEEEE", "stim", "stim.Circuit from sansqrit.sdk_a21.to_stim; Stim does not track the global phase"),
}


def format_support(format: str | None = None) -> dict[str, Any]:
    """Supported constructs per format: "read and write", "write" or "refused"."""
    words = {"B": "read and write", "E": "write", "-": "refused"}
    out = {name: {"needs": needs, "about": about, "constructs": {k: words[v] for k, v in zip(CONSTRUCTS, row)}} for name, (row, needs, about) in _TABLE.items()}
    if format is None:
        return out
    if format not in out:
        raise ValidationError(f"unknown format {format!r}; choose from {', '.join(out)}")
    return out[format]


def same_circuit(a: CircuitIR, b: CircuitIR) -> bool:
    """Exact comparison for small circuits, with global phase, measurement, reset and conditions. Free parameters are set to 0.3."""
    from .compiler_a7 import equivalent_instrument
    if (a.n_qubits, a.num_parameters) != (b.n_qubits, b.num_parameters):
        return False
    if a.num_parameters:
        if [p.name for p in a.parameters] != [p.name for p in b.parameters]:
            return False
        a, b = a.bind([0.3] * a.num_parameters), b.bind([0.3] * b.num_parameters)
    if any(not i.is_gate and i.name != "barrier" or i.condition for c in (a, b) for i in c):
        return a.n_clbits == b.n_clbits and equivalent_instrument(a, b)
    return bool(np.allclose(a.unitary_matrix(), b.unitary_matrix(), atol=1e-8))
