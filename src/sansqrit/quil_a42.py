"""Quil export of every gate of the circuit IR, checked with the pyQuil parser and its reference simulator (CMP-120).

    text = to_quil(circuit)
    check_quil(circuit, text)        # needs pyquil; raises VerificationError if parser or unitary disagree

Gates that Quil defines are written by name; all others are written as ``DEFGATE`` with their numbers. Measurements go to
``ro``. Parameters must be bound. Conditions and resets are refused. No QVM or device is used.
"""
from __future__ import annotations

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .interop import as_ir
from .quantum.circuit_ir import CircuitIR

__all__ = ["check_quil", "to_quil"]

_NATIVE = {"I": "I", "H": "H", "X": "X", "Y": "Y", "Z": "Z", "S": "S", "T": "T", "Sdg": "DAGGER S", "Tdg": "DAGGER T",
           "Rx": "RX", "Ry": "RY", "Rz": "RZ", "Phase": "PHASE", "CNOT": "CNOT", "CZ": "CZ", "SWAP": "SWAP", "iSWAP": "ISWAP",
           "CP": "CPHASE", "Toffoli": "CCNOT", "Fredkin": "CSWAP"}


def _complex(z: complex) -> str:
    return f"{float(z.real):.17g}{'+' if z.imag >= 0 else '-'}{abs(float(z.imag)):.17g}i"


def to_quil(circuit, *, max_defined_qubits: int = 6) -> str:
    c = as_ir(circuit)
    if not c.is_bound():
        raise ValidationError("bind the parameters first")
    definitions: dict[str, str] = {}
    by_text: dict[str, str] = {}
    lines: list[str] = []

    def define(matrix: np.ndarray) -> str:
        body = "\n".join("    " + ", ".join(_complex(z) for z in row) for row in matrix)
        if body not in by_text:
            name = f"SQ{len(by_text)}"
            by_text[body] = name
            definitions[name] = f"DEFGATE {name}:\n{body}"
        return by_text[body]

    for i in c:
        if i.condition is not None:
            raise FeatureNotAvailableError("conditions are not written to Quil")
        if i.name == "barrier":
            continue
        if i.name == "measure":
            lines.extend(f"MEASURE {q} ro[{b}]" for q, b in zip(i.qubits, i.clbits))
        elif i.name in _NATIVE:
            params = i.numeric_params()
            text = "(" + ",".join(format(float(x), ".17g") for x in params) + ")" if len(params) else ""
            lines.append(f"{_NATIVE[i.name]}{text} {' '.join(map(str, i.qubits))}")
        elif i.is_gate:
            k = len(i.qubits)
            if k > max_defined_qubits:
                raise ResourceLimitExceeded(f"a defined gate acts on at most {max_defined_qubits} qubits")
            matrix = CircuitIR(k).append(i.name, range(k), i.numeric_params(), matrix=i.matrix).unitary_matrix()
            lines.append(f"{define(matrix)} {' '.join(map(str, reversed(i.qubits)))}")  # Quil lists the highest bit first
        else:
            raise FeatureNotAvailableError(f"{i.name} is not written to Quil")
    if c.global_phase:
        lines.append(f"{define(np.exp(1j * c.global_phase) * np.eye(2))} 0")
    head = [f"DECLARE ro BIT[{c.n_clbits}]"] if c.n_clbits else []
    return "\n".join(head + list(definitions.values()) + lines) + "\n"


def check_quil(circuit, text: str | None = None, *, max_qubits: int = 8, tol: float = 1e-9) -> dict:
    """Parse the text with pyQuil and compare the unitary of its gates with the circuit (measurements must come last)."""
    try:
        from pyquil import Program
        from pyquil.quilbase import Gate
        from pyquil.simulation.tools import lifted_gate, lifted_gate_matrix
    except ImportError:
        raise FeatureNotAvailableError("this check needs pyquil") from None
    c = as_ir(circuit)
    if c.n_qubits > max_qubits:
        raise ResourceLimitExceeded(f"the unitary is compared up to {max_qubits} qubits")
    text = to_quil(c) if text is None else text
    try:
        program = Program(text)
    except Exception as e:  # the parser raises its own error types
        raise VerificationError(f"pyQuil does not accept the text: {e}") from e
    defined = {d.name: np.array(d.matrix, dtype=complex) for d in program.defined_gates}
    gates = [i for i in program.instructions if isinstance(i, Gate)]
    reference = CircuitIR(c.n_qubits)
    reference.global_phase = c.global_phase
    measured: set[int] = set()
    for i in c:
        if i.name == "measure":
            measured.update(i.qubits)
        elif i.is_gate:
            if measured & set(i.qubits):
                raise FeatureNotAvailableError("a gate after a measurement cannot be compared")
            reference.append(i.name, i.qubits, i.numeric_params(), matrix=i.matrix)
    found = np.eye(1 << c.n_qubits, dtype=complex)
    for g in gates:
        if g.name in defined:
            found = lifted_gate_matrix(defined[g.name], [q.index for q in g.qubits], c.n_qubits) @ found
        else:
            found = lifted_gate(g, c.n_qubits) @ found
    error = float(np.abs(found - reference.unitary_matrix()).max())
    if not error <= tol:
        raise VerificationError(f"the Quil text acts differently: largest entry differs by {error}")
    return {"accepted": True, "largest_difference": error, "defined_gates": len(program.defined_gates)}
