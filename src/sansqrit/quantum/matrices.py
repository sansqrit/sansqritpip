"""Gate matrices written from first principles for the dense reference backend.

Matrix basis convention matches the 0.3.x engines: for a gate on qubits
``(a, b, ...)`` the first listed qubit is the most significant bit of the matrix
row index (so CNOT(control, target) is the usual [[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]]).
State vectors are little-endian: basis index = sum_q bit_q * 2**q.
"""
from __future__ import annotations

import cmath
import math
from functools import lru_cache
from typing import Sequence

import numpy as np

from ..errors import QuantumError

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
S = np.diag([1, 1j]).astype(complex)
T = np.diag([1, cmath.exp(1j * math.pi / 4)]).astype(complex)
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def rx(t: float) -> np.ndarray:
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ry(t: float) -> np.ndarray:
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(t: float) -> np.ndarray:
    return np.diag([cmath.exp(-0.5j * t), cmath.exp(0.5j * t)])


def phase(t: float) -> np.ndarray:
    return np.diag([1, cmath.exp(1j * t)]).astype(complex)


def u3(t: float, p: float, l: float) -> np.ndarray:
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -cmath.exp(1j * l) * s], [cmath.exp(1j * p) * s, cmath.exp(1j * (p + l)) * c]], dtype=complex)


def controlled(u: np.ndarray, n_controls: int = 1) -> np.ndarray:
    """Controls are the leading (most significant) qubits."""
    d = u.shape[0]
    full = np.eye(d * (2 ** n_controls), dtype=complex)
    full[-d:, -d:] = u
    return full


def _exp_pp(p: np.ndarray, t: float) -> np.ndarray:
    """exp(-i t/2 P) for a Pauli product P with P^2 = I."""
    return math.cos(t / 2) * np.eye(p.shape[0], dtype=complex) - 1j * math.sin(t / 2) * p


SINGLE_STATIC = {"I": I2, "X": X, "Y": Y, "Z": Z, "H": H, "S": S, "Sdg": S.conj().T, "T": T, "Tdg": T.conj().T,
                 "SX": SX, "SXdg": SX.conj().T}
SINGLE_PARAM = {"Rx": (1, rx), "Ry": (1, ry), "Rz": (1, rz), "Phase": (1, phase), "U1": (1, phase),
                "U2": (2, lambda p, l: u3(math.pi / 2, p, l)), "U3": (3, u3), "U": (3, u3)}
_SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
TWO_STATIC = {
    "CNOT": controlled(X), "CZ": controlled(Z), "CY": controlled(Y), "CH": controlled(H), "CSX": controlled(SX),
    "SWAP": _SWAP,
    "iSWAP": np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex),
    "SqrtSWAP": np.array([[1, 0, 0, 0], [0, .5 + .5j, .5 - .5j, 0], [0, .5 - .5j, .5 + .5j, 0], [0, 0, 0, 1]], dtype=complex),
    "fSWAP": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, -1]], dtype=complex),
    "ECR": np.array([[0, 0, 1, 1j], [0, 0, 1j, 1], [1, -1j, 0, 0], [-1j, 1, 0, 0]], dtype=complex) / math.sqrt(2),
}
# DCX = CNOT(q0,q1) then CNOT(q1,q0): U = CNOT_10 @ CNOT_01
_C01 = controlled(X)
_C10 = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
TWO_STATIC["DCX"] = _C10 @ _C01
TWO_PARAM = {
    "CRx": (1, lambda t: controlled(rx(t))), "CRy": (1, lambda t: controlled(ry(t))),
    "CRz": (1, lambda t: controlled(rz(t))), "CP": (1, lambda t: controlled(phase(t))),
    "CU": (3, lambda t, p, l: controlled(u3(t, p, l))),
    "RXX": (1, lambda t: _exp_pp(np.kron(X, X), t)), "RYY": (1, lambda t: _exp_pp(np.kron(Y, Y), t)),
    "RZZ": (1, lambda t: _exp_pp(np.kron(Z, Z), t)), "RZX": (1, lambda t: _exp_pp(np.kron(Z, X), t)),
    "MS": (0, lambda: _exp_pp(np.kron(X, X), math.pi / 2)),
}
THREE_STATIC = {"Toffoli": controlled(X, 2), "CCX": controlled(X, 2), "CCZ": controlled(Z, 2),
                "Fredkin": controlled(_SWAP, 1), "CSWAP": controlled(_SWAP, 1)}

# Generators for parameter-shift: gates of the form exp(-i t/2 G) with G^2 = I (eigenvalues +-1/2 of G/2).
SHIFT_RULE_GATES = {"Rx", "Ry", "Rz", "Phase", "U1", "RXX", "RYY", "RZZ", "RZX"}


def gate_matrix(name: str, params: Sequence[float] = (), n_qubits: int | None = None) -> np.ndarray:
    """Unitary for gate ``name`` (canonical Sansqrit names)."""
    if name in SINGLE_STATIC:
        return SINGLE_STATIC[name]
    if name in SINGLE_PARAM:
        k, f = SINGLE_PARAM[name]
        _check(name, params, k)
        return f(*params)
    if name in TWO_STATIC:
        return TWO_STATIC[name]
    if name in TWO_PARAM:
        k, f = TWO_PARAM[name]
        _check(name, params, k)
        return f(*params)
    if name in THREE_STATIC:
        return THREE_STATIC[name]
    if name in {"MCX", "C3X", "C4X"}:
        if n_qubits is None:
            raise QuantumError(f"{name} needs the number of qubits")
        return controlled(X, n_qubits - 1)
    if name == "MCZ":
        if n_qubits is None:
            raise QuantumError("MCZ needs the number of qubits")
        return controlled(Z, n_qubits - 1)
    raise QuantumError(f"no reference matrix for gate {name!r}")


def _check(name: str, params: Sequence[float], k: int) -> None:
    if len(params) != k:
        raise QuantumError(f"{name} expects {k} parameter(s), got {len(params)}")


@lru_cache(maxsize=64)
def pauli_string_matrix(label: str) -> np.ndarray:
    """Dense matrix of a Pauli string; label[0] acts on the highest-index qubit (big-endian label)."""
    m = np.array([[1.0 + 0j]])
    for ch in label:
        m = np.kron(m, PAULI[ch])
    return m


def is_unitary(m: np.ndarray, tol: float = 1e-9) -> bool:
    m = np.asarray(m)
    return m.ndim == 2 and m.shape[0] == m.shape[1] and np.allclose(m.conj().T @ m, np.eye(m.shape[0]), atol=tol)
