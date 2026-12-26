"""Pauli-sum observables (register V2-015, V2-037).

Labels are big-endian strings: the leftmost character acts on the highest
qubit, matching bitstring display (``"ZI"`` is Z on qubit 1).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..errors import ValidationError
from .matrices import pauli_string_matrix

_PAULI_CHARS = set("IXYZ")


@dataclass
class PauliSum:
    """Hermitian observable sum_k c_k P_k with real coefficients."""

    n_qubits: int
    terms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clean: dict[str, float] = {}
        for label, coeff in self.terms.items():
            label = label.upper()
            if len(label) != self.n_qubits or set(label) - _PAULI_CHARS:
                raise ValidationError(f"invalid Pauli label {label!r} for {self.n_qubits} qubits")
            c = complex(coeff)
            if abs(c.imag) > 1e-12:
                raise ValidationError(f"coefficient of {label} is complex ({coeff}); observable would not be Hermitian",
                                      code="SQ-220", remediation="Use real coefficients for Pauli strings.")
            clean[label] = clean.get(label, 0.0) + c.real
        self.terms = {k: v for k, v in clean.items() if v != 0.0}

    @classmethod
    def from_dict(cls, terms: Mapping[str, float], n_qubits: int | None = None) -> "PauliSum":
        if n_qubits is None:
            if not terms:
                raise ValidationError("empty observable needs n_qubits")
            n_qubits = len(next(iter(terms)))
        return cls(n_qubits, dict(terms))

    @classmethod
    def from_list(cls, items: Iterable[tuple[str, float]]) -> "PauliSum":
        items = list(items)
        return cls.from_dict(dict(items))

    @classmethod
    def single(cls, n_qubits: int, ops: Mapping[int, str], coeff: float = 1.0) -> "PauliSum":
        s = ["I"] * n_qubits
        for q, p in ops.items():
            s[n_qubits - 1 - q] = p.upper()
        return cls(n_qubits, {"".join(s): coeff})

    def __add__(self, other: "PauliSum") -> "PauliSum":
        if other.n_qubits != self.n_qubits:
            raise ValidationError("cannot add observables on different qubit counts")
        t = dict(self.terms)
        for k, v in other.terms.items():
            t[k] = t.get(k, 0.0) + v
        return PauliSum(self.n_qubits, t)

    def __mul__(self, s: float) -> "PauliSum":
        return PauliSum(self.n_qubits, {k: v * float(s) for k, v in self.terms.items()})

    __rmul__ = __mul__

    def to_matrix(self, max_qubits: int = 14) -> np.ndarray:
        if self.n_qubits > max_qubits:
            from ..errors import ResourceLimitExceeded
            raise ResourceLimitExceeded(f"dense observable for {self.n_qubits} qubits refused (limit {max_qubits})")
        m = np.zeros((1 << self.n_qubits,) * 2, dtype=complex)
        for label, c in self.terms.items():
            m += c * pauli_string_matrix(label)
        return m

    def expectation(self, psi: np.ndarray) -> float:
        """<psi|H|psi> without building the dense matrix (applies each Pauli string as a permutation and phase)."""
        psi = np.asarray(psi, dtype=complex).reshape(-1)
        n = self.n_qubits
        idx = np.arange(1 << n)
        total = 0.0
        for label, c in self.terms.items():
            xmask = 0
            zmask = 0
            ny = 0
            for pos, ch in enumerate(label):
                q = n - 1 - pos
                if ch in "XY":
                    xmask |= 1 << q
                if ch in "ZY":
                    zmask |= 1 << q
                if ch == "Y":
                    ny += 1
            # P|i> = (i^ny) (-1)^{popcount(i & zmask)} |i ^ xmask>
            parity = np.array([bin(int(v)).count("1") & 1 for v in (idx & zmask)]) if zmask else np.zeros(1 << n, dtype=int)
            phase = (1j ** ny) * np.where(parity, -1.0, 1.0)
            ppsi = np.zeros_like(psi)
            ppsi[idx ^ xmask] = phase * psi
            total += c * float(np.real(np.vdot(psi, ppsi)))
        return float(total)

    def ground_energy(self) -> float:
        """Exact lowest eigenvalue (dense diagonalisation, small systems only)."""
        return float(np.linalg.eigvalsh(self.to_matrix())[0])

    def qubitwise_commuting_groups(self) -> list[list[str]]:
        """Greedy grouping into sets measurable with one basis rotation (V2-037)."""
        groups: list[tuple[list[str], list[str]]] = []
        for label in sorted(self.terms, key=lambda s: -sum(ch != "I" for ch in s)):
            placed = False
            for members, basis in groups:
                if all(b == "I" or ch == "I" or b == ch for b, ch in zip(basis, label)):
                    members.append(label)
                    for k, ch in enumerate(label):
                        if ch != "I":
                            basis[k] = ch
                    placed = True
                    break
            if not placed:
                groups.append(([label], list(label)))
        return [m for m, _ in groups]

    def to_dict(self) -> dict:
        return {"n_qubits": self.n_qubits, "terms": dict(self.terms)}

    def __repr__(self) -> str:
        body = " + ".join(f"{c:+.6g}*{k}" for k, c in list(self.terms.items())[:6])
        more = "" if len(self.terms) <= 6 else f" ... ({len(self.terms)} terms)"
        return f"PauliSum({body}{more})"


def maxcut_hamiltonian(n_nodes: int, edges: Sequence[tuple[int, int] | tuple[int, int, float]]) -> PauliSum:
    """Cost Hamiltonian whose expectation is minus the expected cut: sum_w w/2 (Z_a Z_b - 1)."""
    terms: dict[str, float] = {}
    const = 0.0
    for e in edges:
        a, b = int(e[0]), int(e[1])
        w = float(e[2]) if len(e) > 2 else 1.0
        s = ["I"] * n_nodes
        s[n_nodes - 1 - a] = "Z"; s[n_nodes - 1 - b] = "Z"
        k = "".join(s)
        terms[k] = terms.get(k, 0.0) + w / 2
        const -= w / 2
    terms["I" * n_nodes] = terms.get("I" * n_nodes, 0.0) + const
    return PauliSum(n_nodes, terms)


def h2_hamiltonian_sto3g() -> PauliSum:
    """Two-qubit H2 Hamiltonian at 0.735 angstrom (STO-3G, parity mapping with two-qubit reduction).

    Coefficients are the widely used tutorial values for this geometry. Electronic
    energy only: add the nuclear repulsion (about 0.7199689944 Ha at 0.735 A) for
    the total energy. Exact ground state energy of this operator is about -1.857275 Ha.
    """
    return PauliSum(2, {"II": -1.052373245772859, "IZ": 0.39793742484318045, "ZI": -0.39793742484318045,
                        "ZZ": -0.01128010425623538, "XX": 0.18093119978423156})
