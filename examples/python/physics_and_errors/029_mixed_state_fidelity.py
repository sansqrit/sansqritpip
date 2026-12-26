"""Fidelity between two mixed qubits.

For qubits there is a closed form, Tr(rs) + 2 sqrt(det r det s), that the general routine must match.
"""
import numpy as np
from sansqrit.quantum.information import fidelity

r = np.array([[0.7, 0.2], [0.2, 0.3]])
s = np.array([[0.4, -0.1j], [0.1j, 0.6]])
closed = np.trace(r @ s).real + 2 * np.sqrt(np.linalg.det(r).real * np.linalg.det(s).real)
assert abs(fidelity(r, s) - closed) < 1e-9
assert abs(fidelity(s, r) - closed) < 1e-9
assert abs(fidelity(r, r) - 1) < 1e-9
print("fidelity:", round(float(closed), 4))
