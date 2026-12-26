"""The Pauli transfer matrix of depolarizing noise is diagonal.

The identity component is preserved and X, Y and Z all shrink by the same factor.
"""
import numpy as np
from sansqrit.quantum.information import pauli_transfer

p = 0.15
paulis = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
kraus = [np.sqrt(1 - p) * paulis[0]] + [np.sqrt(p / 3) * m for m in paulis[1:]]
labels, matrix = pauli_transfer(kraus)
assert np.allclose(matrix, np.diag([1] + [1 - 4 * p / 3] * 3), atol=1e-12)
print(list(labels), np.round(np.real(np.diag(matrix)), 4))
