"""Schmidt coefficients of a random three-qubit state.

They reproduce the state and match the singular values NumPy finds for the same cut.
"""
import numpy as np
from sansqrit.quantum.information import schmidt

rng = np.random.default_rng(5)
psi = rng.normal(size=8) + 1j * rng.normal(size=8)
psi /= np.linalg.norm(psi)
u, s, vh = schmidt(psi, [2])
matrix = psi.reshape(2, 4)
assert np.allclose(s, np.linalg.svd(matrix, compute_uv=False))
assert np.allclose((u * s) @ vh, matrix)
print("Schmidt coefficients:", np.round(s, 4))
