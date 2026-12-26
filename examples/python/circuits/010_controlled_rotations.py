"""Controlled rotations are block diagonal: identity, then the rotation.
CRx, CRy and CRz are checked against scipy matrix exponentials.
"""
import numpy as np
from scipy.linalg import block_diag, expm
from sansqrit import CircuitIR

paulis = {"crx": np.array([[0, 1], [1, 0]]), "cry": np.array([[0, -1j], [1j, 0]]), "crz": np.diag([1, -1])}
theta = 1.3
# control on qubit 1 puts the two blocks next to each other
for name, P in paulis.items():
    u = getattr(CircuitIR(2), name)(theta, 1, 0).unitary_matrix()
    assert np.allclose(u, block_diag(np.eye(2), expm(-0.5j * theta * P)))
print("three controlled rotations verified")
