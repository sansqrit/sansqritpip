"""Pauli gates obey XY = iZ.
The unitaries of one-qubit circuits are compared with the Pauli commutation rules.
"""
import numpy as np
from sansqrit import CircuitIR

X = CircuitIR(1).x(0).unitary_matrix()
Y = CircuitIR(1).y(0).unitary_matrix()
Z = CircuitIR(1).z(0).unitary_matrix()

# matrix product X*Y means: apply Y first, then X
assert np.allclose(CircuitIR(1).y(0).x(0).unitary_matrix(), 1j * Z)
assert np.allclose(X @ Y + Y @ X, 0)
assert np.allclose(X @ X, np.eye(2))
print("XY = iZ holds")
