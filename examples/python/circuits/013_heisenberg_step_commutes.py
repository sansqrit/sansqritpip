"""RXX, RYY and RZZ commute on the same pair, so their order is irrelevant.
One Heisenberg pair term is exact with no Trotter error.
"""
import numpy as np
from scipy.linalg import expm
from sansqrit import CircuitIR

X, Y, Z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
t = 0.4
a = CircuitIR(2).rxx(t, 0, 1).ryy(t, 0, 1).rzz(t, 0, 1).unitary_matrix()
b = CircuitIR(2).rzz(t, 0, 1).rxx(t, 0, 1).ryy(t, 0, 1).unitary_matrix()
h = np.kron(X, X) + np.kron(Y, Y) + np.kron(Z, Z)

assert np.allclose(a, b)
assert np.allclose(a, expm(-0.5j * t * h))
print("Heisenberg pair evolution is exact")
