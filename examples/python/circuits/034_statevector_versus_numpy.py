"""Check the dense simulator against plain NumPy linear algebra.
The same circuit is rebuilt with Kronecker products.
"""
import numpy as np
from sansqrit import CircuitIR

H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
T = np.diag([1, np.exp(1j * np.pi / 4)])
I = np.eye(2)
CX01 = np.eye(4)[[0, 3, 2, 1]]

psi = np.array([1, 0, 0, 0], dtype=complex)
psi = np.kron(I, H) @ psi
psi = CX01 @ psi
psi = np.kron(T, I) @ psi

got = CircuitIR(2).h(0).cx(0, 1).t(1).statevector()
assert np.allclose(got, psi)
print(got.round(4))
