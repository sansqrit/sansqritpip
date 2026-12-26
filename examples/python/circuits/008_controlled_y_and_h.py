"""CY and CH apply Y and H only when the control is 1.
Their unitaries are rebuilt from projectors with NumPy.
"""
import numpy as np
from sansqrit import CircuitIR

p0, p1, I = np.diag([1, 0]), np.diag([0, 1]), np.eye(2)
Y = np.array([[0, -1j], [1j, 0]])
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
# control is qubit 0 (least significant), so it is the right factor of the Kronecker product
assert np.allclose(CircuitIR(2).cy(0, 1).unitary_matrix(), np.kron(I, p0) + np.kron(Y, p1))
assert np.allclose(CircuitIR(2).ch(0, 1).unitary_matrix(), np.kron(I, p0) + np.kron(H, p1))
print("CY and CH match their projector form")
