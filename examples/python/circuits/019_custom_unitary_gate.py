"""Add your own unitary matrix as a gate.
A random 2-qubit unitary is applied and compared with the matrix column it must produce.
"""
import numpy as np
from sansqrit import CircuitIR

rng = np.random.default_rng(11)
q, r = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
c = CircuitIR(2).unitary(q, [1, 0], label="random")

# listing qubit 1 first makes it the most significant bit, the same order as the state index
assert np.allclose(c.statevector(), q[:, 0])
assert np.allclose(c.unitary_matrix(), q)
print(c.count_ops())
