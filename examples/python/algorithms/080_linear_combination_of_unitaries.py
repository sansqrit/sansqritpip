"""Linear combination of unitaries with PREP and SELECT.

The top-left block of the circuit is sum c_k U_k divided by the sum of |c_k|.
"""
import numpy as np

from sansqrit.quantum.algorithms_a7 import lcu_block

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
result = lcu_block([I, X, Z], [0.5, -1.0, 0.25])

target = 0.5 * I - 1.0 * X + 0.25 * Z
assert result["normalization"] == 1.75
assert np.allclose(result["unitary"][:2, :2] * 1.75, target)
assert np.allclose(result["unitary"].conj().T @ result["unitary"], np.eye(8))
print("block * alpha =", np.round((result["block"] * 1.75).real, 3).tolist())
