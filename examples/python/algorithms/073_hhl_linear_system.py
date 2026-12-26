"""The HHL algorithm on a 2x2 system, gate by gate.

Phase estimation, a controlled rotation and uncomputation give the normalised solution of A x = b.
"""
import numpy as np

from sansqrit.quantum.algorithms_a7 import hhl_demo

A = np.array([[0.375, 0.125], [0.125, 0.375]])  # eigenvalues 1/4 and 1/2
b = np.array([1.0, 0.0])
result = hhl_demo(A, b, phase_bits=2)

x = np.linalg.solve(A, b)
assert np.isclose(abs(np.vdot(x / np.linalg.norm(x), result["solution"])), 1.0)
assert result["fidelity"] > 1 - 1e-9
print("fidelity %.8f, success probability %.3f" % (result["fidelity"], result["success_probability"]))
