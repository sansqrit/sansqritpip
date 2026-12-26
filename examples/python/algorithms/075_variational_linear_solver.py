"""A variational solver for A x = b.

A real Ry/CZ circuit is optimised until A|x> is parallel to |b>.
"""
import numpy as np

from sansqrit.evolution_a22 import variational_linear_solver
from sansqrit.quantum import PauliSum

A = PauliSum(2, {"II": 2.0, "ZI": 0.5, "IX": 0.4})
b = np.array([1.0, 2.0, 0.0, 1.0])
result = variational_linear_solver(A, b, layers=2, starts=3, seed=75)

assert result["converged"]
assert np.allclose(result["solution"], np.linalg.solve(A.to_matrix().real, b), atol=1e-2)
print("residual %.1e after %d cost evaluations" % (result["relative_residual"], result["resources"]["cost_evaluations"]))
