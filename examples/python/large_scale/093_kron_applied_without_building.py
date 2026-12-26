"""Apply a tensor product of 14 matrices to a vector without forming it.

Structure used: the operator stays a formula of 2 x 2 pieces.
"""
import numpy as np
from sansqrit.matrix_a9 import kron, matrix
from sansqrit.matrix_engine import MatrixEngine

h = np.array([[1, 1], [1, -1]]) / 2**0.5
operator = matrix(h)
for _ in range(13):
    operator = kron(operator, matrix(h))
v = np.zeros(2**14)
v[0] = 1
result, report = MatrixEngine().apply_expression(operator, v)

assert np.allclose(result, 2**-7)
assert report["dense_composite_entries"] == 4**14
assert report["work_estimate"] < 4**14 / 100
print("work:", report["work_estimate"], "instead of", 4**14)
