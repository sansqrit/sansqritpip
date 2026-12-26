"""One row of a 500-qubit circuit matrix from a formula.

Structure used: two local gates, so each row has two entries.
"""
import numpy as np
from sansqrit.expression_a31 import ExpressionGraph

g = ExpressionGraph()
h = g.gate(500, np.array([[1, 1], [1, -1]]) / 2**0.5, [0])
cnot = g.gate(500, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], [0, 499])
u = cnot @ h
row = g.row(u, 0)
row_of_one = g.row(u, 1 | 1 << 499)

assert set(row) == {0, 1}
assert all(abs(v - 2**-0.5) < 1e-12 for v in row.values())
assert set(row_of_one) == {0, 1}
assert abs(row_of_one[1] + 2**-0.5) < 1e-12
assert cnot @ h is u
print("entries in the row:", len(row))
