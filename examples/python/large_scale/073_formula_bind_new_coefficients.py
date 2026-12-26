"""Feed raw value arrays into a plan, zeros included.

Structure used: fixed positions; the output positions never change.
"""
import numpy as np
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix

a = SparseMatrix.from_entries((2, 2), {(0, 0): 1, (0, 1): 1})
b = SparseMatrix.from_entries((2, 2), {(0, 0): 1, (1, 0): 1})
plan = MatrixEngine().plan(a, b)
where, values = plan.bind_values([3, 4], [5, 6])
where2, cancelled = plan.bind_values([1, 1], [1, -1])
_, zero = plan.bind_values([0, 0], [5, 6])

assert where == where2 == ((0, 0),)
assert values[0] == 3 * 5 + 4 * 6
assert cancelled[0] == 0 and zero[0] == 0
assert np.iscomplexobj(values)
print("value at (0, 0):", values[0].real)
