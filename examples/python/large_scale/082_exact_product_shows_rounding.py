"""Compare a floating point product with exact fractions.

Structure used: doubles are fractions, so the exact sum is well defined.
"""
from fractions import Fraction
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix
from sansqrit.product_a27 import exact_product, product_error

row = SparseMatrix.from_entries((1, 3), {(0, 0): 1e16, (0, 1): 1.0, (0, 2): -1e16})
column = SparseMatrix.from_entries((3, 1), {(0, 0): 1.0, (1, 0): 1.0, (2, 0): 1.0})
exact = exact_product(row, column)[0, 0]
rounded = MatrixEngine().multiply(row, column)
error = product_error(row, column, rounded)

assert exact == (Fraction(1), Fraction(0))
assert (1e16 + 1.0) - 1e16 != 1.0  # adding left to right loses the 1
assert error["bound_used"] <= 1
print("exact value:", exact[0], "floating point:", [v for _, _, v in rounded.entries])
