"""Multiply matrices whose side is 2**500.

Structure used: only a few stored entries; positions are Python integers.
"""
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix

side = 2**500
a = SparseMatrix.from_entries((side, side), {(0, side - 1): 2, (7, 12**100): 3j})
b = SparseMatrix.from_entries((side, side), {(side - 1, 5): 5, (12**100, side - 2): 1j, (1, 1): 9})
product = MatrixEngine().multiply(a, b)

assert product.shape == (side, side)
assert dict(((i, j), v) for i, j, v in product.entries) == {(0, 5): 10, (7, side - 2): -3}
assert product.nnz == 2
print("entries in the product:", product.nnz)
