"""Product of two uniform matrices of side 2**100.

Structure used: all entries are equal, so each level needs one block. A general
matrix of this size cannot be stored by any method.
"""
from sansqrit.matrix_engine import MatrixEngine

engine = MatrixEngine()
store = engine.folds(exact=True)
u = store.uniform(100)
p = u @ u

assert p.shape == (2**100, 2**100)
assert p.entry(12345, 2**99) == 2**100  # every entry is a sum of 2**100 ones
assert p.node_count == 100
assert p.nnz == 4**100
print("nodes:", p.node_count)
