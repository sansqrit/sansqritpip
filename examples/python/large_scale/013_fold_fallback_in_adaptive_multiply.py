"""The adaptive multiply folds when the other methods are over budget.

Structure used: all ones. With a byte and term budget this small, the dense,
compressed-row and formula methods are all refused.
"""
import numpy as np
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix

engine = MatrixEngine(max_terms=100)
ones = SparseMatrix.from_dense(np.ones((64, 64)))
product, method = engine.multiply_adaptive(ones, ones, max_bytes=1024)

assert method == "folded"
assert product.entry(0, 0) == 64 and product.entry(63, 63) == 64
assert product.node_count == 6
print("method used:", method)
