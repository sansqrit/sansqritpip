"""A 10 x 10 matrix folds with zero padding but keeps its own shape.

Structure used: the padding zeros are one shared empty block.
"""
import numpy as np
from sansqrit.matrix_engine import MatrixEngine

engine = MatrixEngine()
p = engine.fold(np.ones((10, 10), int))
q = p @ p

assert p.shape == (10, 10) and p.width == 4
assert p.nnz == 100
assert 16 * 16 - p.nnz == 156
assert q.shape == (10, 10)
assert q.entry(0, 0) == 10 and q.entry(9, 9) == 10
print("shape kept:", q.shape)
