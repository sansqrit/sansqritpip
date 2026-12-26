"""A matrix of ones folds into one block per level.

Structure used: every quadrant of the matrix equals every other quadrant.
"""
import numpy as np
from sansqrit.matrix_engine import MatrixEngine

engine = MatrixEngine()
ones = engine.fold(np.ones((64, 64), int))
square = ones @ ones

assert ones.node_count == 6
assert ones.nnz == 64 * 64
assert square.entry(0, 0) == 64 and square.entry(63, 17) == 64
print("levels stored:", ones.node_count, "entry of the square:", 64)
