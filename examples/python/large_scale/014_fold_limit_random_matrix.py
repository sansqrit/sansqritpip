"""Limit: folding cannot help a matrix without repeated blocks.

A random matrix needs a node for almost every block, so a small node budget
raises a typed error.
"""
import numpy as np
from sansqrit.errors import ResourceLimitExceeded
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix

engine = MatrixEngine(max_fold_nodes=200)
noise = SparseMatrix.from_dense(np.random.default_rng(0).normal(size=(64, 64)))
try:
    engine.multiply_adaptive(noise, noise, method="folded")
    message = ""
except ResourceLimitExceeded as error:
    message = str(error)

assert message
assert noise.nnz == 4096
print("refused:", message[:50])
