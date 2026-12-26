"""The multiplication recipe is built once for one sparsity pattern.

Structure used: the same positions with different values.
"""
import numpy as np
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix

rng = np.random.default_rng(3)
mask = rng.random((30, 30)) < 0.1
engine = MatrixEngine()
for turn in range(5):
    x, y = rng.integers(1, 9, mask.shape) * mask, rng.integers(1, 9, mask.shape) * mask.T
    got = engine.multiply(SparseMatrix.from_dense(x), SparseMatrix.from_dense(y))
    assert np.array_equal(got.to_dense(), x @ y)

assert engine.stats["plan_misses"] == 1
assert engine.stats["plan_hits"] == 4
print("plans built:", engine.stats["plan_misses"], "reused:", engine.stats["plan_hits"])
