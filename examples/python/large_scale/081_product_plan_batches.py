"""One hundred value sets through one product plan in a single call.

Structure used: a fixed sparsity pattern.
"""
import numpy as np
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.product_a27 import ProductPlan

rng = np.random.default_rng(9)
a = SparseMatrix.from_entries((6, 6), {(i, (i + d) % 6): 1 for i in range(6) for d in (0, 2)})
plan = ProductPlan(a, a)
values = rng.normal(size=(100, a.nnz))
out = plan.values(values, values)

rows, cols = zip(*a.pattern)
dense = np.zeros((100, 6, 6))
dense[:, rows, cols] = values
squares = dense @ dense
assert out.shape == (100, len(plan.positions))
assert all(np.allclose(out[:, k], squares[:, i, j]) for k, (i, j) in enumerate(plan.positions))
print("batches:", out.shape[0], "entries each:", out.shape[1])
