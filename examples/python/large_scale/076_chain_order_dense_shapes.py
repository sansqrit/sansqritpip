"""The order of a chain of rectangles changes the work a lot.

Structure used: shapes only; the chosen order is checked against NumPy.
"""
import numpy as np
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix

rng = np.random.default_rng(4)
shapes = [(100, 2), (2, 100), (100, 3)]
dense = [rng.integers(-3, 4, s) for s in shapes]
result, report = MatrixEngine().multiply_chain([SparseMatrix.from_dense(m) for m in dense])

assert np.array_equal(result.to_dense(), dense[0] @ dense[1] @ dense[2])
assert report["estimated_dense_scalar_products"] == 2 * 100 * 3 + 100 * 2 * 3
assert [s["range"] for s in report["steps"]] == [[1, 2], [0, 2]]
print("multiplications:", report["estimated_dense_scalar_products"])
