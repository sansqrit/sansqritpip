"""A plan saved by one engine is loaded by the next.

Structure used: the same positions; plans hold no values.
"""
import numpy as np
from sansqrit.matrix_engine import FormulaStore, MatrixEngine, SparseMatrix

a = SparseMatrix.from_dense(np.eye(20) + np.eye(20, k=1))
first = MatrixEngine(plan_store=FormulaStore("plans.db"))
first.multiply(a, a)
twice = SparseMatrix.from_dense(2 * a.to_dense())
second = MatrixEngine(plan_store=FormulaStore("plans.db"))
result = second.multiply(twice, twice)

assert first.stats["persistent_misses"] == 1
assert second.stats["persistent_hits"] == 1
assert np.array_equal(result.to_dense(), twice.to_dense() @ twice.to_dense())
print("plan loaded from disk")
