"""One entry of a product of four huge matrices without forming the product.

Structure used: uniform matrices of side 2**100. The product stays a formula.
"""
from sansqrit.matrix_engine import MatrixEngine

engine = MatrixEngine()
u = engine.folds(exact=True).uniform(100)
formula = engine.deferred(u, u, u, u)
entry = formula.entry(3, 2**99 + 1)

assert formula.shape == (2**100, 2**100)
assert entry == 2**300  # (2**100)**3 equal terms of 1
assert engine.fold_stats()["exact"]["multiply_misses"] == 0
assert formula.evaluate().entry(0, 0) == 2**300
print("entry = 2**300")
