"""The store remembers block products it has already computed.

Structure used: uniform matrix, one different block pair per level.
"""
from sansqrit.matrix_engine import MatrixEngine

engine = MatrixEngine()
u = engine.folds(exact=True).uniform(50)
first = u @ u
misses = engine.fold_stats()["exact"]["multiply_misses"]
hits = engine.fold_stats()["exact"]["multiply_hits"]
second = u @ u
stats = engine.fold_stats()["exact"]

assert misses == 50
assert stats["multiply_misses"] == misses
assert stats["multiply_hits"] > hits
assert first == second
print("block products computed once:", misses)
