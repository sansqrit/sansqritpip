"""Bit-flip channel on a basis state.

Applying X with probability p to |0> leaves population p in |1>.
"""
from sansqrit.density import DensityMatrixEngine

p = 0.13
engine = DensityMatrixEngine(1)
engine.bit_flip(0, p)
probs = engine.probabilities()
assert abs(probs["1"] - p) < 1e-12
assert abs(probs["0"] - (1 - p)) < 1e-12
assert abs(engine.trace() - 1) < 1e-12
print("population in |1>:", round(probs["1"], 4))
