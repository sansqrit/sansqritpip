"""Add bit-flip noise with the density-matrix backend.
After noise with probability p, reading 1 from |0> happens with probability p.
"""
from sansqrit import DensityMatrixEngine

p = 0.15
engine = DensityMatrixEngine(1)
engine.bit_flip(0, p)
probabilities = engine.probabilities()

assert abs(probabilities["1"] - p) < 1e-12
assert abs(probabilities["0"] - (1 - p)) < 1e-12
assert abs(engine.trace() - 1) < 1e-12
print(probabilities)
