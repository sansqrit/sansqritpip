"""Amplitude damping: energy decay and the slower decay of coherence.

The excited population scales by 1 - gamma and the coherence by sqrt(1 - gamma).
"""
import math
from sansqrit.density import DensityMatrixEngine

gamma = 0.36
excited = DensityMatrixEngine(1)
excited.X(0)
excited.amplitude_damping(0, gamma)
assert abs(excited.probabilities()["1"] - (1 - gamma)) < 1e-12

plus = DensityMatrixEngine(1)
plus.H(0)
plus.amplitude_damping(0, gamma)
assert abs(plus.rho[(0, 1)] - 0.5 * math.sqrt(1 - gamma)) < 1e-12
print("coherence:", round(abs(plus.rho[(0, 1)]), 4))
