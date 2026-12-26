"""Model energy relaxation with amplitude damping.
The excited population decays as (1 - gamma)^k over k steps.
"""
from sansqrit import DensityMatrixEngine

gamma, steps = 0.2, 5
engine = DensityMatrixEngine(1)
engine.X(0)
for _ in range(steps):
    engine.amplitude_damping(0, gamma)

assert abs(engine.probabilities()["1"] - (1 - gamma) ** steps) < 1e-12
assert abs(engine.trace() - 1) < 1e-12
print(round(engine.probabilities()["1"], 5))
