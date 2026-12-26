"""Generalised amplitude damping drives any state to the thermal state.

Repeating the channel converges to the ground population it was built with.
"""
import numpy as np
from sansqrit.density import DensityMatrixEngine
from sansqrit.dynamics_a8 import thermal_channel

ground = 0.8
kraus = [tuple(np.asarray(k, complex).ravel()) for k in thermal_channel(0.25, ground)]
engine = DensityMatrixEngine(1)
engine.H(0)
for _ in range(120):
    engine.apply_kraus(0, kraus, "thermal")
probs = engine.probabilities()
assert abs(probs["0"] - ground) < 1e-9
assert abs(engine.rho.get((0, 1), 0)) < 1e-6
print("steady ground population:", round(probs["0"], 4))
