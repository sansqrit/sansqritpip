"""Ry(theta) sets the probability of reading 1 to sin^2(theta/2).
Checks the Born rule on several angles.
"""
import numpy as np
from sansqrit import CircuitIR

for theta in np.linspace(0.1, 3.0, 7):
    p = CircuitIR(1).ry(theta, 0).probabilities()
    assert np.isclose(p.get("1", 0.0), np.sin(theta / 2) ** 2)
    assert np.isclose(sum(p.values()), 1.0)
print("probabilities follow sin^2(theta/2)")
