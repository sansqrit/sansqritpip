"""Concurrence of Werner states vanishes below p = 1/3.

The computed values follow the closed form max(0, (3p - 1) / 2).
"""
import numpy as np
from sansqrit.quantum.information import concurrence

bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
for p in (0.1, 0.33, 0.6, 1.0):
    rho = p * np.outer(bell, bell) + (1 - p) * np.eye(4) / 4
    assert abs(concurrence(rho) - max(0.0, (3 * p - 1) / 2)) < 1e-7
print("separable for p <= 1/3")
