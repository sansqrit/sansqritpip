"""Negativity from the partial transpose.

For a Werner state only one eigenvalue turns negative, giving max(0, (3p - 1) / 4).
"""
import numpy as np
from sansqrit.quantum.info_a7 import logarithmic_negativity
from sansqrit.quantum.information import negativity

bell = np.array([0, 1, -1, 0]) / np.sqrt(2)
p = 0.7
rho = p * np.outer(bell, bell) + (1 - p) * np.eye(4) / 4
value = negativity(rho, [0])
assert abs(value - (3 * p - 1) / 4) < 1e-9
assert abs(logarithmic_negativity(rho, [0]) - np.log2(2 * value + 1)) < 1e-9
print("negativity:", round(float(value), 4))
