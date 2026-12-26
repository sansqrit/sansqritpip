"""The integral behind Gaussian-orbital chemistry.

The Boys function from the recursion agrees with direct numerical integration.
"""
import numpy as np
from scipy.integrate import quad
from sansqrit.gaussian_a38 import boys

points = np.array([0.0, 0.5, 3.0, 25.0])
values = boys(4, points)
for n in range(5):
    for k, x in enumerate(points):
        reference = quad(lambda t: t ** (2 * n) * np.exp(-x * t * t), 0, 1, epsabs=1e-13)[0]
        assert abs(values[n, k] - reference) < 1e-10
print("F0(3) =", round(float(values[0, 2]), 8))
