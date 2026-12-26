"""Drive and decay reach a balance.

The long-time excited population follows the optical Bloch formula and never exceeds one half.
"""
import numpy as np
from sansqrit.science_a16 import lindblad_piecewise

omega, delta, gamma = 1.3, 0.4, 0.9
x = np.array([[0, 1], [1, 0]])
h = omega / 2 * x + delta * np.diag([0, 1])
lower = np.sqrt(gamma) * np.array([[0, 1], [0, 0]])
rho = lindblad_piecewise(np.diag([1.0, 0.0]), [(60.0, h, [lower])])["density"]
want = (omega ** 2 / 4) / (delta ** 2 + gamma ** 2 / 4 + omega ** 2 / 2)
assert abs(rho[1, 1].real - want) < 1e-9
assert want < 0.5
print("steady excited population:", round(float(want), 4))
