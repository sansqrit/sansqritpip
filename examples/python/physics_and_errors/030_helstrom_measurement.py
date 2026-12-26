"""Best possible discrimination of two quantum states.

The success probability matches the Helstrom formula and the returned measurement achieves it.
"""
import numpy as np
from sansqrit.quantum.info_a7 import helstrom

angle = 0.3
a = np.array([1, 0])
b = np.array([np.cos(angle), np.sin(angle)])
result = helstrom(a, b, 0.5)
want = 0.5 + 0.5 * np.sqrt(1 - np.dot(a, b) ** 2)
achieved = 0.5 * (a @ result["effect_a"] @ a) + 0.5 * (b @ result["effect_b"] @ b)
assert abs(result["success_probability"] - want) < 1e-9
assert abs(np.real(achieved) - want) < 1e-9
print("success probability:", round(float(want), 4))
