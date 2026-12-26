"""Violate the CHSH inequality with a Bell pair.
The correlation sum reaches 2 sqrt(2), above the classical limit 2.
"""
import numpy as np
from sansqrit import CircuitIR, PauliSum
from sansqrit.quantum.primitives import expectation

zz = PauliSum.from_dict({"ZZ": 1.0})

def correlation(a, b):
    c = CircuitIR(2).h(0).cx(0, 1).ry(-a, 0).ry(-b, 1)
    return expectation(c, zz)

a0, a1, b0, b1 = 0.0, np.pi / 2, np.pi / 4, -np.pi / 4
s = correlation(a0, b0) + correlation(a0, b1) + correlation(a1, b0) - correlation(a1, b1)
assert np.isclose(s, 2 * np.sqrt(2))
print(round(s, 6))
