"""Second-order Trotter formulas converge faster than first-order ones.

Halving the step reduces the error by about 2 for order one and about 4 for order two.
"""
import numpy as np
from scipy.linalg import expm
from sansqrit.quantum.advanced import trotter_evolution
from sansqrit.quantum.observables import PauliSum

h = PauliSum(2, {"XI": 0.7, "IX": 0.7, "ZZ": 1.0})
exact = expm(-1j * h.to_matrix())


def error(steps, order):
    return np.linalg.norm(trotter_evolution(h, 1.0, steps=steps, order=order).unitary_matrix() - exact, 2)


first = error(16, 1) / error(32, 1)
second = error(16, 2) / error(32, 2)
assert 1.8 < first < 2.2
assert 3.7 < second < 4.3
print("error ratios:", round(float(first), 2), round(float(second), 2))
