"""Trotter error falls as 1/r at first order and 1/r^2 at second order.

Doubling the number of steps must halve, respectively quarter, the operator error.
"""
import numpy as np
from scipy.linalg import expm

from sansqrit.quantum import PauliSum
from sansqrit.quantum.advanced import trotter_evolution

H = PauliSum(2, {"ZZ": 1.0, "XI": 0.7, "IX": 0.7})
exact = expm(-1j * H.to_matrix())


def error(steps, order):
    u = trotter_evolution(H, 1.0, steps=steps, order=order).unitary_matrix()
    return np.linalg.norm(u - exact, 2)


first = error(16, 1) / error(32, 1)
second = error(16, 2) / error(32, 2)

assert abs(first - 2) < 0.1 and abs(second - 4) < 0.1
print("error ratios when steps double: %.2f and %.2f" % (first, second))
