"""Canonical amplitude estimation of a one-qubit rotation.

With theta = pi*3/16 the answer lies on the grid of a 4-bit read-out and is exact.
"""
import math

from sansqrit.quantum import CircuitIR
from sansqrit.quantum.textbook import amplitude_estimation

theta = math.pi * 3 / 16
prepare = CircuitIR(1).ry(2 * theta, 0)
result = amplitude_estimation(prepare, lambda x: x == 1, n_eval=4, shots=200, seed=46)

assert math.isclose(result.details["exact_probability"], math.sin(theta) ** 2)
assert math.isclose(result.answer, math.sin(theta) ** 2)
print("amplitude %.6f" % result.answer)
