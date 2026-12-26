"""Estimate an expectation value from shots and report the standard error.
The exact value cos(theta) lies within five standard errors.
"""
import numpy as np
from sansqrit import CircuitIR, Estimator, PauliSum

c = CircuitIR(1).ry(0.9, 0)
z = PauliSum.from_dict({"Z": 1.0})
exact = Estimator().run(c, z)
sampled = Estimator(seed=17).run(c, z, shots=4000)

assert exact.exact and exact.std_errors == [0.0]
assert np.isclose(exact.values[0], np.cos(0.9))
assert sampled.std_errors[0] > 0
assert abs(sampled.values[0] - np.cos(0.9)) < 5 * sampled.std_errors[0]
print(sampled.values[0], "+/-", round(sampled.std_errors[0], 4))
