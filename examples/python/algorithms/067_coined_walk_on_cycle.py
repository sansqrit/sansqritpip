"""A discrete quantum walk on a cycle, built from gates.

The circuit (coin plus controlled increments) is compared with the plain array recurrence.
"""
import numpy as np

from sansqrit.algorithms_a22 import coined_walk

result = coined_walk(3, 6, start=0)
p = result["probabilities"]

assert np.allclose(p, result["reference"])
assert np.isclose(p.sum(), 1.0)
assert np.allclose(p[1::2], 0)  # after an even number of steps only even sites
print("site probabilities:", np.round(p, 3).tolist())
