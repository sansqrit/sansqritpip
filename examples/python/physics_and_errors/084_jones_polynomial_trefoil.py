"""The Jones polynomial from braiding anyons.

For the trefoil knot the value matches the textbook polynomial t + t^3 - t^4 at a fifth root of unity.
"""
import numpy as np
from sansqrit.anyons_a36 import jones_value

t = np.exp(2j * np.pi / 5)
textbook = t + t ** 3 - t ** 4
by_anyons = jones_value([1, 1, 1], 2)
by_sum = jones_value([1, 1, 1], 2, method="sum")
assert abs(by_anyons - by_sum) < 1e-9
assert abs(by_anyons - textbook) < 1e-9
print("V(t) =", complex(np.round(by_anyons, 4)))
