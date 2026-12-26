"""A function at 2**30 points as a quantized tensor train.

Structure used: an exponential has rank 1 in binary digits.
"""
import numpy as np
from sansqrit.lowrank_a35 import digits, function_train

t = function_train(lambda x: np.exp(-x), 0.0, 1.0, 30)
places = [0, 123456789, 2**30 - 1]
values = t.at(digits(places, 30))
reference = np.exp(-np.array(places) / 2**30)
step_sum = (1 - np.exp(-1)) / (1 - np.exp(-(2.0**-30)))

assert np.allclose(values, reference)
assert abs(t.total() / step_sum - 1) < 1e-8
assert max(t.ranks) == 1
print("2**30 points, asked for:", t.calls)
