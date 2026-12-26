"""Order finding when the order is not a power of two.

The order of 2 modulo 21 is 6, so readings are inexact and continued fractions recover the denominator.
"""
from fractions import Fraction

import numpy as np

from sansqrit.quantum.textbook import phase_estimation

N, a = 21, 2
U = np.zeros((32, 32))
for x in range(32):
    U[(a * x) % N if x < N else x, x] = 1
one = np.eye(32)[1]

counts = phase_estimation(U, one, n_counting=7, shots=60, seed=43).counts
ranked = sorted(counts, key=counts.get, reverse=True)
denominators = [Fraction(int(bits, 2), 128).limit_denominator(N).denominator for bits in ranked]
order = 1
for d in denominators:  # most frequent readings first: combine until a^order = 1
    if pow(a, order, N) == 1:
        break
    order = int(np.lcm(order, d))

assert pow(a, order, N) == 1
assert all(pow(a, k, N) != 1 for k in range(1, order))
print("order of", a, "mod", N, "is", order)
