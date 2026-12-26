"""Success probability of Grover follows sin^2((2k+1) theta).

The simulated probability is compared with the textbook rotation angle for k = 0..8.
"""
import math

from sansqrit.quantum.textbook import grover_search

n, marked = 6, 45
theta = math.asin(1 / math.sqrt(2**n))
curve = []
for k in range(9):
    p = grover_search(n, marked, shots=1, seed=0, iterations=k).success_probability
    assert abs(p - math.sin((2 * k + 1) * theta) ** 2) < 1e-10
    curve.append(round(p, 3))

assert curve.index(max(curve)) == 6  # floor(pi/4 * sqrt(64))
print("probability by iteration:", curve)
