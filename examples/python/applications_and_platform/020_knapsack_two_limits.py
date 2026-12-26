"""Choosing equipment under a weight and a volume limit at once.

Every subset is tried to confirm the chosen one is best.
"""
import itertools

import sansqrit as sq

values = [10, 13, 7, 8, 6]
weights = [[5, 6, 3, 4, 2], [2, 7, 4, 1, 3]]
limits = [11, 9]
r = sq.run("optimization.knapsack", values=values, weights=weights, capacity=limits,
           names=["tent", "stove", "rope", "lamp", "map"])

best = 0
for pick in itertools.product((0, 1), repeat=5):
    if all(sum(w * p for w, p in zip(row, pick)) <= cap for row, cap in zip(weights, limits)):
        best = max(best, sum(v * p for v, p in zip(values, pick)))
assert r.solution["value"] == best
assert all(load <= cap for load, cap in zip(r.solution["load"], limits))
print(r.solution["selected"], best)
