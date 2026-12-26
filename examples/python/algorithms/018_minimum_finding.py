"""Durr-Hoyer minimum finding with repeated Grover searches.

Each round marks the items below the current best value until none remain.
"""
import random

from sansqrit.quantum.textbook import grover_search

values = [52, 87, 33, 91, 14, 76, 68, 45, 29, 99, 8, 61, 73, 37, 84, 56]
rng = random.Random(18)
best = 0
rounds = 0
while True:
    lower = [i for i, v in enumerate(values) if v < values[best]]
    if not lower:
        break
    found = grover_search(4, lower, shots=15, seed=rng.randrange(1000)).answer
    rounds += 1
    if values[found] < values[best]:
        best = found
    assert rounds < 50

assert values[best] == min(values)
print("minimum", values[best], "at index", best, "after", rounds, "searches")
