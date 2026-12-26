"""Minimum-weight matching with unequal error rates.

The matching found has the same weight as the best of all 2^9 candidate corrections.
"""
from itertools import product
import numpy as np
from sansqrit.qec_a19 import boundary_matching

rng = np.random.default_rng(21)
n = 9
checks = np.zeros((n - 1, n), int)
for i in range(n - 1):
    checks[i, i:i + 2] = 1
weights = rng.uniform(0.5, 3.0, n)
candidates = np.array(list(product((0, 1), repeat=n)))
for _ in range(10):
    syndrome = checks @ rng.integers(0, 2, n) % 2
    fits = (candidates @ checks.T % 2 == syndrome).all(axis=1)
    best = (candidates[fits] @ weights).min()
    result = boundary_matching(checks, syndrome, weights)
    assert abs(result["weight"] - best) < 1e-9
print("matching is optimal")
