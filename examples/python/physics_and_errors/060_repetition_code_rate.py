"""Sampled logical error rate against the binomial formula.

Majority vote fails only when more than half of the bits flip.
"""
from math import comb
from sansqrit.qec_a19 import repetition_benchmark

d, p = 7, 0.15
result = repetition_benchmark(d, p, trials=8000, seed=12)
exact = sum(comb(d, k) * p ** k * (1 - p) ** (d - k) for k in range(4, d + 1))
assert abs(result["exact_logical_rate"] - exact) < 1e-12
low, high = result["wilson95"]
assert low <= exact <= high
print("exact:", round(exact, 5), "sampled:", result["logical_rate"])
