"""The 15-to-1 protocol improves a noisy T state cubically.

The closed form is checked against a sum over all 32768 error patterns.
"""
from sansqrit.qec_a22 import distill_15_to_1, distill_enumeration

p = 0.01
formula = distill_15_to_1(p)
counted = distill_enumeration(p)
assert abs(formula["accept"] - counted["accept"]) < 1e-12
assert abs(formula["output_error"] - counted["output_error"]) < 1e-12
assert counted["harmful_patterns_by_weight"][:4] == [0, 0, 0, 35]
assert abs(formula["output_error"] / (35 * p ** 3) - 1) < 0.1
print("output error:", formula["output_error"])
