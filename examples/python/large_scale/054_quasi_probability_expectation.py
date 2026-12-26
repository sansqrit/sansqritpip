"""Estimate a mean value on 60 qubits by sampling Pauli paths.

Structure used: few rotations. The estimate has a stated confidence interval.
"""
import math
from sansqrit.magic_a33 import quasi_expectation
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(60)
for q in range(3):
    c.ry(0.3, q)
word = "I" * 57 + "ZZZ"  # qubit 0 on the right
result = quasi_expectation(c, word, samples=20_000, seed=4)
exact = math.cos(0.3) ** 3
low, high = result["interval"]

assert low <= exact <= high
assert abs(result["mean"] - exact) < 0.05
print("estimate:", round(result["mean"], 3), "exact:", round(exact, 3))
