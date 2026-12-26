"""Simon's algorithm finds a hidden XOR period.

Samples orthogonal to the period are collected until Gaussian elimination over GF(2) has one solution.
"""
from sansqrit.quantum.textbook import simon

result = simon("11010", seed=8)

assert result.answer == "11010"
assert result.details["nullspace_dim"] == 1
assert result.details["samples"] >= 4  # n - 1 independent equations are needed
print("period", result.answer, "from", result.details["samples"], "non-zero samples")
