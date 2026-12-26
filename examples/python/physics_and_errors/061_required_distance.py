"""How long a repetition code must be for a reliability target.

The answer is the smallest odd distance whose union bound over all operations meets the budget.
"""
from math import comb
from sansqrit.qec_a19 import repetition_distance

p, operations, target = 0.01, 10 ** 6, 1e-3
plan = repetition_distance(p, operations, target)


def failure(d):
    return sum(comb(d, k) * p ** k * (1 - p) ** (d - k) for k in range(d // 2 + 1, d + 1))


d = plan["distance"]
assert operations * failure(d) <= target < operations * failure(d - 2)
print("distance:", d, "bound:", plan["union_bound"])
