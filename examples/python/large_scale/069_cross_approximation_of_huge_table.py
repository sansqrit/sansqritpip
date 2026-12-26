"""Sum all entries of a table with 10**20 entries from a few of them.

Structure used: the entry is a sum of its indices, which has rank 2.
"""
from sansqrit.lowrank_a35 import cross_train

shape = (10,) * 20
table = cross_train(lambda index: index.sum(axis=1).astype(float), shape)
exact_total = 20 * 4.5 * 10.0**20

assert abs(table.total() / exact_total - 1) < 1e-8
assert abs(table.at([9] * 20)[0] - 180) < 1e-6
assert table.calls < 200_000
assert max(table.ranks) <= 3
print("entries asked for:", table.calls)
