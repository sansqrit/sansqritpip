"""QAOA for the maximum cut of a graph.

The best sampled bit string is compared with the brute-force optimum.
"""
from itertools import product

from sansqrit.quantum import qaoa_maxcut

edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 3)]
result = qaoa_maxcut(5, edges, p=1, seed=97, restarts=2, maxiter=80)


def cut(bits):  # node 0 is the right-most character
    return sum(bits[-1 - a] != bits[-1 - b] for a, b in edges)


best = max(cut("".join(b)) for b in product("01", repeat=5))
assert cut(result.best_bitstring) == best == -result.best_cost
assert -result.expected_cost > len(edges) / 2  # better than random guessing
print("cut", cut(result.best_bitstring), "with", result.best_bitstring)
