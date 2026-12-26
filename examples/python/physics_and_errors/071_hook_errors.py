"""The order of the gates inside one check matters.

A fault on the helper qubit spreads to data qubits, and a bad order shortens the effective distance.
"""
from itertools import permutations
from sansqrit.qec_a22 import hook_analysis, rotated_surface

code = rotated_surface(3)
check = next(i for i, row in enumerate(code.hx) if row.sum() == 4)
support = [int(q) for q in code.hx[check].nonzero()[0]]
results = {order: hook_analysis(code, check, order) for order in permutations(support)}
reach = {r["faults_to_logical"] for r in results.values()}
assert reach == {2, 3}
assert all(r["largest_weight"] == 2 for r in results.values())
print("good orders:", sum(r["faults_to_logical"] == 3 for r in results.values()), "of", len(results))
