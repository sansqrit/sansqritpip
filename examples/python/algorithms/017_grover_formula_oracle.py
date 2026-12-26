"""Search for numbers that satisfy a formula.

The oracle circuit is compiled from the text of the question, and brute force confirms the solutions.
"""
from sansqrit.oracle_a40 import Oracle

oracle = Oracle("a + b = 9 && a < b", a=3, b=3)
result = oracle.search().probabilities()

solutions = {(a, b) for a in range(8) for b in range(8) if a + b == 9 and a < b}
best = {(row["a"], row["b"]) for row in result["best"][: len(solutions)]}

assert best == solutions == {(2, 7), (3, 6), (4, 5)}
assert result["success"] > 0.9
assert abs(result["success"] - result["expected"]) < 1e-9
print("solutions:", sorted(best), "success %.3f" % result["success"])
