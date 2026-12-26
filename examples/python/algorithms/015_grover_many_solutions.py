"""Grover with several marked items.

The optimal number of rounds shrinks like sqrt(N/M), and the answers are sampled about equally often.
"""
from sansqrit.quantum.textbook import grover_search

marked = [3, 17, 40, 62]
result = grover_search(6, marked, shots=4000, seed=15)
hits = {m: result.counts.get(format(m, "06b"), 0) for m in marked}

assert result.details["iterations"] == 3  # floor(pi/4 * sqrt(64/4))
assert result.success_probability > 0.96
assert all(800 < c < 1100 for c in hits.values())
print("shots per solution:", hits)
