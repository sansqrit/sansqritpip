"""Too many Grover iterations make the answer less likely.

After about twice the optimal count the state has rotated past the target and success drops near zero.
"""
from sansqrit.quantum.textbook import grover_search

best = grover_search(7, 99, shots=200, seed=1)
twice = grover_search(7, 99, shots=200, seed=1, iterations=2 * best.details["iterations"] + 1)

assert best.details["iterations"] == 8
assert best.success_probability > 0.99
assert twice.success_probability < 0.05
print("optimal: %.4f, over-rotated: %.4f" % (best.success_probability, twice.success_probability))
