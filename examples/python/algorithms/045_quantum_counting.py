"""Quantum counting estimates how many items are marked.

Phase estimation of the Grover iterate gives the rotation angle and therefore the count.
"""
import numpy as np

from sansqrit.quantum.textbook import quantum_counting

marked = [3, 5, 8, 13, 21]
result = quantum_counting(5, marked, n_eval=7, shots=500, seed=45)

assert result.answer == len(marked)
assert np.isclose(result.details["true_count"], 5)
print("estimated %.2f marked items" % result.details["estimated_count_real"])
