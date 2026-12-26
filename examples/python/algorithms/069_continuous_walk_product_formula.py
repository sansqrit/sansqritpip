"""A continuous-time walk as a Trotter circuit.

The adjacency matrix of an 8-cycle is split into Pauli words and checked against the matrix exponential.
"""
import numpy as np

from sansqrit.algorithms_a22 import continuous_walk

n = 8
A = np.zeros((n, n))
for i in range(n):
    A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1

coarse = continuous_walk(A, 1.5, steps=4)
fine = continuous_walk(A, 1.5, steps=32)

assert fine["total_variation"] < 1e-3
assert fine["total_variation"] <= coarse["total_variation"]
print("error %.2e -> %.2e with %d Pauli terms" % (coarse["total_variation"], fine["total_variation"], fine["hamiltonian_terms"]))
