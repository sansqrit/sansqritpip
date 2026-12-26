"""Eigenphases of the Grover iterate are twice the rotation angle.

This is the fact behind amplitude estimation and quantum counting.
"""
import numpy as np

from sansqrit.algorithms_a22 import counting_problem

problem = counting_problem(3, [1, 4, 6])
theta = np.arcsin(np.sqrt(3 / 8))
Q = problem.grover().unitary_matrix()
phases = np.angle(np.linalg.eigvals(Q))

for target in (np.pi + 2 * theta, np.pi - 2 * theta):  # this Q carries a global sign
    assert np.min(np.abs(np.exp(1j * phases) - np.exp(1j * target))) < 1e-9
assert np.isclose(problem.probability(1), np.sin(3 * theta) ** 2)
print("eigenphases pi +- %.4f rad present" % (2 * theta))
