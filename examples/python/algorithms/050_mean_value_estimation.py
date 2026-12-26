"""Estimate an average of a function by amplitude estimation.

A distribution and a function in [0, 1] are loaded into amplitudes; the flag probability is the mean.
"""
import numpy as np

from sansqrit.algorithms_a22 import expectation_problem, iterative_amplitude

x = np.arange(16)
p = np.exp(-0.5 * ((x - 7.5) / 3) ** 2)
p /= p.sum()
g = np.sin(np.pi * x / 30) ** 2
exact = float(p @ g)

problem = expectation_problem(p, g)
result = iterative_amplitude(problem, epsilon=0.004, seed=50)

assert abs(problem.probability(0) - exact) < 1e-9
assert abs(result["estimate"] - exact) < 0.004
print("mean %.4f, estimate %.4f" % (exact, result["estimate"]))
