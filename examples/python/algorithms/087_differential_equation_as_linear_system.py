"""Solve a differential equation as one linear system over all times.

The quantum solver handles the trapezoidal-rule system for exponential decay towards a source term.
"""
import numpy as np

from sansqrit.algorithms_a36 import solve_ode

A = [[-1.0, 0.0], [0.0, -0.5]]
b = [1.0, 0.0]
x0 = [0.0, 1.0]
result = solve_ode(A, b, x0, time=1.0, steps=3, precision=0.01)
exact = np.array([1 - np.exp(-1.0), np.exp(-0.5)])

assert np.allclose(result["reference"], exact)
assert np.linalg.norm(result["final"] - exact) < 0.05
print("x(1) =", np.round(result["final"].real, 3).tolist(), "exact", np.round(exact, 3).tolist())
