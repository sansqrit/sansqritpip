"""Solve a linear system with the quantum singular value transformation.

An odd polynomial close to 1/x is applied to a block encoding of the matrix.
"""
import numpy as np

from sansqrit.algorithms_a22 import solve_linear_qsvt

A = np.array([[0.8, 0.3], [0.1, 0.6]])
b = np.array([1.0, -2.0])
result = solve_linear_qsvt(A, b, condition=2.0, precision=0.02)

exact = np.linalg.solve(A, b)
assert np.linalg.norm(result["solution"] - exact) / np.linalg.norm(exact) < 0.02
print("x =", np.round(result["solution"].real, 3).tolist(), "with", result["queries"], "queries")
