"""Solve a linear system with a matrix whose off-diagonal blocks have low rank.

Structure used: an exponential kernel on ordered points has off-diagonal rank 1.
"""
import numpy as np
from sansqrit.lowrank_a35 import HSS

x = np.linspace(0, 4, 1024)
a = np.exp(-np.abs(x[:, None] - x[None, :])) + np.eye(1024)
form = HSS.of(a)
b = np.sin(x)
solution = form.solve(b)

assert form.rank <= 3
assert np.linalg.norm(a @ solution - b) < 1e-7 * np.linalg.norm(b)
assert np.allclose(form @ b, a @ b)
print("off-diagonal rank:", form.rank)
