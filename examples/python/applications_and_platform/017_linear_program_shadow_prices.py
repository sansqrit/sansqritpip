"""A production mix as a linear program, with its shadow prices.

Strong duality links the shadow prices to the objective.
"""
import numpy as np
import sansqrit as sq

A = [[1.0, 0.0], [0.0, 2.0], [3.0, 2.0]]
b = [4.0, 12.0, 18.0]
r = sq.run("optimization.linear_program", c=[3.0, 5.0], A_ub=A, b_ub=b, sense="max",
           names=["doors", "windows"])

x = r.solution["x"]
assert abs(x["doors"] - 2) < 1e-6 and abs(x["windows"] - 6) < 1e-6
duals = r.solution["duals"]
y = np.abs(np.array(list(duals.values()), dtype=float))
assert abs(y @ np.array(b) - r.objective) < 1e-6
assert np.all(np.array(A).T @ y >= np.array([3.0, 5.0]) - 1e-6)
print(x, y.tolist())
