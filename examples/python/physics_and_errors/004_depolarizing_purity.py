"""Depolarizing noise shrinks the Bloch vector.

With X, Y or Z applied with probability p/3 each, the Bloch vector scales by 1 - 4p/3 and purity follows.
"""
import numpy as np
from sansqrit.density import DensityMatrixEngine

p = 0.3
engine = DensityMatrixEngine(1)
engine.apply("Ry", 0, params=(0.7,))
engine.depolarize(0, p)
rho = np.array([[engine.rho.get((i, j), 0) for j in range(2)] for i in range(2)])
shrink = 1 - 4 * p / 3
purity = np.trace(rho @ rho).real
assert abs(purity - (1 + shrink ** 2) / 2) < 1e-12
assert abs(np.trace(rho @ np.diag([1, -1])).real - shrink * np.cos(0.7)) < 1e-12
print("purity:", round(float(purity), 4))
