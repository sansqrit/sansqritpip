"""A qubit that emits into its environment.

The master equation gives exponential decay of the excited state and half that rate for coherence.
"""
import numpy as np
from sansqrit.science_a16 import lindblad_piecewise

gamma, time = 0.7, 1.5
lower = np.sqrt(gamma) * np.array([[0, 1], [0, 0]])
start = np.array([[0.4, 0.3], [0.3, 0.6]])
result = lindblad_piecewise(start, [(time, np.zeros((2, 2)), [lower])])
rho = result["density"]
assert abs(rho[1, 1].real - 0.6 * np.exp(-gamma * time)) < 1e-10
assert abs(rho[0, 1] - 0.3 * np.exp(-gamma * time / 2)) < 1e-10
assert abs(np.trace(rho) - 1) < 1e-10
print("excited population:", round(float(rho[1, 1].real), 4))
