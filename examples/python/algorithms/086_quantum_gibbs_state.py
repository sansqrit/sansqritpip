"""Prepare a thermal state with a quantum circuit.

exp(-beta H / 2) acts on half of a maximally entangled state; the result matches exp(-beta H)/Z.
"""
import numpy as np
from scipy.linalg import expm

from sansqrit.algorithms_a36 import gibbs_state

H = np.array([[1.0, 0.4], [0.4, -0.5]])
result = gibbs_state(H, 1.5, precision=1e-4)
rho = expm(-1.5 * H)
rho /= np.trace(rho)

assert np.allclose(result["state"], rho, atol=1e-3)
assert abs(result["log_partition_function"] - np.log(np.trace(expm(-1.5 * H)).real)) < 1e-2
print("thermal energy %.4f, success probability %.3f" % (result["energy"], result["success_probability"]))
