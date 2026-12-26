"""The CHSH value of a Bell pair reaches the Tsirelson bound.

With the standard measurement angles the value is 2 sqrt(2), above the classical limit of 2.
"""
import numpy as np
from sansqrit.quantum.circuit_ir import bell_circuit
from sansqrit.quantum.info_a7 import chsh

x = np.array([[0, 1], [1, 0]])
z = np.diag([1, -1])
settings = [z, x, (z + x) / np.sqrt(2), (z - x) / np.sqrt(2)]
result = chsh(bell_circuit().statevector(), settings)
assert abs(result["value"] - 2 * np.sqrt(2)) < 1e-9
assert result["violates_classical_bound"]
assert not chsh(np.array([1, 0, 0, 0]), settings)["violates_classical_bound"]
print("CHSH:", round(float(result["value"]), 4))
