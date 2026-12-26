"""Undo a known readout error on two qubits.

Inverting the tensor-product assignment matrix returns the ideal Bell distribution.
"""
import numpy as np
from sansqrit.quantum.advanced import mitigate_readout

one = np.array([[0.96, 0.07], [0.04, 0.93]])
two = np.array([[0.98, 0.05], [0.02, 0.95]])
assignment = np.kron(two, one)
ideal = np.array([0.5, 0, 0, 0.5])
result = mitigate_readout(assignment @ ideal, assignment)
assert np.allclose(result["probabilities"], ideal, atol=1e-10)
assert result["condition_number"] > 1
print(np.round(result["probabilities"], 4))
