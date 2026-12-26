"""Rebuild a two-qubit state from Pauli measurements.

The reconstructed matrix is a valid density matrix with high fidelity to the prepared state.
"""
import numpy as np
from sansqrit.quantum.advanced import state_tomography
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.information import fidelity

circuit = CircuitIR(2).ry(1.2, 0).cx(0, 1).rz(0.5, 1)
result = state_tomography(circuit, shots=2000, seed=3)
rho = result["density"]
assert abs(np.trace(rho) - 1) < 1e-9
assert np.linalg.eigvalsh(rho).min() > -1e-9
score = fidelity(circuit.statevector(), rho)
assert score > 0.98
print("fidelity:", round(float(score), 4))
