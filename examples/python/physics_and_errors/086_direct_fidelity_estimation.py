"""Estimate a fidelity without full tomography.

A few randomly chosen Pauli words are enough to find how close a noisy GHZ state is to the ideal one.
"""
import numpy as np
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.tomography_a34 import direct_fidelity

target = ghz_circuit(3).statevector()
noisy = 0.85 * np.outer(target, target.conj()) + 0.15 * np.eye(8) / 8
result = direct_fidelity(target, noisy, error=0.03, risk=0.05, seed=4)
truth = 0.85 + 0.15 / 8
assert abs(result["exact"] - truth) < 1e-9
assert abs(result["fidelity"] - truth) < result["within"]
assert result["settings"] <= result["all_settings"] == 63
print("estimate:", round(result["fidelity"], 3), "truth:", round(truth, 3))
