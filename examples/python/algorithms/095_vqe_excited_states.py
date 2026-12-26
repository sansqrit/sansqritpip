"""Variational quantum deflation finds excited states.

Each new state is penalised for overlapping with the ones found before.
"""
import numpy as np

from sansqrit.quantum import PauliSum, hardware_efficient_ansatz
from sansqrit.quantum.research_algorithms import vqd

H = PauliSum(1, {"Z": 1.0, "X": 0.5})
result = vqd(H, hardware_efficient_ansatz(1, 1), states=2, penalty=5.0, seed=95)

energies = [s["energy"] for s in result["states"]]
assert np.allclose(energies, [-np.sqrt(1.25), np.sqrt(1.25)], atol=1e-6)
assert result["states"][1]["overlaps"][0] < 1e-8
print("levels:", np.round(energies, 6).tolist())
