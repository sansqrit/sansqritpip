"""Entanglement swapping links two qubits that never interacted.

A Bell measurement on the middle pair leaves qubits 0 and 3 in a Bell state.
"""
import numpy as np

from sansqrit.quantum.information import concurrence
from sansqrit.quantum.protocols import entanglement_swapping

result = entanglement_swapping()

assert np.isclose(result["bell_fidelity"], 1.0)
assert np.isclose(concurrence(result["remote_density"]), 1.0)
print("remote pair fidelity %.6f" % result["bell_fidelity"])
