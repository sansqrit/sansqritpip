"""Phase estimation on the qubitization walk.

The walk has eigenphases arccos(E/alpha), so reading a phase gives an energy without Trotter error.
"""
import numpy as np

from sansqrit.algorithms_a22 import qubitized_energy
from sansqrit.quantum import PauliSum

H = PauliSum(1, {"Z": 0.5, "X": 0.5})
energies, vectors = np.linalg.eigh(H.to_matrix())
result = qubitized_energy(H, 5, vectors[:, 1])

assert abs(result["energy"] - energies[1]) <= result["resolution"]
assert np.isclose(result["energy"], 1 / np.sqrt(2), atol=1e-9)  # exactly on the grid
print("energy %.6f, exact %.6f, %d walk steps" % (result["energy"], energies[1], result["walk_queries"]))
