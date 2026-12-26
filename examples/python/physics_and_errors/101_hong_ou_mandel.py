"""Two identical photons leave a balanced beam splitter together.

The coincidence amplitude cancels exactly, unlike for distinguishable particles.
"""
import numpy as np
from sansqrit.light_a33 import photon_amplitude

splitter = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
coincidence = abs(photon_amplitude(splitter, (1, 1), (1, 1))) ** 2
bunched = [abs(photon_amplitude(splitter, (1, 1), out)) ** 2 for out in ((2, 0), (0, 2))]
classical = sum(abs(splitter[a, 0] * splitter[b, 1]) ** 2 for a, b in ((0, 1), (1, 0)))
assert coincidence < 1e-12
assert np.allclose(bunched, [0.5, 0.5])
assert abs(classical - 0.5) < 1e-12
print("coincidences: quantum", round(coincidence, 6), "classical", round(float(classical), 3))
