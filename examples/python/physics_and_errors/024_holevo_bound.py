"""Two non-orthogonal states carry less than one bit.

For |0> and |+> sent equally often the Holevo quantity is the entropy of the average state.
"""
import numpy as np
from sansqrit.quantum.info_a7 import holevo

zero = np.array([1, 0])
plus = np.array([1, 1]) / np.sqrt(2)
chi = holevo([zero, plus], [0.5, 0.5])
top = 0.5 + 0.5 / np.sqrt(2)
want = -top * np.log2(top) - (1 - top) * np.log2(1 - top)
assert abs(chi - want) < 1e-9
assert chi < 1
print("Holevo information:", round(float(chi), 4), "bits")
