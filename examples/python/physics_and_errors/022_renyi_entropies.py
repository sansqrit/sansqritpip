"""Renyi entropies decrease as the order grows.

Each value is checked against the direct formula on the eigenvalues.
"""
import numpy as np
from sansqrit.quantum.info_a7 import renyi_entropy

spectrum = np.array([0.5, 0.3, 0.15, 0.05])
rho = np.diag(spectrum)
values = [renyi_entropy(rho, a) for a in (0.5, 2, 3)]
want = [np.log2((spectrum ** a).sum()) / (1 - a) for a in (0.5, 2, 3)]
assert np.allclose(values, want)
assert values[0] > values[1] > values[2]
print([round(float(v), 4) for v in values])
