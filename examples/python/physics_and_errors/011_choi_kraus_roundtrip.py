"""Convert Kraus operators to a Choi matrix and back.

The recovered operators differ from the originals but give the same channel on any input.
"""
import numpy as np
from sansqrit.quantum.information import apply_channel, choi_to_kraus, kraus_to_choi

p = 0.25
kraus = [np.sqrt(1 - p) * np.eye(2), np.sqrt(p) * np.diag([1, -1])]
choi = kraus_to_choi(kraus)
recovered = choi_to_kraus(choi)
rho = np.array([[0.7, 0.3j], [-0.3j, 0.3]])
assert np.allclose(apply_channel(rho, recovered), apply_channel(rho, kraus))
assert np.linalg.matrix_rank(choi, tol=1e-9) == len(kraus)
print("Kraus rank:", len(recovered))
