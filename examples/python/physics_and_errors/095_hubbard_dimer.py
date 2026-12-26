"""Two electrons on two sites.

The half-filled ground energy of the Hubbard dimer is U/2 - sqrt(U^2/4 + 4 t^2).
"""
import math
import numpy as np
from sansqrit.fermion_a22 import chain, hubbard_model

t, u = 1.0, 4.0
matrix = hubbard_model(2, chain(2), hopping=t, interaction=u).to_matrix()
half = [k for k in range(16) if bin(k).count("1") == 2]
ground = np.linalg.eigvalsh(matrix[np.ix_(half, half)])[0]
assert abs(ground - (u / 2 - math.sqrt(u * u / 4 + 4 * t * t))) < 1e-9
print("ground energy:", round(float(ground), 6))
