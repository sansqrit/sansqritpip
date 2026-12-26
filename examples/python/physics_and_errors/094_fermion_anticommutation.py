"""Jordan-Wigner operators obey the fermion algebra.

Annihilators on different modes anticommute and the number operator counts occupied modes.
"""
import numpy as np
from sansqrit.science_a9 import jordan_wigner

n = 4
a = [jordan_wigner(n, k) for k in range(n)]
for i in range(n):
    for j in range(n):
        assert np.allclose(a[i] @ a[j] + a[j] @ a[i], 0)
        assert np.allclose(a[i] @ a[j].conj().T + a[j].conj().T @ a[i], np.eye(16) * (i == j))
number = sum(m.conj().T @ m for m in a)
assert np.allclose(np.diag(number), [bin(k).count("1") for k in range(16)])
print("canonical anticommutation relations hold for", n, "modes")
