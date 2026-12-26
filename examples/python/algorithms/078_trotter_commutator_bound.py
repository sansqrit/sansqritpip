"""An error bound for Trotter circuits without simulating them.

The commutator bound must never be smaller than the true operator error.
"""
import numpy as np
from scipy.linalg import expm

from sansqrit.budget_a41 import trotter_bound
from sansqrit.quantum import PauliSum
from sansqrit.quantum.advanced import trotter_evolution

H = PauliSum(3, {"ZZI": 0.9, "IZZ": 0.9, "XII": 0.4, "IXI": 0.4, "IIX": 0.4})
exact = expm(-1j * 0.6 * H.to_matrix())
for order in (1, 2):
    for steps in (1, 4):
        actual = np.linalg.norm(trotter_evolution(H, 0.6, steps=steps, order=order).unitary_matrix() - exact, 2)
        bound = trotter_bound(H, 0.6, steps=steps, order=order)
        assert actual <= bound
        print("order %d, %d step(s): error %.4f <= bound %.4f" % (order, steps, actual, bound))
