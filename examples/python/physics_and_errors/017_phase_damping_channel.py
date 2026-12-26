"""Phase damping removes coherence while keeping energy.

With probability p the qubit is dephased completely, so the off-diagonal element scales by 1 - p.
"""
import numpy as np
from sansqrit.quantum.info_a7 import phase_damping
from sansqrit.quantum.information import apply_channel

p = 0.51
rho = np.array([[0.25, 0.4], [0.4, 0.75]])
out = apply_channel(rho, phase_damping(p))
assert np.allclose(np.diag(out), [0.25, 0.75])
assert np.isclose(abs(out[0, 1]), 0.4 * (1 - p))
print("coherence:", round(float(abs(out[0, 1])), 4))
