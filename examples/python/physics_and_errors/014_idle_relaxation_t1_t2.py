"""Idle noise built from T1 and T2 decays at exactly those rates.

After waiting dt the excited population is exp(-dt/T1) and the coherence is exp(-dt/T2).
"""
import numpy as np
from sansqrit.noise_a15 import idle_kraus

dt, t1, t2 = 3.0, 20.0, 12.0
kraus = [np.asarray(k) for k in idle_kraus(dt, t1, t2)]


def evolve(rho):
    return sum(k @ rho @ k.conj().T for k in kraus)


excited = evolve(np.diag([0.0, 1.0]))
plus = evolve(np.full((2, 2), 0.5))
assert abs(excited[1, 1].real - np.exp(-dt / t1)) < 1e-12
assert abs(2 * abs(plus[0, 1]) - np.exp(-dt / t2)) < 1e-12
print("population:", round(float(excited[1, 1].real), 4), "coherence:", round(float(2 * abs(plus[0, 1])), 4))
