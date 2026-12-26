"""Repeated weak dephasing compounds geometrically.

n rounds of the channel multiply the coherence by (1 - 2p) ** n, the behaviour behind T2 decay.
"""
import numpy as np
from sansqrit.dynamics_a8 import dephasing_channel

p, rounds = 0.02, 25
kraus = [np.asarray(k) for k in dephasing_channel(p)]
rho = np.full((2, 2), 0.5, complex)
for _ in range(rounds):
    rho = sum(k @ rho @ k.conj().T for k in kraus)
assert abs(rho[0, 1].real - 0.5 * (1 - 2 * p) ** rounds) < 1e-12
assert np.allclose(np.diag(rho), 0.5)
print("coherence after", rounds, "rounds:", round(float(rho[0, 1].real), 4))
