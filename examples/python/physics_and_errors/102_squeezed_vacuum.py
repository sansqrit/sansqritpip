"""Squeezing creates photons in pairs.

Only even photon numbers appear and the mean number is sinh^2(r).
"""
import numpy as np
from sansqrit.qudit_a8 import annihilation, squeezing

r, cutoff = 0.6, 60
state = squeezing(cutoff, r)[:, 0]
probs = np.abs(state) ** 2
a = annihilation(cutoff)
x = (a + a.conj().T) / np.sqrt(2)
assert probs[1::2].max() < 1e-20
assert abs(probs @ np.arange(cutoff) - np.sinh(r) ** 2) < 1e-9
variance = np.vdot(x @ state, x @ state).real
assert abs(variance - 0.5 * np.exp(-2 * r)) < 1e-9
print("mean photons:", round(float(probs @ np.arange(cutoff)), 4), "x variance:", round(float(variance), 4))
