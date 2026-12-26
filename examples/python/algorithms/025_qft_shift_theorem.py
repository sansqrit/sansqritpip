"""Shifting the input only changes phases after a QFT.

This translation invariance is what makes period finding independent of the random offset.
"""
import numpy as np

from sansqrit.quantum import StatevectorSimulator, qft_circuit

rng = np.random.default_rng(25)
state = rng.normal(size=16)
state /= np.linalg.norm(state)
sim = StatevectorSimulator()
plain = sim.statevector(qft_circuit(4), state)
shifted = sim.statevector(qft_circuit(4), np.roll(state, 5))

assert np.allclose(np.abs(plain), np.abs(shifted))
assert np.allclose(shifted, plain * np.exp(2j * np.pi * 5 * np.arange(16) / 16))
print("same probabilities, phase step 2*pi*5/16 per index")
