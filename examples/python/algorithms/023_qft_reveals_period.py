"""The QFT turns a period in the amplitudes into peaks.

A state with period 8 on 6 qubits transforms into equal peaks at multiples of 64/8, whatever the offset.
"""
import numpy as np

from sansqrit.quantum import StatevectorSimulator, qft_circuit

N, period, offset = 64, 8, 3
state = np.zeros(N)
state[offset::period] = 1

out = StatevectorSimulator().statevector(qft_circuit(6), state)
peaks = np.flatnonzero(np.abs(out) > 1e-9)

assert peaks.tolist() == list(range(0, N, N // period))
assert np.allclose(np.abs(out[peaks]) ** 2, 1 / period)
print("peaks at", peaks.tolist())
