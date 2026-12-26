"""QFT on the QuantumEngine compared with NumPy's FFT.

The engine lists the highest qubit first, and the quantum transform is the unitary inverse FFT.
"""
import numpy as np

from sansqrit import QuantumEngine
from sansqrit.algorithms import iqft, qft

engine = QuantumEngine.create(4, seed=30, use_lookup=False)
engine.X(0)
engine.H(2)
before = np.array([engine.amplitudes().get(i, 0) for i in range(16)])

qft(engine, [3, 2, 1, 0])
after = np.array([engine.amplitudes().get(i, 0) for i in range(16)])
assert np.allclose(after, np.fft.ifft(before, norm="ortho"))

iqft(engine, [3, 2, 1, 0])
restored = np.array([engine.amplitudes().get(i, 0) for i in range(16)])
assert np.allclose(restored, before)
print("engine QFT agrees with numpy.fft")
