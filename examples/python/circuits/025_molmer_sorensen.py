"""The Molmer-Sorensen gate of trapped ions is RXX at a quarter turn.
From |00> it prepares (|00> - i|11>)/sqrt(2).
"""
import numpy as np
from sansqrit import QuantumEngine

a, b = QuantumEngine.create(2), QuantumEngine.create(2)
a.MS(0, 1)
b.RXX(0, 1, np.pi / 2)

for engine in (a, b):
    amps = engine.amplitudes()
    assert abs(amps[0] - 1 / np.sqrt(2)) < 1e-12
    assert abs(amps[3] + 1j / np.sqrt(2)) < 1e-12
print("MS = RXX(pi/2)")
