"""The echoed cross-resonance gate of superconducting hardware is Hermitian and as entangling as CNOT.
Its matrix is rebuilt column by column; the operator Schmidt values are two equal ones, like a CNOT.
"""
import numpy as np
from sansqrit import QuantumEngine

u = np.zeros((4, 4), dtype=complex)
for column in range(4):
    engine = QuantumEngine.create(2)
    for q in range(2):
        if column >> q & 1:
            engine.X(q)
    engine.ECR(0, 1)
    for row, amp in engine.amplitudes().items():
        u[row, column] = amp

assert np.allclose(u, u.conj().T) and np.allclose(u @ u, np.eye(4))
reshuffled = u.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
values = np.linalg.svd(reshuffled, compute_uv=False)
assert np.allclose(values, [np.sqrt(2), np.sqrt(2), 0, 0])
print(values.round(6))
