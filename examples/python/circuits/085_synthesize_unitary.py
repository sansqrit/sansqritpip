"""Turn an arbitrary 3-qubit unitary matrix into gates.
The synthesised circuit reproduces the random target matrix.
"""
import numpy as np
from sansqrit import synthesize_unitary

rng = np.random.default_rng(5)
target, _ = np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))
circuit, report = synthesize_unitary(target)

assert np.allclose(circuit.unitary_matrix(), target, atol=1e-7)
assert all(len(i.qubits) <= 2 for i in circuit)
print(len(circuit), "gates")
