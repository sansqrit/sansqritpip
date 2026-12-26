"""Twirling turns a coherent over-rotation into random noise.

Averaged over random Pauli frames, the error channel of a CNOT becomes diagonal in the Pauli basis.
"""
import numpy as np
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.routing_a22 import pauli_twirl

circuit = CircuitIR(2).cx(0, 1)
cnot = circuit.unitary_matrix()
z = np.diag([1, -1])
error = np.cos(0.2) * np.eye(4) - 1j * np.sin(0.2) * np.kron(z, z)
paulis = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), z]
basis = [np.kron(a, b) for a in paulis for b in paulis]


def ptm(channel_unitaries):
    out = np.zeros((16, 16))
    for u in channel_unitaries:
        out += np.real([[np.trace(p @ u @ q @ u.conj().T) / 4 for q in basis] for p in basis])
    return out / len(channel_unitaries)


errors = {}
for seed in range(200):
    ops = list(pauli_twirl(circuit, seed=seed))
    k = next(i for i, op in enumerate(ops) if op.name == "CNOT")
    before, after = CircuitIR(2), CircuitIR(2)
    for op in ops[:k]:
        before.append(op.name, op.qubits)
    for op in ops[k + 1:]:
        after.append(op.name, op.qubits)
    frame = tuple((op.name, tuple(op.qubits)) for op in ops[:k])
    total = after.unitary_matrix() @ error @ cnot @ before.unitary_matrix()
    errors[frame] = total @ cnot.conj().T
assert len(errors) == 16
plain = ptm([error])
twirled = ptm(list(errors.values()))
off = lambda m: np.abs(m - np.diag(np.diag(m))).max()
assert off(plain) > 0.3 and off(twirled) < 1e-9
print("largest off-diagonal:", round(float(off(plain)), 3), "->", round(float(off(twirled)), 3))
