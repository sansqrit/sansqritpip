"""Build a circuit that prepares a given amplitude vector.
The target is loaded from a normalised ramp with alternating signs.
"""
import numpy as np
from sansqrit import prepare_state

target = np.arange(1, 17) * (-1.0) ** np.arange(16)
target = target / np.linalg.norm(target)
circuit, report = prepare_state(target)
got = circuit.statevector()

assert abs(np.vdot(target, got)) > 1 - 1e-9
assert circuit.n_qubits == 4
print(circuit.count_ops())
