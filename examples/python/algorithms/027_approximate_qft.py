"""The approximate QFT drops the smallest rotations.

The operator error stays below the sum of the removed angles while gates are saved.
"""
import math

import numpy as np

from sansqrit.quantum import CircuitIR, qft_circuit

n = 7
exact = qft_circuit(n)
approx = CircuitIR(n)
dropped = []
for gate in exact:
    if gate.name == "CP" and abs(gate.params[0]) < math.pi / 8:
        dropped.append(abs(gate.params[0]))
    else:
        approx.append(gate.name, gate.qubits, gate.params)

error = np.linalg.norm(exact.unitary_matrix() - approx.unitary_matrix(), 2)

assert len(dropped) == len(exact) - len(approx) > 0
assert 0 < error <= sum(dropped)
print("removed %d gates, error %.3f <= %.3f" % (len(dropped), error, sum(dropped)))
