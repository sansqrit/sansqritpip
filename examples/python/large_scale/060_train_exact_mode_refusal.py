"""Limit: exact mode refuses a circuit that needs more bond than allowed.

Highly entangled states have no small tensor train.
"""
import numpy as np
from sansqrit.errors import ResourceLimitExceeded
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.structures_a29 import Train

rng = np.random.default_rng(1)
c = CircuitIR(12)
for _ in range(6):
    for q in range(12):
        c.ry(float(rng.uniform(0, 3)), q)
    for q in range(11):
        c.cx(q, q + 1)
try:
    Train.from_circuit(c, max_bond=4, exact=True)
    refused = False
except ResourceLimitExceeded:
    refused = True
full = Train.from_circuit(c, max_bond=64, exact=True)

assert refused
assert np.allclose(full.to_dense(), c.statevector())
print("bond needed:", full.report()["max_bond"])
