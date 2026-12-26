"""T gates on qubits that are not yet entangled do not enlarge the train.

Structure used: each rotation acts on a free site, so the bond stays 1.
"""
import math
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.stabilizer_train_a40 import StabilizerTrain

c = CircuitIR(100)
for q in range(100):
    c.h(q).t(q)
state = StabilizerTrain.from_circuit(c)
report = state.report()

assert report["free_rotations"] == 100
assert report["bond"] == 1
assert abs(state.expectation({42: "X"}) - math.cos(math.pi / 4)) < 1e-9
assert abs(state.expectation({42: "Y"}) - math.sin(math.pi / 4)) < 1e-9
print("free rotations:", report["free_rotations"])
