"""A T gate on top of a 60-qubit Clifford state.

Structure used: one non-Clifford rotation keeps the tensor train small.
"""
import math
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.stabilizer_train_a40 import StabilizerTrain

c = ghz_circuit(60).t(0)
state = StabilizerTrain.from_circuit(c)
all_x = state.expectation({q: "X" for q in range(60)})

assert abs(all_x - math.cos(math.pi / 4)) < 1e-9
assert abs(state.expectation({0: "Z", 59: "Z"}) - 1) < 1e-9
assert state.report()["bond"] <= 2
print("X on every qubit:", round(float(all_x.real), 6))
