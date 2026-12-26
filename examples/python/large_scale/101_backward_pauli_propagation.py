"""Move the observable backwards through a 200-qubit circuit.

Structure used: a CNOT ladder keeps a single Pauli word a single word.
"""
import math
from sansqrit.heisenberg_a20 import observable_query
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.observables import PauliSum

c = CircuitIR(200).ry(0.9, 0)
for q in range(199):
    c.cx(q, q + 1)
result = observable_query(c, PauliSum.single(200, {199: "Z", 198: "Z"}))
far = observable_query(c, PauliSum.single(200, {199: "Z"}))

assert abs(result["expectation"] - 1) < 1e-12
assert abs(far["expectation"] - math.cos(0.9)) < 1e-12
assert far["discarded_l1_operator_bound"] == 0
print("values:", round(result["expectation"], 6), round(far["expectation"], 6))
