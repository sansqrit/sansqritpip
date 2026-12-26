"""Many local mean values of a 200-qubit state.

Structure used: the parts left and right of an observable are reused.
"""
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.reuse_a35 import LocalMeans
from sansqrit.structures_a29 import Train

means = LocalMeans(Train.from_circuit(ghz_circuit(200)))
pairs = [means.mean({q: "Z", q + 1: "Z"}) for q in range(199)]
singles = [means.mean({q: "Z"}) for q in range(200)]

assert all(abs(v - 1) < 1e-9 for v in pairs)
assert all(abs(v) < 1e-9 for v in singles)
assert abs(means.mean({0: "Z", 199: "Z"}) - 1) < 1e-9
print("neighbour correlations:", len(pairs))
