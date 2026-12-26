"""Report width, depth, T count and T depth of a circuit.
Parallel T gates raise the T count but not the T depth.
"""
from sansqrit import CircuitIR
from sansqrit.compiler_passes import resource_metrics

c = CircuitIR(3).t(0).t(1).t(2).cx(0, 1).tdg(1)
m = resource_metrics(c)

assert m["width"] == 3
assert m["t_count"] == 4
assert m["t_dependency_depth"] == 2
assert m["two_wire_gates"] == 1
print(m["gate_counts"])
