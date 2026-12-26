"""Approximate a rotation using only Clifford and T gates.
The measured error stays within the bound the report states, which is within the requested tolerance.
"""
from sansqrit import CircuitIR, lower_clifford_t
from sansqrit.synthesis_a22 import phase_distance, t_depth

c = CircuitIR(1).rz(0.7, 0)
lowered, report = lower_clifford_t(c, epsilon=0.02)

assert {i.name for i in lowered} <= {"H", "S", "Sdg", "T", "Tdg", "X", "Y", "Z"}
error = phase_distance(lowered.unitary_matrix(), c.unitary_matrix())
assert 0 < error <= report["error_bound"] + 1e-12 <= 0.02 + 1e-12
assert report["t_count"] == sum(i.name in ("T", "Tdg") for i in lowered)
print(len(lowered), "gates, T depth", t_depth(lowered))
