"""Limit: too many T gates for an exact sum of stabilizer states.

The number of terms grows exponentially, so a typed error is raised.
"""
from sansqrit.errors import ResourceLimitExceeded
from sansqrit.magic_a33 import amplitudes, rank_terms
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(40)
for q in range(40):
    c.h(q).t(q).h(q)
size = rank_terms(c)
try:
    amplitudes(c, [0], max_terms=1024)
    refused = False
except ResourceLimitExceeded:
    refused = True

assert size["t_gates"] == 40 and size["terms"] > 1024
assert refused
print("terms needed:", size["terms"])
