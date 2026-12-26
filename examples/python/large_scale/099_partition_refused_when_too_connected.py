"""Limit: a circuit with many gates across the halves cannot be cut cheaply.

Each crossing gate multiplies the number of parts, so a typed error is raised.
"""
from sansqrit.errors import ResourceLimitExceeded
from sansqrit.partition_a31 import plan_partition
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(40)
for q in range(40):
    c.h(q)
for q in range(20):
    c.cz(q, q + 20)
try:
    plan_partition(c, groups=[range(20), range(20, 40)], max_slices=64, max_bytes=1 << 26)
    refused = False
except ResourceLimitExceeded:
    refused = True

assert refused
print("20 crossing gates: refused")
