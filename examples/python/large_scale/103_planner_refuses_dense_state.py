"""Limit: no engine can list the 2**100 amplitudes of a state.

The planner raises a typed error before any memory is used.
"""
from sansqrit.errors import ResourceLimitExceeded
from sansqrit.planner_a31 import plan_execution
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(100)
for q in range(100):
    c.h(q).t(q)
try:
    plan_execution(c, "state", max_bytes=1 << 30)
    message = ""
except ResourceLimitExceeded as error:
    message = str(error)

assert message
assert 2**100 * 16 > 1 << 30
print("refused:", message[:60])
