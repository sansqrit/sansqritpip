"""The dense simulator refuses a state that would exceed its budget.
A typed error is raised before anything is allocated.
"""
from sansqrit import CircuitIR, ResourceLimitExceeded, dense_memory_estimate
from sansqrit.quantum.simulator import StatevectorSimulator, statevector_bytes

assert statevector_bytes(30) == 16 * 2**30
estimate = dense_memory_estimate(40)
try:
    StatevectorSimulator().statevector(CircuitIR(40).h(0))
except ResourceLimitExceeded as error:
    message = str(error)
else:
    raise AssertionError("40 dense qubits must be refused")

assert message
print(estimate)
