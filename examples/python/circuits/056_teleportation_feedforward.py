"""Teleport a qubit using mid-circuit measurement and conditional gates.
Undoing the input rotation on the receiver must always read 0.
"""
from sansqrit import CircuitIR
from sansqrit.quantum.simulator import run_counts

c = CircuitIR(3, 3)
c.ry(1.234, 0).h(1).cx(1, 2).cx(0, 1).h(0)
c.measure(0, 0).measure(1, 1)
c.x(2, condition=(1, 1))
c.z(2, condition=(0, 1))
c.ry(-1.234, 2).measure(2, 2)

assert c.has_mid_circuit_measurement()
counts = run_counts(c, shots=400, seed=6)
assert all(bits[0] == "0" for bits in counts)
assert len(counts) == 4
print(counts)
