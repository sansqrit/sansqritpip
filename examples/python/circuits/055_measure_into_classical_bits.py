"""Measure qubits into chosen classical bits.
Swapping the classical targets swaps the order of the printed bits.
"""
from sansqrit import CircuitIR
from sansqrit.quantum.simulator import run_counts

straight = CircuitIR(2, 2).x(0).measure([0, 1], [0, 1])
crossed = CircuitIR(2, 2).x(0).measure([0, 1], [1, 0])

assert run_counts(straight, shots=10, seed=1) == {"01": 10}
assert run_counts(crossed, shots=10, seed=1) == {"10": 10}
print("classical bit 0 is printed on the right")
