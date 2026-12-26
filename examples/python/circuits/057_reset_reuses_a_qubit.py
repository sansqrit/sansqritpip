"""Reset returns a qubit to |0> in the middle of a circuit.
One qubit produces several independent fair coin flips.
"""
from sansqrit import CircuitIR
from sansqrit.quantum.simulator import run_counts

c = CircuitIR(1, 3)
for k in range(3):
    c.h(0).measure(0, k)
    c.reset(0)
counts = run_counts(c, shots=1600, seed=12)

assert len(counts) == 8
assert sum(counts.values()) == 1600
assert all(120 < v < 280 for v in counts.values())
print(sorted(counts.items()))
