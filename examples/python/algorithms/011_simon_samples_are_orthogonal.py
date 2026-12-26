"""Every sample of Simon's circuit is orthogonal to the period.

Destructive interference removes all outcomes y with y.s = 1.
"""
from sansqrit.quantum import CircuitIR, StatevectorSimulator
from sansqrit.quantum.textbook import simon_oracle

secret, n = "0110", 4
circuit = CircuitIR(2 * n, n)
for q in range(n):
    circuit.h(q)
circuit = circuit.compose(simon_oracle(secret))
for q in range(n):
    circuit.h(q)
circuit.measure(list(range(n)), list(range(n)))

counts = StatevectorSimulator(seed=11).run(circuit, 2000)
s = int(secret, 2)

assert all(bin(int(y, 2) & s).count("1") % 2 == 0 for y in counts)
assert len(counts) == 2 ** (n - 1)  # all orthogonal strings show up
print(len(counts), "different samples, all orthogonal to", secret)
