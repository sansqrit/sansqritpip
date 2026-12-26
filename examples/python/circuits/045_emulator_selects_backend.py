"""Let the Emulator choose how to run a circuit and report what it did.
A Bell circuit is run exactly and the counts contain only correlated outcomes.
"""
from sansqrit import CircuitIR, Emulator

c = CircuitIR(2, 2).h(0).cx(0, 1).measure_all()
result = Emulator().run(c, shots=500, seed=9)

assert result.exact
assert set(result.counts) <= {"00", "11"}
assert sum(result.counts.values()) == 500
print(result.backend, result.counts)
