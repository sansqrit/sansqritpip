"""Use the short Circuit builder and run it on the sparse backend.
run() returns an engine for exact inspection or a count dictionary when shots are given.
"""
from sansqrit import Circuit

c = Circuit(3).H(0).CNOT(0, 1).CNOT(1, 2)
engine = c.run()
assert engine.nnz == 2
assert set(engine.probabilities()) == {"000", "111"}

counts = c.run(shots=200, seed=5)
assert sum(counts.values()) == 200 and set(counts) == {"000", "111"}
print(counts)
