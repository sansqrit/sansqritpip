"""Replace a long Clifford circuit with a compact equivalent one.
The tableau check confirms that both act the same on every Pauli.
"""
import numpy as np
from sansqrit import CircuitIR, synthesize_clifford
from sansqrit.synthesis_a22 import clifford_equivalent

rng = np.random.default_rng(3)
c = CircuitIR(3)
for _ in range(60):
    a, b = rng.choice(3, size=2, replace=False)
    name = ["h", "s", "cx"][rng.integers(3)]
    c.cx(int(a), int(b)) if name == "cx" else getattr(c, name)(int(a))
short, report = synthesize_clifford(c)

assert clifford_equivalent(c, short)
assert len(short) < len(c)
print(len(c), "->", len(short), "gates")
