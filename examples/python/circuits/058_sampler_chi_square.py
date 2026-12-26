"""Test sampled counts against exact probabilities with a chi-square test.
The seeded Sampler primitive returns counts for a rotated qubit pair.
"""
from scipy.stats import chisquare
from sansqrit import CircuitIR, Sampler

c = CircuitIR(2, 2).ry(1.0, 0).ry(2.0, 1).measure_all()
shots = 20000
counts = Sampler(seed=21).run(c, shots=shots).counts[0]
exact = CircuitIR(2).ry(1.0, 0).ry(2.0, 1).probabilities()
keys = sorted(exact)
result = chisquare([counts.get(k, 0) for k in keys], [exact[k] * shots for k in keys])

assert result.pvalue > 0.001
print("p-value", round(float(result.pvalue), 3))
