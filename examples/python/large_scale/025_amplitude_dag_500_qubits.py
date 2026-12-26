"""A shared-subtree amplitude table for the uniform state on 500 qubits.

Structure used: all amplitudes are equal.
"""
from sansqrit.decision_diagram import AmplitudeDAG

d = AmplitudeDAG.uniform(500)

assert len(d.nodes) == 501
assert d.amplitude(3**300) == 2.0**-250
assert abs(d.norm_squared() - 1) < 1e-9
counts = d.sample(4, seed=3)
assert all(len(key) == 500 for key in counts) and sum(counts.values()) == 4
print("nodes:", len(d.nodes))
