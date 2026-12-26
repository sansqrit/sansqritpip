"""Store a repetitive state vector as a shared decision graph.
The uniform state on 12 qubits is read back and sampled without keeping 4096 numbers apart.
"""
import numpy as np
from sansqrit import AmplitudeDAG

n = 12
vector = np.full(2**n, 2 ** (-n / 2))
dag = AmplitudeDAG.from_dense(vector)

assert dag.n == n
assert all(abs(dag.amplitude(i) - vector[i]) < 1e-12 for i in (0, 1234, 4095))
assert np.isclose(dag.norm_squared(), 1.0)
samples = dag.sample(20, seed=3)
assert sum(samples.values()) == 20 and all(len(bits) == n for bits in samples)
print("norm", round(float(dag.norm_squared()), 12))
