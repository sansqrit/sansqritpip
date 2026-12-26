"""Compress a circuit state into a tensor train and read entries back.
The GHZ tensor train agrees with the dense vector.
"""
import numpy as np
from sansqrit import CircuitIR, TensorTrain

c = CircuitIR(8).h(0)
for q in range(7):
    c.cx(q, q + 1)
train = TensorTrain.from_circuit(c)
dense = train.to_dense()

assert np.allclose(dense, c.statevector())
assert np.isclose(train.norm(), 1.0)
assert abs(train.entry(255) - 2**-0.5) < 1e-10
print(train.n_qubits, "cores, error", train.error)
