"""Schedule-aware noise: a qubit decays while it waits for others.

Qubit 0 is excited early and then idles until a long gate on qubit 1 finishes.
"""
import numpy as np
from sansqrit.noise_a15 import timed_density
from sansqrit.quantum.circuit_ir import CircuitIR

circuit = CircuitIR(2).x(0).x(1)
circuit.barrier()
circuit.x(1)
result = timed_density(circuit, {"X": 1.0}, relaxation={0: (10.0, 10.0), 1: (1e12, 1e12)})
probs = result["probabilities"]
excited0 = sum(v for bits, v in probs.items() if bits[-1] == "1")
assert result["applied_idle"]
assert 0 < 1 - excited0 < 0.5
assert abs(excited0 - np.exp(-1.0 / 10.0)) < 1e-9
print("qubit 0 survival:", round(float(excited0), 4))
