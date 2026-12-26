"""Monte Carlo trajectories agree with the exact density matrix.

The same noise model is run both ways and the sampled frequencies stay close to the exact probabilities.
"""
import numpy as np
from sansqrit.noise_a11 import NoiseModel, exact_noisy
from sansqrit.noise_a14 import trajectories
from sansqrit.quantum.circuit_ir import CircuitIR

p = 0.2
flip = [np.sqrt(1 - p) * np.eye(2), np.sqrt(p) * np.array([[0, 1], [1, 0]])]
model = NoiseModel(calibration_id="demo", source="synthetic", gate_channels={"x": flip}, readout={})
circuit = CircuitIR(1).x(0)
exact = exact_noisy(circuit, model)["probabilities"]
assert abs(exact["0"] - p) < 1e-12
sampled = trajectories(circuit, model, shots=4000, seed=11)
counts = sampled["counts"]
assert abs(counts.get("0", 0) / 4000 - p) < 0.03
print("exact:", exact, "sampled:", counts)
