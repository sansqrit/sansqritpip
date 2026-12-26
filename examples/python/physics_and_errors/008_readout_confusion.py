"""Readout errors act on probabilities, not on the state.

The observed distribution equals the assignment matrix times the ideal one.
"""
import numpy as np
from sansqrit.noise_a11 import NoiseModel, exact_noisy
from sansqrit.quantum.circuit_ir import CircuitIR

assignment = np.array([[0.97, 0.08], [0.03, 0.92]])
model = NoiseModel(calibration_id="ro", source="synthetic", gate_channels={}, readout={0: assignment})
circuit = CircuitIR(1, 1).ry(1.1, 0).measure(0, 0)
observed = exact_noisy(circuit, model)["probabilities"]
ideal = np.array([np.cos(0.55) ** 2, np.sin(0.55) ** 2])
expected = assignment @ ideal
assert np.allclose([observed["0"], observed["1"]], expected)
print("observed P(1):", round(observed["1"], 4))
