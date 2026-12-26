"""Decode the Steane code with belief propagation and ordered statistics.

Summing over all 128 patterns gives the coset-leader formula, and the sampled logical rate agrees with it.
"""
from itertools import product
import numpy as np
from sansqrit.qec_a22 import OSDDecoder, code_capacity_model, from_stabilizers, logical_error_rate

p = 0.08
model = code_capacity_model(from_stabilizers("steane7"), p)
decoder = OSDDecoder(model)
h, l, probs = model.arrays()
exact = 0.0
for bits in product((0, 1), repeat=7):
    error = np.array(bits)
    guess = decoder.decode(h @ error % 2)
    assert np.array_equal(h @ guess % 2, h @ error % 2)
    if ((l @ guess + l @ error) % 2).any():
        exact += np.prod(np.where(error, probs, 1 - probs))
result = logical_error_rate(model, decoder, shots=5000, seed=1)
assert result["invalid_corrections"] == 0
assert abs(result["logical_error_rate"] - exact) < 4 * np.sqrt(exact * (1 - exact) / 5000)
f = [p ** w * (1 - p) ** (7 - w) for w in range(8)]
coset_formula = 1 - f[0] - 7 * f[4] - 7 * (f[1] + 4 * f[3] + 3 * f[5])
assert abs(exact - coset_formula) < 1e-12
print("exact:", round(float(exact), 4), "sampled:", result["logical_error_rate"])
