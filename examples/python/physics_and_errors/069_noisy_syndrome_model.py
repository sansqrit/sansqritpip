"""Measurement errors add a time direction to decoding.

With repeated rounds every check appears once per round and readout faults link neighbouring rounds.
"""
import numpy as np
from sansqrit.qec_a22 import UnionFindDecoder, corrects_all, phenomenological_model, rotated_surface

code, rounds = rotated_surface(3), 3
model = phenomenological_model(code, rounds, 0.01, 0.02)
h, l, p = model.arrays()
checks = len(code.hz)
assert model.detectors == checks * (rounds + 1)
time_like = [j for j in range(h.shape[1]) if h[:, j].sum() == 2 and np.ptp(np.flatnonzero(h[:, j])) == checks]
assert len(time_like) == checks * rounds
assert corrects_all(model, UnionFindDecoder(model), 1)
print("detectors:", model.detectors, "distinct faults:", h.shape[1])
