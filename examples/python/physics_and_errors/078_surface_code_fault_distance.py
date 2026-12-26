"""A full circuit-level surface code keeps its distance.

With noisy gates, resets and readout, at least three faults are needed for an undetected logical flip.
"""
from sansqrit.faults_a36 import Noise, fewest_faults
from sansqrit.patches_a36 import surface_memory

experiment = surface_memory(3, noise=Noise.same(0.001))
model = experiment.model()
assert experiment.n == 17
assert fewest_faults(model) == 3
assert model.observables == 1
print("detectors:", model.detectors, "faults:", len(model.faults))
