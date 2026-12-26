"""Measure Z Z of two logical qubits by merging patches.

Without noise every expected relation holds in repeated runs with random intermediate results.
"""
from sansqrit.faults_a36 import Noise
from sansqrit.patches_a36 import joint_measurement

experiment = joint_measurement(3, "ZZ", Noise.same(0.001))
for seed in range(3):
    _, broken, flipped = experiment.play(seed=seed, noise=False)
    assert broken == [] and flipped == []
assert experiment.observables
print("qubits:", experiment.n, "detectors:", len(experiment.detectors))
