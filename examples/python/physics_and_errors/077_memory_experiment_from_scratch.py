"""Write a noisy memory experiment gate by gate.

The relations that must hold are found automatically and no single fault flips the logical value unnoticed.
"""
from sansqrit.faults_a36 import Experiment, failure_rate, fewest_faults

experiment = Experiment(3)
experiment.known(["Z0"], checks=["Z0 Z1", "Z1 Z2"])
for _ in range(3):
    experiment.noise1(range(3), 0.02)
    experiment.measure(["Z0 Z1", "Z1 Z2"], flip=0.02)
experiment.known(["Z0"], checks=["Z0 Z1", "Z1 Z2"])
model = experiment.model()
assert model.observables == 1
_, broken, flipped = experiment.play(seed=1, noise=False)
assert broken == [] and flipped == []
assert fewest_faults(model) == 3
result = failure_rate(model, shots=2000, seed=2)
assert result["rate"] < 0.02
print("detectors:", model.detectors, "logical rate:", result["rate"])
