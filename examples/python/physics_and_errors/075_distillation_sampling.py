"""Monte Carlo view of one distillation round.

Sampled acceptance and error counts agree with the exact formulas within four standard deviations.
"""
from sansqrit.qec_a22 import distill_15_to_1, distill_simulation

exact = distill_15_to_1(0.05)
run = distill_simulation(0.05, shots=200000, seed=14)


def near(count, trials, chance):
    return abs(count - trials * chance) < 4 * (trials * chance * (1 - chance)) ** 0.5


assert near(run["accepted"], run["shots"], exact["accept"])
assert near(run["output_errors"], run["accepted"], exact["output_error"])
assert run["accepted"] < run["shots"]
print("accepted:", run["accepted"], "bad outputs:", run["output_errors"])
