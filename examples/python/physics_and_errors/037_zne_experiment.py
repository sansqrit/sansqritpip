"""Mitigate depolarizing noise by folding and extrapolating.

The extrapolated parity of a Bell pair lands closer to the noiseless value than the unmitigated one.
"""
from sansqrit.quantum.circuit_ir import bell_circuit
from sansqrit.quantum.observables import PauliSum
from sansqrit.science_a17 import zne_experiment

result = zne_experiment(bell_circuit(), PauliSum(2, {"ZZ": 1.0}), p=0.02, scales=(1, 3, 5), shots=40000, seed=4)
assert abs(result["ideal"] - 1) < 1e-9
exact = result["exact_noisy"]
assert exact[0] > exact[1] > exact[2]
assert abs(result["mitigated"] - 1) < abs(result["unmitigated"] - 1)
print("raw:", round(result["unmitigated"], 4), "mitigated:", round(result["mitigated"], 4))
