"""Below threshold a larger code is a better code.

Union-find on surface codes at 2 percent bit flips fails less often as the distance grows.
"""
from sansqrit.qec_a22 import UnionFindDecoder, code_capacity_model, logical_error_rate, rotated_surface

rates = []
for distance in (3, 5, 7):
    model = code_capacity_model(rotated_surface(distance), 0.02)
    rates.append(logical_error_rate(model, UnionFindDecoder(model), shots=4000, seed=7)["logical_error_rate"])
assert rates[0] > rates[1] > rates[2]
assert rates[0] < 0.02
print(dict(zip((3, 5, 7), rates)))
