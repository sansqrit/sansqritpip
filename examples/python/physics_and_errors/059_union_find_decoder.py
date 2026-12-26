"""Union-find corrects every error it is guaranteed to.

Exhaustive checks over all faults up to half the distance pass on rotated surface codes.
"""
from sansqrit.qec_a22 import UnionFindDecoder, code_capacity_model, corrects_all, rotated_surface

for distance in (3, 5):
    model = code_capacity_model(rotated_surface(distance), 0.05)
    assert corrects_all(model, UnionFindDecoder(model), (distance - 1) // 2)
model = code_capacity_model(rotated_surface(3), 0.05)
assert not corrects_all(model, UnionFindDecoder(model), 2)
print("half-distance guarantee holds")
