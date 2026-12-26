"""Group Pauli terms that can be measured in one shot setting.
Z-type terms share a basis and so do X-type terms.
"""
from sansqrit import PauliSum

h = PauliSum.from_dict({"ZZI": 1.0, "IZZ": 1.0, "XII": 0.5, "IXI": 0.5, "IIX": 0.5})
groups = h.qubitwise_commuting_groups()

assert len(groups) == 2
assert sorted(sorted(g) for g in groups) == [["IIX", "IXI", "XII"], ["IZZ", "ZZI"]]
print(groups)
