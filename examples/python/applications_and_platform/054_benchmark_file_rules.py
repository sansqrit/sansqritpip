"""Reading a routing benchmark file and judging routes against its rules.

An overloaded truck and a missing customer are both found.
"""
from sansqrit.instances_a23 import parse_tsplib95

text = """NAME : tiny
TYPE : CVRP
DIMENSION : 4
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 3 4
3 6 8
4 0 5
DEMAND_SECTION
1 0
2 6
3 5
4 4
DEPOT_SECTION
1
-1
EOF
"""
inst = parse_tsplib95(text)
good = inst.evaluate([[1, 3], [2]])
heavy = inst.evaluate([[1, 2], [3]])
short = inst.evaluate([[1], [2]])

assert inst.capacity == 10 and len(inst.demands) == 4
assert good["feasible"] and good["violations"] == []
assert good["cost"] == (5 + 3 + 5) + (10 + 10)
assert not heavy["feasible"] and "capacity" in heavy["violations"][0]
assert not short["feasible"] and short["violations"]
print(heavy["violations"], short["violations"])
