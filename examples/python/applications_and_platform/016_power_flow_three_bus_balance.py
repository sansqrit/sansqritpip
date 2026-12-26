"""Three-bus network: flows follow the reactances.

Power balance at every bus is checked from dispatch, loads and line flows.
"""
import sansqrit as sq

lines = [(1, 2, 0.1, 500), (2, 3, 0.1, 500), (1, 3, 0.1, 500)]
r = sq.run("energy.optimal_power_flow", buses=3, lines=lines,
           generators=[{"bus": 1, "pmin": 0, "pmax": 300, "cost": 15}], loads={3: 90})

values = list(r.solution["flows"].values())  # L0, L1, L2 in the order of the lines
# the direct path 1-3 has half the reactance of the path 1-2-3
assert [round(v, 6) for v in values] == [30.0, 30.0, 60.0]
net = {1: 90.0, 2: 0.0, 3: -90.0}
for (a, b, _, _), f in zip(lines, values):
    net[a] -= f
    net[b] += f
assert all(abs(v) < 1e-6 for v in net.values())
print(values)
