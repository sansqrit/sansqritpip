"""Capacitated vehicle routing from a distance matrix.

Route loads and total distance are recomputed from the answer and the matrix.
"""
import sansqrit as sq

D = [[0, 4, 6, 9, 5], [4, 0, 3, 7, 8], [6, 3, 0, 4, 7], [9, 7, 4, 0, 6], [5, 8, 7, 6, 0]]
demands = [0, 3, 4, 3, 2]
r = sq.run("logistics.vehicle_routing", distance_matrix=D, demands=demands, vehicles=2, capacity=7)

visited, total = [], 0
for route in r.solution["routes"]:
    stops = [int(s) for s in route["stops"]]
    assert sum(demands[s] for s in stops) <= 7
    path = [0] + stops + [0]
    total += sum(D[a][b] for a, b in zip(path, path[1:]))
    visited += stops
assert sorted(visited) == [1, 2, 3, 4]
assert abs(total - r.objective) < 1e-6
print([route["stops"] for route in r.solution["routes"]], total)
