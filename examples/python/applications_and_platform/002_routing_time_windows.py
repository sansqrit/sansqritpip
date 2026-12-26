"""Delivery routing with time windows and service times.

Arrival times are recomputed along the route and checked against every window.
"""
import sansqrit as sq

points = [(0, 0), (10, 0), (10, 10), (0, 10)]
windows = [(0, 200), (50, 70), (20, 40), (0, 30)]
service = [0, 5, 5, 5]
D = [[((a - c) ** 2 + (b - d) ** 2) ** 0.5 for c, d in points] for a, b in points]
r = sq.run("logistics.vehicle_routing", distance_matrix=D, vehicles=1,
           time_windows=windows, service_times=service, speed=1.0)

route = [0] + [int(s) for s in r.solution["routes"][0]["stops"]] + [0]
clock = 0.0
for a, b in zip(route, route[1:]):
    clock = max(clock + D[a][b], windows[b][0])
    assert clock <= windows[b][1] + 1e-6, (b, clock)
    clock += service[b]
assert route == [0, 3, 2, 1, 0]
print(route)
