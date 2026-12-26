"""Routing on latitude and longitude points.

The reported distance is compared with a haversine calculation written here.
"""
import itertools
import math

import sansqrit as sq

stops = [{"lat": 52.0, "lon": 5.0}, {"lat": 52.1, "lon": 5.0},
         {"lat": 52.1, "lon": 5.2}, {"lat": 52.0, "lon": 5.2}]
r = sq.run("logistics.vehicle_routing", locations=stops, coordinates="latlon", vehicles=1)


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


best = min(sum(km(stops[a], stops[b]) for a, b in zip((0,) + p, p + (0,)))
           for p in itertools.permutations([1, 2, 3]))
assert abs(r.objective - best) / best < 0.001
print(f"{r.objective:.2f} km, checked {best:.2f} km")
