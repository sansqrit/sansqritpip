"""Routing that reads its stops from a local CSV file.

Column names are recognised by alias, and every customer must appear once.
"""
from pathlib import Path

import sansqrit as sq

Path("stops.csv").write_text(
    "customer,lon,lat,qty\nhub,0,0,0\nbakery,2,1,3\nflorist,5,1,4\nschool,1,6,2\nclinic,6,5,3\n",
    encoding="utf-8")
r = sq.run("logistics.vehicle_routing", data="stops.csv", vehicles=2, capacity=8)

routes = r.solution["routes"]
served = sorted(s for route in routes for s in route["stops"])
assert served == ["bakery", "clinic", "florist", "school"]
assert r.solution["depot"] == "hub" and r.solution["unserved"] == []
assert max(route["load"] for route in routes) <= 8
assert sum(route["load"] for route in routes) == 12
print([route["stops"] for route in routes])
