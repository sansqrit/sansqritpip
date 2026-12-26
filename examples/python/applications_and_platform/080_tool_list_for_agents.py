"""The functions described as tools for a local agent client.

Tool names use only safe characters, and file inputs are left out.
"""
import re

from sansqrit.contract_a39 import fingerprint, mcp_tools

names = ["logistics.vehicle_routing", "optimization.qubo"]
tools = mcp_tools(names)

by_name = {t["name"]: t for t in tools}
routing = next(t for n, t in by_name.items() if "vehicle_routing" in n)
fields = routing["inputSchema"]["properties"]
assert all(re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in by_name)
assert any("optimization-qubo" in n for n in by_name)
text = str(fields)
assert "vehicles" in text and "'data'" not in text and "'fleet'" not in text
print(sorted(by_name))
