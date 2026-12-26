"""The OpenAPI description of the local gateway, made from the functions.

Every offered job path has a matching request schema.
"""
from sansqrit.contract_a39 import openapi

doc = openapi(["optimization.knapsack", "optimization.maxcut"])
paths = doc["paths"]
schema = doc["components"]["schemas"]["optimization.knapsack.request"]

assert doc["openapi"].startswith("3.1")
assert "/v1/functions/optimization.knapsack/jobs" in paths
assert "/v1/functions/optimization.maxcut/plan" in paths
assert not any("job_shop" in p for p in paths)
assert schema["required"] == ["inputs"]
assert set(schema["properties"]["inputs"]["required"]) >= {"values", "weights", "capacity"}
assert paths["/v1/health"]["get"]["security"] == []
assert doc["security"] == [{"token": []}]
print(len(paths), "paths")
