"""A sample plugin from outside Sansqrit: one decision function, the sum of a list of whole numbers."""
from sansqrit.contracts import ExecutionMode, FunctionManifest, Plan, Result
from sansqrit.registry import DecisionFunction


class Sum(DecisionFunction):
    manifest = FunctionManifest(name="acme.sum", version="1.0", title="Sum", description="Sum of whole numbers", domain="demo")

    def plan(self, inputs, request):
        return Plan(function=self.manifest.name, function_version="1.0", mode=ExecutionMode.CLASSICAL, solver="arithmetic", baseline_solver=None)

    def execute(self, inputs, request, plan):
        total = sum(inputs["values"])
        return Result(function=self.manifest.name, status="ok", solution={"total": total}, objective=float(total), feasible=True)


def plugin():
    return {"functions": [Sum()], "passes": []}
