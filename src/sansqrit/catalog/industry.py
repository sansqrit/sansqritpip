"""Register every industry use case (IND-001..IND-110) as a function name.

Four are implemented (portfolio, staff rostering, job shop, vehicle routing). The rest are
registered as not available: they show up in ``sq.search`` and ``sq.describe`` with their
register id, priority and acceptance criterion, and ``sq.run`` raises
FeatureNotAvailableError naming the closest available classical function.
"""
from __future__ import annotations

import re

from ..contracts import ExecutionMode, FunctionManifest, Maturity
from ..registry import REGISTRY, UnavailableFunction

_CLOSEST = {
    "finance": "finance.portfolio_allocation or optimization.linear_program",
    "logistics": "logistics.vehicle_routing or optimization.linear_program",
    "manufacturing": "manufacturing.job_shop_scheduling or optimization.linear_program",
    "health": "health.staff_rostering or optimization.linear_program",
    "energy": "energy.optimal_power_flow or optimization.linear_program",
}


def _register_all() -> None:
    from . import rows
    for r in rows(kind="register"):
        if not r["id"].startswith("IND-") or not r.get("call"):
            continue
        m = re.search(r'sq\.run\("([^"]+)"', r["call"])
        if not m:
            continue
        name = m.group(1)
        domain = name.split(".")[0]
        if r["status"] in {"available", "partial"} and REGISTRY._aliases.get(name, name) in REGISTRY._entries:
            continue  # implemented in sansqrit.decision
        closest = _CLOSEST.get(domain, "optimization.linear_program, optimization.qubo or optimization.knapsack")
        man = FunctionManifest(
            name=name, version="0.0.0", title=r["feature"],
            description=(f"Catalogued industry use case {r['id']} ({r.get('priority')}, {r.get('release')}). "
                         f"Acceptance: {r.get('acceptance', '')}"),
            domain=domain, maturity=Maturity.NOT_AVAILABLE, modes=(ExecutionMode.CLASSICAL,),
            register_ids=(r["id"],), keywords=tuple(re.findall(r"[a-z]+", r["feature"].lower())),
            example=r["call"], limitations="Not implemented in this release.")
        REGISTRY.register(UnavailableFunction(man, f"{r['note']}. Closest available today: {closest}."))


_register_all()
