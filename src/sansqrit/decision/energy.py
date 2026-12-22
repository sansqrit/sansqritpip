"""energy.optimal_power_flow: DC optimal power flow as a linear program on HiGHS.

Not part of the public 0.3.6 code; built clean for 2.0.0a1 on request. Covers the classical part of
register row IND-038 (the AC-OPF baseline and the hybrid path are not built).
The DC model is the standard linear approximation (lossless lines, flat voltage magnitudes,
small angle differences). Locational marginal prices come from the balance-constraint duals.
The baseline is the copper-plate economic dispatch (network ignored), so the passport shows
the congestion cost. AC optimal power flow is not available in this release.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..contracts import ExecutionMode, Maturity, ResourceEstimate
from ..errors import InfeasibleProblemError, ValidationError
from ..evidence import Check
from ..problem.ir import ProblemIR
from ..registry import DecisionFunction, register
from ..solvers.base import SolveOutcome
from ..solvers.highs import solve_highs
from ._common import assemble, make_plan, manifest, mode_guard, require, spec


class DCOptimalPowerFlow(DecisionFunction):
    manifest = manifest(
        "energy.optimal_power_flow", "DC optimal power flow (least-cost dispatch with line limits)",
        "Dispatch generators at least cost so that every bus balances and every line stays within its rating, using the "
        "DC power-flow approximation (flow = base_mva * (theta_from - theta_to) / x). Returns dispatch, line flows, bus "
        "angles, locational marginal prices and the congestion cost versus a copper-plate dispatch.",
        domain="energy",
        inputs=[spec("buses", "list[str|int] | int", "bus ids or count"),
                spec("lines", "list[dict|(from, to, x, limit)]", "reactance x in per unit; limit in MW (None = unlimited)"),
                spec("generators", "list[dict]", "bus, pmax, pmin (0), cost per MWh (linear) or cost_segments [(MW, cost)]"),
                spec("loads", "dict[bus] -> MW | list[float]", "demand per bus"),
                spec("slack_bus", "bus id", "angle reference (default first bus)", False),
                spec("base_mva", "float", "system base", False, 100.0),
                spec("allow_load_shedding", "bool", "add unserved-energy variables at value_of_lost_load", False, False),
                spec("value_of_lost_load", "float", "cost per MWh shed", False, 10000.0),
                spec("model", "str", "power-flow model: 'dc' (only option in this release)", False, "dc")],
        outputs=["dispatch", "flows", "angles", "lmp", "total_cost", "congestion_cost"], solvers=["highs"],
        register_ids=["IND-038", "requested by the product owner (not in public 0.3.6 code)"],
        keywords=["opf", "power flow", "dc opf", "dispatch", "grid", "energy", "electricity", "lmp", "transmission", "economic dispatch"],
        example='sq.run("energy.optimal_power_flow", buses=[1,2,3], lines=[(1,2,0.1,100),(2,3,0.1,100),(1,3,0.1,100)], '
                'generators=[{"bus":1,"pmax":200,"cost":10},{"bus":3,"pmax":200,"cost":30}], loads={2:150})',
        limitations="DC approximation only (no losses, reactive power or voltage limits). AC OPF is not available.",
        maturity=Maturity.BETA, modes=(ExecutionMode.CLASSICAL,))

    def validate(self, inputs):
        name = self.manifest.name
        model = str(inputs.get("model", "dc")).lower()
        if model != "dc":
            from ..errors import FeatureNotAvailableError
            raise FeatureNotAvailableError(f"power-flow model {model!r} is not available; only the DC approximation is built",
                                           details={"register_ids": ["IND-038"]},
                                           remediation="Use model='dc'. AC OPF is on the roadmap (IND-038).")
        b = require(inputs, "buses", name)
        buses = [str(i + 1) for i in range(int(b))] if isinstance(b, int) else [str(x) for x in b]
        if len(set(buses)) != len(buses):
            raise ValidationError("bus ids must be unique")
        bset = set(buses)
        lines = []
        for k, ln in enumerate(require(inputs, "lines", name)):
            if isinstance(ln, dict):
                f, t, x, lim = ln.get("from"), ln.get("to"), ln.get("x", ln.get("reactance")), ln.get("limit", ln.get("rating"))
            else:
                f, t, x = ln[0], ln[1], ln[2]
                lim = ln[3] if len(ln) > 3 else None
            f, t = str(f), str(t)
            if f not in bset or t not in bset or f == t:
                raise ValidationError(f"line {k}: invalid buses {f}->{t}")
            if x is None or float(x) <= 0:
                raise ValidationError(f"line {k}: reactance must be positive")
            lines.append({"id": f"L{k}", "from": f, "to": t, "x": float(x), "limit": None if lim is None else float(lim)})
        gens = []
        for k, g in enumerate(require(inputs, "generators", name)):
            if str(g["bus"]) not in bset:
                raise ValidationError(f"generator {k}: unknown bus {g['bus']}")
            pmin, pmax = float(g.get("pmin", 0.0)), float(g["pmax"])
            if pmin > pmax:
                raise ValidationError(f"generator {k}: pmin > pmax")
            segs = g.get("cost_segments")
            if segs:
                segs = [(float(mw), float(c)) for mw, c in segs]
                if abs(sum(mw for mw, _ in segs) - pmax) > 1e-6:
                    raise ValidationError(f"generator {k}: cost segments must add up to pmax")
                if any(segs[i][1] > segs[i + 1][1] for i in range(len(segs) - 1)):
                    raise ValidationError(f"generator {k}: segment costs must be non-decreasing (convex cost)")
            gens.append({"id": str(g.get("name", f"G{k}")), "bus": str(g["bus"]), "pmin": pmin, "pmax": pmax,
                         "cost": float(g.get("cost", 0.0)), "segments": segs})
        ld = require(inputs, "loads", name)
        loads = {bus: 0.0 for bus in buses}
        if isinstance(ld, dict):
            for k, v in ld.items():
                if str(k) not in bset:
                    raise ValidationError(f"load at unknown bus {k}")
                loads[str(k)] = float(v)
        else:
            if len(ld) != len(buses):
                raise ValidationError("loads list must have one entry per bus")
            loads = {bus: float(v) for bus, v in zip(buses, ld)}
        slack = str(inputs.get("slack_bus", buses[0]))
        if slack not in bset:
            raise ValidationError("slack_bus is not a bus")
        _check_connected(buses, lines)
        tot_load = sum(loads.values())
        if not inputs.get("allow_load_shedding") and sum(g["pmax"] for g in gens) < tot_load - 1e-9:
            raise InfeasibleProblemError(f"total generation capacity {sum(g['pmax'] for g in gens):g} MW is below load {tot_load:g} MW",
                                         details={"conflicts": ["generator pmax", "loads"]})
        inputs.update(buses_=buses, lines_=lines, gens_=gens, loads_=loads, slack=slack, base=float(inputs.get("base_mva", 100.0)),
                      shed=bool(inputs.get("allow_load_shedding", False)), voll=float(inputs.get("value_of_lost_load", 10000.0)))
        return inputs

    def plan(self, inputs, request):
        mode_guard(request, self.manifest)
        nb, nl, ng = len(inputs["buses_"]), len(inputs["lines_"]), len(inputs["gens_"])
        return make_plan(self.manifest, request, solver="highs", baseline="highs (copper-plate dispatch)",
                         resources=ResourceEstimate(variables=nb + ng, constraints=nb + 2 * nl, memory_bytes=64 * (nb + ng) * (nb + nl),
                                                    representation="DC-OPF LP"),
                         reasons=[f"{nb} buses, {nl} lines, {ng} generators; linear DC model solved exactly by HiGHS"])

    def execute(self, inputs, request, plan):
        t0 = time.perf_counter()
        p, var = build_dcopf(inputs, network=True)
        o = solve_highs(p, time_limit=request.time_limit)
        if not o.ok:
            raise InfeasibleProblemError(f"DC-OPF is {o.status}: {o.message}",
                                         details={"conflicts": ["line limits", "generator limits", "loads"],
                                                  "hint": "set allow_load_shedding=True to see where load cannot be served"})
        prim = SolveOutcome("highs", o.status, o.x, o.objective, runtime=time.perf_counter() - t0, duals=o.duals)
        cp, _ = build_dcopf(inputs, network=False)
        co = solve_highs(cp)
        base = SolveOutcome("highs (copper-plate dispatch)", co.status, co.x, co.objective, runtime=co.runtime)
        sol, checks = decode_and_verify(o, var, inputs)
        sol["congestion_cost"] = round(o.objective - co.objective, 9) if co.ok else None
        report = {"total_cost": round(o.objective, 6), "copper_plate_cost": round(co.objective, 6) if co.ok else None,
                  "congestion_cost": sol["congestion_cost"], "congested_lines": sol["congested_lines"],
                  "load_shed_mw": sol["load_shed_mw"], "model": "DC approximation"}
        return assemble(self.manifest, plan, outcome=prim, solution=sol, objective=o.objective, checks=checks, sense="min",
                        report=report, baseline=base)


def _check_connected(buses, lines) -> None:
    adj = {b: set() for b in buses}
    for ln in lines:
        adj[ln["from"]].add(ln["to"]); adj[ln["to"]].add(ln["from"])
    seen, stack = {buses[0]}, [buses[0]]
    while stack:
        for nb in adj[stack.pop()]:
            if nb not in seen:
                seen.add(nb); stack.append(nb)
    if len(seen) != len(buses):
        raise ValidationError(f"the network is not connected; isolated buses: {sorted(set(buses) - seen)}")


def build_dcopf(inputs: dict[str, Any], *, network: bool = True) -> tuple[ProblemIR, dict[str, Any]]:
    buses, lines, gens, loads, base = inputs["buses_"], inputs["lines_"], inputs["gens_"], inputs["loads_"], inputs["base"]
    p = ProblemIR("dcopf" if network else "economic_dispatch", sense="min")
    var: dict[str, Any] = {"pg": {}, "seg": {}, "theta": {}, "shed": {}}
    obj: dict[str, float] = {}
    for g in gens:
        if g["segments"]:
            names = []
            for s, (mw, c) in enumerate(g["segments"]):
                nm = p.add_variable(f"pg|{g['id']}|{s}", lb=0.0, ub=mw)
                obj[nm] = c
                names.append(nm)
            var["seg"][g["id"]] = names
            agg = p.add_variable(f"pg|{g['id']}", lb=g["pmin"], ub=g["pmax"])
            p.add_constraint(f"segsum|{g['id']}", {agg: 1, **{nm: -1 for nm in names}}, "==", 0)
            var["pg"][g["id"]] = agg
        else:
            nm = p.add_variable(f"pg|{g['id']}", lb=g["pmin"], ub=g["pmax"])
            obj[nm] = g["cost"]
            var["pg"][g["id"]] = nm
    if inputs["shed"]:
        for b in buses:
            if loads[b] > 0:
                nm = p.add_variable(f"shed|{b}", lb=0.0, ub=loads[b])
                obj[nm] = inputs["voll"]
                var["shed"][b] = nm
    if not network:
        coeffs = {var["pg"][g["id"]]: 1.0 for g in gens}
        coeffs.update({v: 1.0 for v in var["shed"].values()})
        p.add_constraint("balance", coeffs, "==", sum(loads.values()))
        p.set_objective(obj)
        return p, var
    for b in buses:
        var["theta"][b] = p.add_variable(f"theta|{b}", lb=0.0 if b == inputs["slack"] else -np.inf,
                                         ub=0.0 if b == inputs["slack"] else np.inf)
    for b in buses:
        coeffs: dict[str, float] = {}
        for g in gens:
            if g["bus"] == b:
                coeffs[var["pg"][g["id"]]] = coeffs.get(var["pg"][g["id"]], 0.0) + 1.0
        if b in var["shed"]:
            coeffs[var["shed"][b]] = 1.0
        for ln in lines:  # injection - outgoing flow = load
            bij = base / ln["x"]
            if ln["from"] == b:
                coeffs[var["theta"][b]] = coeffs.get(var["theta"][b], 0.0) - bij
                coeffs[var["theta"][ln["to"]]] = coeffs.get(var["theta"][ln["to"]], 0.0) + bij
            elif ln["to"] == b:
                coeffs[var["theta"][b]] = coeffs.get(var["theta"][b], 0.0) - bij
                coeffs[var["theta"][ln["from"]]] = coeffs.get(var["theta"][ln["from"]], 0.0) + bij
        p.add_constraint(f"balance|{b}", coeffs, "==", loads[b])
    for ln in lines:
        if ln["limit"] is None:
            continue
        bij = base / ln["x"]
        f = {var["theta"][ln["from"]]: bij, var["theta"][ln["to"]]: -bij}
        p.add_constraint(f"limit+|{ln['id']}", f, "<=", ln["limit"])
        p.add_constraint(f"limit-|{ln['id']}", f, ">=", -ln["limit"])
    p.set_objective(obj)
    return p, var


def decode_and_verify(o, var, inputs) -> tuple[dict[str, Any], list[Check]]:
    buses, lines, gens, loads, base = inputs["buses_"], inputs["lines_"], inputs["gens_"], inputs["loads_"], inputs["base"]
    tol = 1e-5
    pg = {g["id"]: o.x[var["pg"][g["id"]]] for g in gens}
    th = {b: o.x[var["theta"][b]] for b in buses}
    shed = {b: o.x[v] for b, v in var["shed"].items()}
    flows = {ln["id"]: base * (th[ln["from"]] - th[ln["to"]]) / ln["x"] for ln in lines}
    resid = {}
    for b in buses:
        inj = sum(pg[g["id"]] for g in gens if g["bus"] == b) + shed.get(b, 0.0)
        out = sum(flows[ln["id"]] for ln in lines if ln["from"] == b) - sum(flows[ln["id"]] for ln in lines if ln["to"] == b)
        resid[b] = inj - out - loads[b]
    lim_bad = [ln["id"] for ln in lines if ln["limit"] is not None and abs(flows[ln["id"]]) > ln["limit"] + tol]
    gen_bad = [g["id"] for g in gens if pg[g["id"]] < g["pmin"] - tol or pg[g["id"]] > g["pmax"] + tol]
    congested = [ln["id"] for ln in lines if ln["limit"] is not None and abs(abs(flows[ln["id"]]) - ln["limit"]) <= 1e-4 * max(1, ln["limit"])]
    cost = 0.0
    for g in gens:
        if g["segments"]:
            cost += sum(o.x[nm] * c for nm, (mw, c) in zip(var["seg"][g["id"]], g["segments"]))
        else:
            cost += pg[g["id"]] * g["cost"]
    cost += sum(inputs["voll"] * v for v in shed.values())
    lmp = {b: o.duals.get(f"balance|{b}") for b in buses}
    checks = [Check("power balance at every bus", max(abs(r) for r in resid.values()) <= tol * max(1.0, sum(loads.values())),
                    f"max residual {max(abs(r) for r in resid.values()):.3g} MW"),
              Check("line limits", not lim_bad, f"over limit: {lim_bad}" if lim_bad else f"{len(congested)} line(s) at their limit"),
              Check("generator limits", not gen_bad, f"{gen_bad}" if gen_bad else "ok"),
              Check("cost recomputed", abs(cost - o.objective) <= 1e-6 * max(1.0, abs(cost)), f"{cost:.9g}")]
    sol = {"dispatch": {k: round(v, 9) for k, v in pg.items()}, "flows": {k: round(v, 9) for k, v in flows.items()},
           "angles_rad": {k: round(v, 12) for k, v in th.items()}, "lmp": lmp, "total_cost": cost,
           "congested_lines": congested, "load_shed_mw": round(sum(shed.values()), 9)}
    return sol, checks


register(DCOptimalPowerFlow(), aliases=("energy.dc_opf", "energy.opf", "energy.economic_dispatch_network"))
