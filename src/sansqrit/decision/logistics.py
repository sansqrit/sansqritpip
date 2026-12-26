"""logistics.vehicle_routing: capacitated vehicle routing with optional time windows (FP-19; IND-065, NEW-008, V2-141).

Solvers: OR-Tools routing (extra ``ortools``), an exact three-index MILP on HiGHS for small
instances, and a built-in Clarke-Wright savings + 2-opt heuristic. The planner picks one
explicitly and runs a second one as the baseline. Every route set is re-verified for
coverage, capacity, time windows and distance, independently of the solver.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ..contracts import ExecutionMode, Maturity
from ..data_io import Field, Schema, apply_schema, load_table, load_workbook_sheets
from ..errors import InfeasibleProblemError, ResourceLimitExceeded, ValidationError
from ..evidence import Check
from ..problem.ir import BINARY, CONTINUOUS, ProblemIR
from ..registry import DecisionFunction, register
from ..solvers.base import SOLVERS, SolveOutcome
from ..solvers.highs import solve_highs
from ._common import assemble, baseline_for, choose_solver, make_plan, manifest, mode_guard, spec

MILP_MAX_NODES = 13

ORDERS_SCHEMA = Schema("orders", [
    Field("id", "str", aliases=("location", "name", "customer", "stop")),
    Field("x", "float", required=False, aliases=("lon", "longitude", "east")),
    Field("y", "float", required=False, aliases=("lat", "latitude", "north")),
    Field("demand", "float", required=False, default=0.0, minimum=0, aliases=("qty", "quantity", "load", "volume")),
    Field("tw_start", "float", required=False, aliases=("ready", "earliest", "window_start")),
    Field("tw_end", "float", required=False, aliases=("due", "latest", "window_end")),
    Field("service", "float", required=False, default=0.0, minimum=0, aliases=("service_time", "duration")),
])
FLEET_SCHEMA = Schema("fleet", [
    Field("vehicle", "str", aliases=("id", "name", "truck")),
    Field("capacity", "float", minimum=0, aliases=("cap", "max_load")),
])


def euclidean_matrix(points: np.ndarray) -> np.ndarray:
    d = points[:, None, :] - points[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def haversine_matrix(latlon: np.ndarray, radius_km: float = 6371.0088) -> np.ndarray:
    lat = np.radians(latlon[:, 0])[:, None]; lon = np.radians(latlon[:, 1])[:, None]
    dlat = lat - lat.T; dlon = lon - lon.T
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2) ** 2
    return 2 * radius_km * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class VehicleRouting(DecisionFunction):
    extra_inputs = ("orders", "fleet", "mapping", "ids")
    manifest = manifest(
        "logistics.vehicle_routing", "Vehicle routing (CVRP with optional time windows)",
        "Plan delivery routes from a depot for a fleet with capacities, optional time windows, service times and a "
        "maximum route length. Input as Python lists, a distance matrix, or an Excel workbook with 'orders' and 'fleet' "
        "sheets (first order row = depot). Output: routes, loads, arrival times and a constraint report.",
        domain="logistics",
        inputs=[spec("locations", "list[dict|(x,y)]", "coordinates (x/y or lat/lon); first is the depot", False),
                spec("distance_matrix", "matrix", "travel distances (alternative to locations)", False),
                spec("demands", "list[float]", "demand per location (depot 0)", False),
                spec("vehicles", "int | list[float]", "number of vehicles or list of capacities"),
                spec("capacity", "float", "capacity when vehicles is a count", False),
                spec("time_windows", "list[(start, end)]", "per location", False),
                spec("service_times", "list[float]", "per location", False),
                spec("speed", "float", "distance units per time unit (default 1)", False, 1.0),
                spec("max_route_distance", "float", "per vehicle", False),
                spec("coordinates", "str", "'euclidean' or 'latlon' (km)", False, "euclidean"),
                spec("data", "path | dict", "Excel/CSV/JSON with orders and fleet", False)],
        outputs=["routes", "total_distance", "unserved"], solvers=["ortools-routing", "highs", "heuristic-savings"],
        register_ids=["IND-065", "FP-19", "NEW-008", "V2-141", "GL-021", "GL-022"],
        keywords=["routing", "vrp", "cvrp", "delivery", "logistics", "fleet", "route", "trucks", "time windows", "tsp"],
        example='sq.run("logistics.vehicle_routing", locations=[(0,0),(1,0),(0,1),(1,1)], demands=[0,1,1,1], vehicles=[2,2])',
        limitations="MILP baseline limited to 12 customers; OR-Tools and the heuristic are not proven optimal.",
        extras=("ortools",), modes=(ExecutionMode.CLASSICAL, ExecutionMode.SIMULATOR))

    # ------------------------------------------------------------ inputs
    def validate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        name = self.manifest.name
        data = inputs.get("data")
        if data is not None and not isinstance(data, dict):
            if isinstance(data, str) and data.lower().endswith((".xlsx", ".xlsm")):
                sheets = load_workbook_sheets(data)
                lower = {k.lower(): k for k in sheets}
                orders = sheets[lower.get("orders", list(sheets)[0])]
                fleet = sheets[lower["fleet"]] if "fleet" in lower else (sheets[list(sheets)[1]] if len(sheets) > 1 else None)
                inputs.setdefault("orders", orders)
                if fleet is not None:
                    inputs.setdefault("fleet", fleet)
            else:
                inputs.setdefault("orders", load_table(data))
        elif isinstance(data, dict):
            for k, v in data.items():
                inputs.setdefault(k, v)
        if inputs.get("orders") is not None:
            rows, rep = apply_schema(load_table(inputs["orders"]), ORDERS_SCHEMA, mapping=inputs.get("mapping"))
            inputs["ids"] = [r["id"] for r in rows]
            if all(r.get("x") is not None and r.get("y") is not None for r in rows):
                inputs.setdefault("locations", [(r["x"], r["y"]) for r in rows])
            inputs.setdefault("demands", [r.get("demand") or 0.0 for r in rows])
            if any(r.get("tw_start") is not None or r.get("tw_end") is not None for r in rows):
                inputs.setdefault("time_windows", [(r.get("tw_start") or 0.0, r.get("tw_end") if r.get("tw_end") is not None else math.inf) for r in rows])
            inputs.setdefault("service_times", [r.get("service") or 0.0 for r in rows])
            inputs["data_quality"] = rep.to_dict()
        if inputs.get("fleet") is not None:
            frows, _ = apply_schema(load_table(inputs["fleet"]), FLEET_SCHEMA)
            inputs["vehicles"] = [r["capacity"] for r in frows]
            inputs["vehicle_names"] = [r["vehicle"] for r in frows]
        # distances
        if inputs.get("distance_matrix") is not None:
            D = np.asarray(inputs["distance_matrix"], dtype=float)
            if D.ndim != 2 or D.shape[0] != D.shape[1]:
                raise ValidationError("distance_matrix must be square")
        elif inputs.get("locations") is not None:
            locs = inputs["locations"]
            pts = np.array([[l.get("x", l.get("lon")), l.get("y", l.get("lat"))] if isinstance(l, dict) else list(l)[:2] for l in locs], dtype=float)
            D = haversine_matrix(pts[:, ::-1]) if inputs.get("coordinates") == "latlon" else euclidean_matrix(pts)
        else:
            raise ValidationError(f"{name}: give locations, distance_matrix, or data with an orders sheet", code="SQ-202")
        if not np.all(np.isfinite(D)) or np.any(D < 0):
            raise ValidationError("distances must be finite and non-negative")
        n = D.shape[0]
        if n < 2:
            raise ValidationError("need a depot and at least one customer")
        demands = np.asarray(inputs.get("demands") or [0.0] * n, dtype=float)
        if len(demands) != n:
            raise ValidationError(f"demands has {len(demands)} entries for {n} locations")
        demands[0] = 0.0
        veh = inputs.get("vehicles")
        if veh is None:
            raise ValidationError(f"{name}: give vehicles (count or list of capacities) or a fleet sheet", code="SQ-202")
        if isinstance(veh, (int, np.integer)):
            cap = inputs.get("capacity")
            caps = [float(cap) if cap is not None else float(max(demands.sum(), 1.0))] * int(veh)
        else:
            caps = [float(c) for c in veh]
        if not caps or any(c < 0 for c in caps):
            raise ValidationError("vehicle capacities must be non-negative and at least one vehicle is needed")
        if inputs.get("ids") is not None and len(inputs["ids"]) != n:
            raise ValidationError(f"ids has {len(inputs['ids'])} entries for {n} locations")
        if demands.max(initial=0) > max(caps):
            j = int(np.argmax(demands))
            raise InfeasibleProblemError(f"location {j} demand {demands[j]:g} exceeds the largest vehicle capacity {max(caps):g}",
                                         details={"conflicts": [f"demand[{j}]"]})
        if demands.sum() > sum(caps) + 1e-9:
            raise InfeasibleProblemError(f"total demand {demands.sum():g} exceeds total fleet capacity {sum(caps):g}",
                                         details={"conflicts": ["fleet capacity"]})
        tw = inputs.get("time_windows")
        if tw is not None:
            tw = [(float(a), float(b) if b is not None else math.inf) for a, b in tw]
            if len(tw) != n:
                raise ValidationError(f"time_windows has {len(tw)} entries for {n} locations")
            if any(a > b for a, b in tw):
                raise ValidationError("a time window starts after it ends")
        svc = np.asarray(inputs.get("service_times") or [0.0] * n, dtype=float)
        speed = float(inputs.get("speed", 1.0))
        if speed <= 0:
            raise ValidationError("speed must be positive")
        max_route = None if inputs.get("max_route_distance") is None else float(inputs["max_route_distance"])
        if max_route is not None and not max_route >= 0:
            raise ValidationError("max_route_distance must not be negative")
        inputs.update(D=D, n=n, demands=demands, caps=caps, tw=tw, svc=svc, speed=speed,
                      ids=inputs.get("ids") or [str(i) for i in range(n)],
                      vehicle_names=inputs.get("vehicle_names") or [f"v{k}" for k in range(len(caps))],
                      max_route=max_route)
        return inputs

    # -------------------------------------------------------------- plan
    def plan(self, inputs, request):
        mode = mode_guard(request, self.manifest)
        n = inputs["n"]
        if mode == ExecutionMode.SIMULATOR:
            raise ResourceLimitExceeded(
                f"routing as a QUBO needs about {(n - 1) ** 2} qubits for {n - 1} customers; the simulator path is "
                "limited to 16 qubits (at most 4 customers, one vehicle)" if n - 1 > 4 else
                "vehicle routing has no quantum simulator path for multi-vehicle instances in this release; use "
                "compare_quantum=True on a single-vehicle instance with at most 4 customers",
                details={"alternatives": ["mode='classical'", "compare_quantum=True (small single-vehicle TSP)"]})
        prefs = ["ortools-routing", "highs", "heuristic-savings"] if n <= MILP_MAX_NODES else ["ortools-routing", "heuristic-savings"]
        solver, reasons = choose_solver(request, prefs, kind="routing")
        if solver == "highs" and n > MILP_MAX_NODES:
            raise ResourceLimitExceeded(f"the exact MILP is limited to {MILP_MAX_NODES - 1} customers; got {n - 1}",
                                        details={"alternatives": ["ortools-routing", "heuristic-savings"]})
        baseline = baseline_for(solver, ["highs", "heuristic-savings"] if n <= 11 else ["heuristic-savings", "ortools-routing"])
        from ..contracts import ResourceEstimate
        k = len(inputs["caps"])
        res = ResourceEstimate(variables=n * n * k, constraints=n * k * 3, memory_bytes=8 * n * n * k * 4,
                               representation="routing model" if solver != "highs" else "three-index MILP",
                               exact=solver == "highs")
        reasons.append(f"{n - 1} customers, {k} vehicles" + (", time windows" if inputs["tw"] else ""))
        qp = "TSP QUBO on the statevector simulator" if request.compare_quantum else None
        return make_plan(self.manifest, request, solver=solver, baseline=baseline, resources=res, reasons=reasons,
                         quantum_path=qp)

    # ----------------------------------------------------------- execute
    def execute(self, inputs, request, plan):
        primary = _solve(plan.solver, inputs, request.time_limit)
        if not primary.ok:
            raise InfeasibleProblemError(f"{plan.solver} found no feasible routing: {primary.message}")
        baseline = _solve(plan.baseline_solver, inputs, request.time_limit) if plan.baseline_solver else None
        if baseline is not None and not baseline.ok:
            baseline = None
        routes = primary.extra["routes"]
        checks, kpis = verify_routes(routes, inputs)
        sol = _format(routes, inputs)
        quantum = _tsp_quantum(inputs, request) if request.compare_quantum else None
        report = {"total_distance": round(kpis["total_distance"], 6), "vehicles_used": kpis["vehicles_used"],
                  "customers": inputs["n"] - 1, "max_route_distance": round(kpis["max_route"], 6)}
        if inputs.get("data_quality"):
            report["data_snapshot"] = inputs["data_quality"]["snapshot_id"][:16]
        return assemble(self.manifest, plan, outcome=primary, solution=sol, objective=kpis["total_distance"], checks=checks,
                        sense="min", report=report, baseline=baseline, quantum=quantum,
                        maturity=Maturity.PRODUCTION.value if plan.solver in {"highs", "ortools-routing"} else Maturity.BETA.value)


# ------------------------------------------------------------------ solvers
def _solve(name: str | None, inputs: dict[str, Any], time_limit: float | None) -> SolveOutcome:
    t0 = time.perf_counter()
    if name == "ortools-routing":
        out = _solve_ortools(inputs, time_limit)
    elif name == "highs":
        out = _solve_milp(inputs, time_limit)
    elif name == "heuristic-savings":
        out = _solve_savings(inputs)
    else:
        raise ValidationError(f"unknown routing solver {name!r}")
    out.runtime = time.perf_counter() - t0
    return out


def _route_distance(route: list[int], D: np.ndarray) -> float:
    path = [0, *route, 0]
    return float(sum(D[a, b] for a, b in zip(path, path[1:])))


def _arrivals(route: list[int], inputs: dict[str, Any]) -> tuple[list[float], bool]:
    D, tw, svc, speed = inputs["D"], inputs["tw"], inputs["svc"], inputs["speed"]
    t = tw[0][0] if tw else 0.0
    prev = 0
    arr = []
    ok = True
    for j in route:
        t = t + svc[prev] + D[prev, j] / speed
        if tw:
            t = max(t, tw[j][0])
            if t > tw[j][1] + 1e-6:
                ok = False
        arr.append(t)
        prev = j
    t_end = t + svc[prev] + D[prev, 0] / speed
    if tw and t_end > tw[0][1] + 1e-6:
        ok = False
    arr.append(t_end)
    return arr, ok


def _int_scale(n: int, *values: Any) -> float:
    """Factor for a solver that counts in whole numbers: 1 if all values are whole, otherwise up to a billion."""
    v = np.concatenate([np.asarray(x, dtype=float).ravel() for x in values])
    v = np.abs(v[np.isfinite(v)])
    if not v.size or np.array_equal(v, np.rint(v)):
        return 1.0
    return min(1e9, 10.0 ** math.floor(math.log10(9e15 / (4.0 * n * max(float(v.max()), 1.0)))))


def _solve_ortools(inputs: dict[str, Any], time_limit: float | None) -> SolveOutcome:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    D, n, caps, demands, tw, svc, speed = (inputs[k] for k in ("D", "n", "caps", "demands", "tw", "svc", "speed"))
    K = len(caps)
    limits = [] if inputs["max_route"] is None else [inputs["max_route"]]
    dscale, lscale = _int_scale(n, D, limits), _int_scale(n, demands, caps)
    tscale = _int_scale(n, D / speed, svc, tw) if tw else 1.0
    # Durations are rounded up, and limits get half of the verifier's tolerance, so exact fits are found and late routes are not.
    up = lambda x, k: np.ceil(np.asarray(x, dtype=float) * k - 1e-6).astype(np.int64)
    down = lambda x, k: int(math.floor((x + 5e-7) * k))
    mgr = pywrapcp.RoutingIndexManager(n, K, 0)
    model = pywrapcp.RoutingModel(mgr)
    Di = np.rint(D * dscale).astype(np.int64)

    def dist_cb(i, j):
        return int(Di[mgr.IndexToNode(i), mgr.IndexToNode(j)])
    cb = model.RegisterTransitCallback(dist_cb)
    model.SetArcCostEvaluatorOfAllVehicles(cb)
    dem = np.rint(demands * lscale).astype(np.int64)
    dcb = model.RegisterUnaryTransitCallback(lambda i: int(dem[mgr.IndexToNode(i)]))
    model.AddDimensionWithVehicleCapacity(dcb, 0, [down(c, lscale) for c in caps], True, "Load")
    if inputs["max_route"] is not None:
        Li = up(D, dscale)
        lcb = model.RegisterTransitCallback(lambda i, j: int(Li[mgr.IndexToNode(i), mgr.IndexToNode(j)]))
        model.AddDimension(lcb, 0, down(inputs["max_route"], dscale), True, "Distance")
    if tw:
        Ti = up(D / speed + svc[:, None], tscale)
        tcb = model.RegisterTransitCallback(lambda i, j: int(Ti[mgr.IndexToNode(i), mgr.IndexToNode(j)]))
        finite_end = [b for a, b in tw if math.isfinite(b)]
        horizon = int(round((max(finite_end) if finite_end else float(D.sum() / speed + svc.sum())) * tscale)) + 1
        model.AddDimension(tcb, horizon, horizon, False, "Time")
        td = model.GetDimensionOrDie("Time")
        for node in range(1, n):
            a, b = tw[node]
            td.CumulVar(mgr.NodeToIndex(node)).SetRange(int(up(a, tscale)), min(horizon, down(b, tscale)) if math.isfinite(b) else horizon)
        for k in range(K):
            a, b = tw[0]
            end = min(horizon, down(b, tscale)) if math.isfinite(b) else horizon
            td.CumulVar(model.Start(k)).SetRange(int(up(a, tscale)), end)
            td.CumulVar(model.End(k)).SetRange(int(up(a, tscale)), end)
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    first = routing_enums_pb2.FirstSolutionStrategy
    end_at = time.perf_counter() + (time_limit or (1.0 if n <= 30 else 5.0))
    left = lambda: max(1, int(1000 * (end_at - time.perf_counter())))
    rules = (first.PATH_CHEAPEST_ARC, first.PARALLEL_CHEAPEST_INSERTION, first.LOCAL_CHEAPEST_INSERTION, first.FIRST_UNBOUND_MIN_VALUE)
    # Find any feasible routes first. A rule that gets stuck may only use its share of the time, so the others get their turn.
    sol, everything = None, params.solution_limit
    params.solution_limit = 1
    for k, rule in enumerate(rules):
        params.first_solution_strategy = rule
        params.time_limit.FromMilliseconds(max(1, left() // (len(rules) - k)))
        sol = model.SolveWithParameters(params)
        if sol is not None:
            break
    if sol is not None:
        params.solution_limit = everything
        params.time_limit.FromMilliseconds(left())
        sol = model.SolveFromAssignmentWithParameters(sol, params) or sol
    if sol is None:
        return SolveOutcome("ortools-routing", "infeasible", message="no solution found within the time limit")
    routes = []
    for k in range(K):
        idx = model.Start(k)
        r = []
        while not model.IsEnd(idx):
            node = mgr.IndexToNode(idx)
            if node != 0:
                r.append(node)
            idx = sol.Value(model.NextVar(idx))
        routes.append(r)
    total = sum(_route_distance(r, D) for r in routes)
    return SolveOutcome("ortools-routing", "feasible", objective=total, extra={"routes": routes})


def _solve_milp(inputs: dict[str, Any], time_limit: float | None) -> SolveOutcome:
    D, n, caps, demands, tw, svc, speed = (inputs[k] for k in ("D", "n", "caps", "demands", "tw", "svc", "speed"))
    K = len(caps)
    p = ProblemIR("cvrp", sense="min")
    x = {}
    for k in range(K):
        for i in range(n):
            for j in range(n):
                if i != j:
                    x[i, j, k] = p.add_variable(f"x_{i}_{j}_{k}", vtype=BINARY)
        for j in range(1, n):
            p.add_variable(f"t_{j}_{k}", lb=1.0, ub=float(n), vtype=CONTINUOUS)
        if tw:
            for j in range(n):
                ub = tw[j][1] if math.isfinite(tw[j][1]) else 1e7
                p.add_variable(f"a_{j}_{k}", lb=tw[j][0], ub=ub, vtype=CONTINUOUS)
    p.set_objective({x[i, j, k]: D[i, j] for (i, j, k) in x})
    for j in range(1, n):
        p.add_constraint(f"visit_{j}", {x[i, j, k]: 1 for k in range(K) for i in range(n) if i != j}, "==", 1)
    for k in range(K):
        for j in range(n):
            coeffs = {x[i, j, k]: 1 for i in range(n) if i != j}
            for i in range(n):
                if i != j:
                    coeffs[x[j, i, k]] = coeffs.get(x[j, i, k], 0) - 1
            p.add_constraint(f"flow_{j}_{k}", coeffs, "==", 0)
        p.add_constraint(f"depot_{k}", {x[0, j, k]: 1 for j in range(1, n)}, "<=", 1)
        p.add_constraint(f"cap_{k}", {x[i, j, k]: demands[j] for i in range(n) for j in range(1, n) if i != j and demands[j]}
                         or {x[0, 1, k]: 0.0}, "<=", caps[k])
        if inputs["max_route"] is not None:
            p.add_constraint(f"len_{k}", {x[i, j, k]: D[i, j] for i in range(n) for j in range(n) if i != j}, "<=", inputs["max_route"])
        for i in range(1, n):
            for j in range(1, n):
                if i != j:  # t_j >= t_i + 1 - n (1 - x_ijk)
                    p.add_constraint(f"mtz_{i}_{j}_{k}", {f"t_{j}_{k}": 1, f"t_{i}_{k}": -1, x[i, j, k]: -n}, ">=", 1 - n)
        if tw:
            M = max(b for a, b in tw if math.isfinite(b)) if any(math.isfinite(b) for a, b in tw) else 1e7
            M = M + float(D.max() / speed + svc.max()) + 1
            for i in range(n):
                for j in range(1, n):
                    if i != j:  # a_j >= a_i + s_i + d_ij/speed - M (1 - x)
                        p.add_constraint(f"tw_{i}_{j}_{k}", {f"a_{j}_{k}": 1, f"a_{i}_{k}": -1, x[i, j, k]: -M}, ">=",
                                         svc[i] + D[i, j] / speed - M)
            for i in range(1, n):  # return to depot before it closes
                if math.isfinite(tw[0][1]):
                    p.add_constraint(f"ret_{i}_{k}", {f"a_{i}_{k}": 1, x[i, 0, k]: M}, "<=", tw[0][1] - svc[i] - D[i, 0] / speed + M)
    o = solve_highs(p, time_limit=time_limit or 60.0)
    if not o.ok:
        return SolveOutcome("highs", o.status, message=o.message)
    routes = []
    for k in range(K):
        succ = {i: j for (i, j, kk) in x if kk == k and o.x[x[i, j, kk]] > 0.5}
        r, cur = [], succ.get(0)
        guard = 0
        while cur is not None and cur != 0 and guard <= n:
            r.append(cur); cur = succ.get(cur); guard += 1
        routes.append(r)
    total = sum(_route_distance(r, D) for r in routes)
    return SolveOutcome("highs", o.status, objective=total, bound=o.bound, extra={"routes": routes, "mip_gap": o.mip_gap})


def _feasible_route(route: list[int], cap: float, inputs: dict[str, Any]) -> bool:
    if sum(inputs["demands"][j] for j in route) > cap + 1e-9:
        return False
    if inputs["max_route"] is not None and _route_distance(route, inputs["D"]) > inputs["max_route"] + 1e-9:
        return False
    if inputs["tw"]:
        return _arrivals(route, inputs)[1]
    return True


def _solve_savings(inputs: dict[str, Any]) -> SolveOutcome:
    D, n, caps = inputs["D"], inputs["n"], sorted(inputs["caps"], reverse=True)
    qmax = caps[0]
    routes: list[list[int]] = [[j] for j in range(1, n)]
    for r in routes:
        if not _feasible_route(r, qmax, inputs):
            return SolveOutcome("heuristic-savings", "infeasible", message=f"customer {r[0]} cannot be served by any single vehicle")
    savings = sorted(((D[0, i] + D[0, j] - D[i, j], i, j) for i in range(1, n) for j in range(i + 1, n)), reverse=True)
    where = {j: k for k, r in enumerate(routes) for j in r}
    for s, i, j in savings:
        ri, rj = where[i], where[j]
        if ri == rj:
            continue
        a, b = routes[ri], routes[rj]
        cand = None
        if a[-1] == i and b[0] == j:
            cand = a + b
        elif a[0] == i and b[-1] == j:
            cand = b + a
        elif a[0] == i and b[0] == j:
            cand = a[::-1] + b
        elif a[-1] == i and b[-1] == j:
            cand = a + b[::-1]
        if cand is None or not _feasible_route(cand, qmax, inputs):
            continue
        routes[ri] = cand
        routes[rj] = []
        for c in cand:
            where[c] = ri
    routes = [_two_opt(r, inputs, qmax) for r in routes if r]
    # assign routes to vehicles (largest load first, first fit by capacity)
    loads = sorted(((sum(inputs["demands"][j] for j in r), r) for r in routes), key=lambda t: -t[0])
    vehicles = list(enumerate(inputs["caps"]))
    assigned: dict[int, list[int]] = {}
    for load, r in loads:
        fit = [(c, k) for k, c in vehicles if k not in assigned and c + 1e-9 >= load]
        if not fit:
            return SolveOutcome("heuristic-savings", "infeasible", message="more routes than vehicles that can carry them")
        c, k = min(fit)
        assigned[k] = r
    out = [assigned.get(k, []) for k in range(len(inputs["caps"]))]
    total = sum(_route_distance(r, D) for r in out)
    return SolveOutcome("heuristic-savings", "feasible", objective=total, extra={"routes": out})


def _two_opt(route: list[int], inputs: dict[str, Any], cap: float) -> list[int]:
    D = inputs["D"]
    best = route[:]
    improved = True
    while improved and len(best) > 2:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if _route_distance(cand, D) < _route_distance(best, D) - 1e-9 and _feasible_route(cand, cap, inputs):
                    best, improved = cand, True
    return best


# ------------------------------------------------------------- verification
def verify_routes(routes: list[list[int]], inputs: dict[str, Any]) -> tuple[list[Check], dict[str, Any]]:
    n, D, caps, demands = inputs["n"], inputs["D"], inputs["caps"], inputs["demands"]
    visits = [j for r in routes for j in r]
    missing = sorted(set(range(1, n)) - set(visits))
    dup = sorted({j for j in visits if visits.count(j) > 1})
    checks = [Check("every customer served once", not missing and not dup and 0 not in visits,
                    f"missing {missing}, duplicated {dup}" if (missing or dup) else f"{n - 1} customers served")]
    over = [k for k, r in enumerate(routes) if sum(demands[j] for j in r) > caps[k] + 1e-6]
    checks.append(Check("vehicle capacity", not over, f"over capacity: {over}" if over else "all loads within capacity"))
    if inputs["max_route"] is not None:
        long = [k for k, r in enumerate(routes) if _route_distance(r, D) > inputs["max_route"] + 1e-6]
        checks.append(Check("maximum route distance", not long, f"too long: {long}" if long else "all routes within limit"))
    if inputs["tw"]:
        late = [k for k, r in enumerate(routes) if r and not _arrivals(r, inputs)[1]]
        checks.append(Check("time windows", not late, f"violations on vehicles {late}" if late else "all arrivals inside windows"))
    dists = [_route_distance(r, D) for r in routes]
    return checks, {"total_distance": float(sum(dists)), "vehicles_used": sum(1 for r in routes if r),
                    "max_route": float(max(dists) if dists else 0.0)}


def _format(routes: list[list[int]], inputs: dict[str, Any]) -> dict[str, Any]:
    ids, D, names = inputs["ids"], inputs["D"], inputs["vehicle_names"]
    out = []
    for k, r in enumerate(routes):
        if not r:
            continue
        entry = {"vehicle": names[k], "capacity": inputs["caps"][k], "stops": [ids[j] for j in r],
                 "load": float(sum(inputs["demands"][j] for j in r)), "distance": round(_route_distance(r, D), 6)}
        if inputs["tw"] or np.any(inputs["svc"]):
            arr, _ = _arrivals(r, inputs)
            entry["arrivals"] = [round(a, 6) for a in arr[:-1]]
            entry["return_time"] = round(arr[-1], 6)
        out.append(entry)
    return {"routes": out, "total_distance": round(sum(e["distance"] for e in out), 6), "depot": ids[0], "unserved": []}


def _tsp_quantum(inputs: dict[str, Any], request) -> dict[str, Any]:
    """Single-vehicle TSP as a permutation QUBO for <= 4 customers (16 qubits), compared with the exact tour."""
    n = inputs["n"]
    m = n - 1
    if m > 4 or len(inputs["caps"]) > 1 or inputs["tw"]:
        return {"method": "qaoa-statevector", "ran": False,
                "skipped": f"TSP QUBO needs {m * m} qubits and supports one vehicle without time windows; "
                           "the simulator path is limited to 4 customers (16 qubits)"}
    import itertools
    from ..evidence import verdict
    from ..problem.qubo import QUBO
    from ..solvers.qubo_solvers import solve_qubo_qaoa
    D = inputs["D"]
    cust = list(range(1, n))
    idx = {(c, t): k for k, (c, t) in enumerate((c, t) for c in cust for t in range(m))}
    N = len(idx)
    Q = np.zeros((N, N))
    A = 1.0 + 2 * float(D.max()) * m
    off = 0.0
    def add(i, j, v):
        a, b = (i, j) if i <= j else (j, i)
        Q[a, b] += v
    for c in cust:  # each customer once: A (sum_t x - 1)^2
        ks = [idx[c, t] for t in range(m)]
        off += A
        for a in ks: add(a, a, -A)
        for a, b in itertools.combinations(ks, 2): add(a, b, 2 * A)
    for t in range(m):  # each position once
        ks = [idx[c, t] for c in cust]
        off += A
        for a in ks: add(a, a, -A)
        for a, b in itertools.combinations(ks, 2): add(a, b, 2 * A)
    for c in cust:
        add(idx[c, 0], idx[c, 0], D[0, c]); add(idx[c, m - 1], idx[c, m - 1], D[c, 0])
    for t in range(m - 1):
        for c1 in cust:
            for c2 in cust:
                if c1 != c2:
                    add(idx[c1, t], idx[c2, t + 1], D[c1, c2])
    q = QUBO(Q, off)
    o = solve_qubo_qaoa(q, p=2, seed=request.seed or 0)
    bits = [int(round(o.x[nm])) for nm in q.names]
    order = []
    ok = True
    for t in range(m):
        cs = [c for c in cust if bits[idx[c, t]]]
        if len(cs) != 1:
            ok = False; break
        order.append(cs[0])
    if ok and sorted(order) != cust:
        ok = False
    exact = min(_route_distance(list(p), D) for p in itertools.permutations(cust))
    res = {"method": "qaoa-statevector", "ran": True, "qubits": N, "execution_mode": "simulator", "feasible": ok,
           "exact_tour_distance": exact}
    if ok:
        res["objective"] = _route_distance(order, D)
        res["tour"] = [inputs["ids"][c] for c in order]
        res["verdict"] = verdict("qaoa-statevector", res["objective"], "exact enumeration", exact, "min", primary_is_quantum=True)
    else:
        res["verdict"] = ("The quantum path did not help on this instance: the best QAOA sample is not a valid tour and was "
                          "rejected by the verifier.")
    return res


register(VehicleRouting(), aliases=("logistics.vrp", "logistics.routing", "mobility.vehicle_routing"))
