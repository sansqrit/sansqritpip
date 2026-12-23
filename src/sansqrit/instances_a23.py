"""Readers for the standard text files of routing, max-cut and job-shop benchmarks.

    load_instance("P-n16-k8.vrp").solve()

Supported files: TSPLIB95 (TSP, ATSP, CVRP, SOP, HCP and TOUR), Solomon's vehicle routing with time windows, the
"n m / i j w" max-cut layout of the G-set, and the OR-Library job-shop layout.

The rule for every reader is that no constraint is lost. A keyword or section that is not understood is an error, everything
that restricts a solution is kept in the instance, ``evaluate`` checks a solution against all of it, and ``solve`` refuses an
instance if the solver it would call cannot respect one of its constraints.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError

MAX_BYTES = 64 << 20
TRIANGLES = {  # format -> (upper triangle, row-wise, with diagonal)
    "UPPER_ROW": (True, True, False), "LOWER_ROW": (False, True, False), "UPPER_DIAG_ROW": (True, True, True),
    "LOWER_DIAG_ROW": (False, True, True), "UPPER_COL": (True, False, False), "LOWER_COL": (False, False, False),
    "UPPER_DIAG_COL": (True, False, True), "LOWER_DIAG_COL": (False, False, True)}
FIELDS = {"NAME", "TYPE", "COMMENT", "DIMENSION", "CAPACITY", "DISTANCE", "SERVICE_TIME", "VEHICLES", "EDGE_WEIGHT_TYPE",
          "EDGE_WEIGHT_FORMAT", "EDGE_DATA_FORMAT", "NODE_COORD_TYPE", "DISPLAY_DATA_TYPE"}
SECTIONS = {"NODE_COORD_SECTION", "DEPOT_SECTION", "DEMAND_SECTION", "EDGE_DATA_SECTION", "FIXED_EDGES_SECTION",
            "DISPLAY_DATA_SECTION", "TOUR_SECTION", "EDGE_WEIGHT_SECTION"}


# ------------------------------------------------------------------ distances
def _nint(x):
    return np.floor(x + 0.5)


def _radians(v: np.ndarray) -> np.ndarray:
    # DDD.MM: whole degrees, then minutes. The specification prints nint() for the degrees, but the published optimal tours
    # (for example 3323 for burma14) are only reproduced when the fraction is cut off.
    degrees = np.trunc(v)
    return 3.141592 * (degrees + 5.0 * (v - degrees) / 3.0) / 180.0


def tsplib_distances(points, kind: str, *, rounded: bool = True) -> np.ndarray:
    """Distance matrix for a TSPLIB95 EDGE_WEIGHT_TYPE. ``rounded=False`` keeps Euclidean distances as real numbers."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] not in (2, 3) or not np.all(np.isfinite(p)):
        raise ValidationError("points must be finite two- or three-dimensional coordinates")
    if kind not in {"EUC_2D", "EUC_3D", "CEIL_2D", "MAN_2D", "MAN_3D", "MAX_2D", "MAX_3D", "GEO", "ATT"}:
        raise FeatureNotAvailableError(f"EDGE_WEIGHT_TYPE {kind} is not supported (its distance function is not in the file format)")
    width = 3 if kind.endswith("3D") else 2
    if p.shape[1] != width:
        raise ValidationError(f"{kind} needs {width} coordinates per node")
    if not rounded and kind not in {"EUC_2D", "EUC_3D"}:
        raise ValidationError("rounded=False applies to EUC_2D and EUC_3D only")
    if kind == "GEO":
        lat, lon = _radians(p[:, 0]), _radians(p[:, 1])
        q1 = np.cos(lon[:, None] - lon[None, :])
        q2 = np.cos(lat[:, None] - lat[None, :])
        q3 = np.cos(lat[:, None] + lat[None, :])
        d = np.trunc(6378.388 * np.arccos(np.clip(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3), -1, 1)) + 1.0)
        np.fill_diagonal(d, 0.0)
        return d
    delta = np.abs(p[:, None, :] - p[None, :, :])
    if kind in {"EUC_2D", "EUC_3D"}:
        d = np.sqrt((delta ** 2).sum(-1))
        return _nint(d) if rounded else d
    if kind == "CEIL_2D":
        return np.ceil(np.sqrt((delta ** 2).sum(-1)))
    if kind in {"MAN_2D", "MAN_3D"}:
        return _nint(delta.sum(-1))
    if kind in {"MAX_2D", "MAX_3D"}:
        return _nint(delta).max(-1)
    r = np.sqrt((delta ** 2).sum(-1) / 10.0)  # ATT
    t = _nint(r)
    return np.where(t < r, t + 1, t)


# ------------------------------------------------------------------ instances
@dataclass(frozen=True)
class RoutingInstance:
    """One routing problem. Nodes are numbered from 0 in file order; ``labels`` holds the numbers used in the file."""
    name: str
    kind: str                                   # TSP, ATSP, CVRP, SOP or VRPTW
    distances: np.ndarray
    labels: tuple[int, ...]
    depot: int = 0
    depots: tuple[int, ...] = (0,)
    capacity: float | None = None
    demands: tuple[float, ...] | None = None
    vehicles: int | None = None                 # a limit stated in the file, else None
    max_duration: float | None = None           # DISTANCE: travel plus service time of one route
    service_times: tuple[float, ...] | None = None
    time_windows: tuple[tuple[float, float], ...] | None = None
    fixed_edges: tuple[tuple[int, int], ...] = ()
    precedences: tuple[tuple[int, int], ...] = ()   # (a, b): a must come before b
    coordinates: np.ndarray | None = None
    comment: str = ""

    @property
    def size(self) -> int:
        return len(self.labels)

    @property
    def symmetric(self) -> bool:
        return self.kind in {"TSP", "CVRP", "VRPTW"}

    def constraints(self) -> list[str]:
        """Every kind of restriction this instance puts on a solution."""
        out = ["every node is visited once"]
        if self.kind in {"TSP", "ATSP", "SOP"}:
            out.append("one tour")
        if self.kind == "SOP":
            out.append(f"path from node {self.labels[0]} to node {self.labels[-1]}")
        for present, text in ((self.capacity is not None, "vehicle capacity"), (self.vehicles is not None and self.kind not in {"TSP", "ATSP", "SOP"}, "number of vehicles"),
                              (self.max_duration is not None, "route duration"), (self.time_windows, "time windows"),
                              (self.fixed_edges, "fixed edges"), (self.precedences, "precedences"), (len(self.depots) > 1, "choice of depot")):
            if present:
                out.append(text)
        return out

    def evaluate(self, routes, *, labelled: bool = False) -> dict[str, Any]:
        """Cost of ``routes`` (lists of nodes without the depot; for a tour, one list) and every violated constraint."""
        index = {label: i for i, label in enumerate(self.labels)}
        try:
            routes = [[index[int(v)] for v in r] if labelled else [int(v) for v in r] for r in routes]
        except (KeyError, ValueError, TypeError):
            raise ValidationError("a route names an unknown node") from None
        routes = [r for r in routes if r]
        if any(not 0 <= v < self.size for r in routes for v in r):
            raise ValidationError("a route names an unknown node")
        problems, D = [], self.distances
        tour = self.kind in {"TSP", "ATSP", "SOP"}
        if tour:
            if len(routes) != 1:
                return {"cost": None, "feasible": False, "violations": ["exactly one tour is needed"]}
            whole = routes[0] if self.depot in routes[0] or self.kind == "SOP" else [self.depot, *routes[0]]
            paths = [whole if self.kind == "SOP" else whole + whole[:1]]
            visited, expected = sorted(whole), list(range(self.size))
        else:
            paths = [[self.depot, *r, self.depot] for r in routes]
            visited, expected = sorted(v for r in routes for v in r), [i for i in range(self.size) if i != self.depot]
        if visited != expected:
            problems.append("every node must be visited exactly once")
        cost = float(sum(D[a, b] for p in paths for a, b in zip(p, p[1:])))
        if self.kind == "SOP" and (paths[0][0] != 0 or paths[0][-1] != self.size - 1):
            problems.append("the path must run from the first to the last node")
        if self.demands is not None and self.capacity is not None:
            problems += [f"route {k} exceeds the capacity" for k, r in enumerate(routes) if sum(self.demands[v] for v in r) > self.capacity + 1e-9]
        if self.vehicles is not None and not tour and len(routes) > self.vehicles:
            problems.append(f"{len(routes)} routes for {self.vehicles} vehicles")
        service = self.service_times or (0.0,) * self.size
        if self.max_duration is not None:
            for k, p in enumerate(paths):
                if sum(D[a, b] for a, b in zip(p, p[1:])) + sum(service[v] for v in p[1:-1]) > self.max_duration + 1e-6:
                    problems.append(f"route {k} exceeds the duration limit")
        if self.time_windows:
            for k, p in enumerate(paths):
                t = self.time_windows[p[0]][0]
                for a, b in zip(p, p[1:]):
                    t = max(t + (service[a] if a != self.depot else 0.0) + D[a, b], self.time_windows[b][0])
                    if t > self.time_windows[b][1] + 1e-6:
                        problems.append(f"route {k} reaches node {self.labels[b]} too late")
        used = {e for p in paths for e in zip(p, p[1:])}
        for a, b in self.fixed_edges:
            if (a, b) not in used and not (self.symmetric and (b, a) in used):
                problems.append(f"fixed edge {self.labels[a]}-{self.labels[b]} is not used")
        if self.precedences and visited == expected:
            place = {v: i for i, v in enumerate(paths[0][:self.size])}
            problems += [f"node {self.labels[a]} must come before node {self.labels[b]}" for a, b in self.precedences if place[a] > place[b]]
        return {"cost": cost, "feasible": not problems, "violations": problems, "routes": len(routes)}

    def to_inputs(self, *, vehicles: int | None = None) -> dict[str, Any]:
        """Inputs of ``logistics.vehicle_routing``. Refuses the instance if that function cannot respect a constraint."""
        refused = [c for c in self.constraints() if c in {"fixed edges", "precedences", "choice of depot"} or c.startswith("path from")]
        if refused:
            raise FeatureNotAvailableError(f"{self.name}: logistics.vehicle_routing does not support {', '.join(refused)}, so the instance is not converted")
        n, tour = self.size, self.kind in {"TSP", "ATSP"}
        if tour:
            if vehicles not in (None, 1):
                raise ValidationError("a tour is driven by one vehicle")
            count = 1
        else:
            if vehicles is not None and (type(vehicles) is not int or vehicles < 1):
                raise ValidationError("vehicles must be a positive whole number")
            if vehicles is not None and self.vehicles is not None and vehicles > self.vehicles:
                raise ValidationError(f"the file allows {self.vehicles} vehicles")
            count = vehicles or self.vehicles or n - 1   # no limit in the file: one vehicle per customer is no limit
        order = [self.depot] + [i for i in range(n) if i != self.depot]
        pick = lambda values: [float(values[i]) for i in order]
        out: dict[str, Any] = {"distance_matrix": self.distances[np.ix_(order, order)], "ids": [str(self.labels[i]) for i in order],
                               "demands": pick(self.demands) if self.demands else [0.0] * n,
                               "vehicles": [float(self.capacity) if self.capacity is not None else 1.0] * count}
        service = pick(self.service_times) if self.service_times else [0.0] * n
        service[0] = 0.0
        windows = [self.time_windows[i] for i in order] if self.time_windows else None
        if self.max_duration is not None:
            if windows:
                raise FeatureNotAvailableError(f"{self.name}: a duration limit together with time windows is not supported")
            if any(service):  # leaving at 0 and being back by the limit is the same as a limit on travel plus service
                windows = [(0.0, float(self.max_duration))] * n
            else:
                out["max_route_distance"] = float(self.max_duration)
        if windows:
            out["time_windows"] = windows
        if any(service):
            out["service_times"] = service
        return out

    def solve(self, *, vehicles: int | None = None, **options: Any):
        """Solve with ``logistics.vehicle_routing`` and check the answer against the instance itself."""
        from .registry import run
        result = run("logistics.vehicle_routing", data=self.to_inputs(vehicles=vehicles), **options)
        check = self.evaluate([r["stops"] for r in result.solution["routes"]], labelled=True)
        if not check["feasible"] or abs(check["cost"] - result.objective) > 1e-6 * max(1.0, check["cost"]):
            raise ValidationError(f"{self.name}: the solver's answer does not satisfy the instance: {check['violations'] or 'different cost'}")
        return result


@dataclass(frozen=True)
class GraphInstance:
    """An undirected weighted graph with nodes numbered from 0."""
    name: str
    n: int
    edges: tuple[tuple[int, int, float], ...]
    kind: str = "MAXCUT"

    def cut_value(self, partition) -> float:
        side = [int(v) for v in partition]
        if len(side) != self.n or set(side) - {0, 1}:
            raise ValidationError(f"a partition has {self.n} entries, each 0 or 1")
        return float(sum(w for a, b, w in self.edges if side[a] != side[b]))

    def is_hamiltonian_cycle(self, tour) -> bool:
        tour = [int(v) for v in tour]
        links = {frozenset(e[:2]) for e in self.edges}
        return sorted(tour) == list(range(self.n)) and all(frozenset(e) in links for e in zip(tour, tour[1:] + tour[:1]))

    def solve(self, **options: Any):
        if self.kind != "MAXCUT":
            raise FeatureNotAvailableError(f"no solver for {self.kind} instances in this release")
        from .registry import run
        result = run("optimization.maxcut", edges=list(self.edges), n_nodes=self.n, **options)
        if abs(self.cut_value(result.solution["partition"]) - result.objective) > 1e-6:
            raise ValidationError(f"{self.name}: the solver's cut does not have the value it reports")
        return result


@dataclass(frozen=True)
class JobShopInstance:
    """Jobs as ordered lists of (machine, duration); machines are numbered from 0 as in the file."""
    name: str
    machines: int
    jobs: tuple[tuple[tuple[int, float], ...], ...]
    comment: str = ""

    def evaluate(self, starts) -> dict[str, Any]:
        """Makespan of a table of start times, one row per job, and every violated constraint."""
        if len(starts) != len(self.jobs) or any(len(s) != len(j) for s, j in zip(starts, self.jobs)):
            raise ValidationError("one start time per operation is needed")
        problems, busy = [], {}
        for j, (row, job) in enumerate(zip(starts, self.jobs)):
            clock = 0.0
            for k, (s, (m, d)) in enumerate(zip(row, job)):
                if s < clock - 1e-6:
                    problems.append(f"job {j} operation {k} starts before the previous one ends")
                clock = s + d
                busy.setdefault(m, []).append((s, clock, j))
        for m, items in busy.items():
            items = sorted(i for i in items if i[1] > i[0])
            problems += [f"machine {m} runs jobs {a[2]} and {b[2]} at once" for a, b in zip(items, items[1:]) if b[0] < a[1] - 1e-6]
        return {"makespan": max(e for items in busy.values() for _, e, _ in items), "feasible": not problems, "violations": problems}

    def solve(self, **options: Any):
        from .registry import run
        result = run("manufacturing.job_shop_scheduling", jobs={f"j{k}": [list(op) for op in job] for k, job in enumerate(self.jobs)}, **options)
        starts = [[0.0] * len(job) for job in self.jobs]
        for op in result.solution["schedule"]:
            starts[int(op["job"][1:])][op["op"]] = op["start"]
        check = self.evaluate(starts)
        if not check["feasible"] or abs(check["makespan"] - result.solution["makespan"]) > 1e-6:
            raise ValidationError(f"{self.name}: the solver's schedule does not satisfy the instance: {check['violations'] or 'different makespan'}")
        return result


# --------------------------------------------------------------------- TSPLIB
def _text(text: str) -> str:
    if not isinstance(text, str):
        raise ValidationError("the file content must be text")
    if len(text) > MAX_BYTES:
        raise ResourceLimitExceeded("instance file size")
    return text


def _whole(value: str, what: str) -> int:
    try:
        number = float(value)
    except ValueError:
        raise ValidationError(f"{what} is not a number: {value!r}") from None
    if not math.isfinite(number) or number != int(number):
        raise ValidationError(f"{what} must be a whole number: {value!r}")
    return int(number)


def _real(value: str, what: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise ValidationError(f"{what} is not a number: {value!r}") from None
    if not math.isfinite(number):
        raise ValidationError(f"{what} must be finite")
    return number


def _split(text: str) -> tuple[dict[str, str], dict[str, list[list[str]]]]:
    fields: dict[str, str] = {}
    sections: dict[str, list[list[str]]] = {}
    current, ended = None, False
    for number, raw in enumerate(_text(text).splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if ended:
            raise ValidationError(f"line {number}: data after EOF")
        word = line.rstrip(": \t")
        if word == "EOF":
            ended = True
        elif word in SECTIONS:
            if word in sections:
                raise ValidationError(f"line {number}: {word} appears twice")
            current = sections[word] = []
        elif line[0].isalpha():
            key, colon, value = line.partition(":")
            key = key.strip()
            if not colon or key not in FIELDS:
                raise ValidationError(f"line {number}: unknown keyword {key!r}; nothing is skipped because it could be a constraint")
            if key == "COMMENT" and key in fields:
                fields[key] += "\n" + value.strip()
                continue
            if key in fields:
                raise ValidationError(f"line {number}: {key} appears twice")
            fields[key], current = value.strip(), None
        elif current is None:
            raise ValidationError(f"line {number}: data outside a section")
        else:
            current.append(line.split())
    return fields, sections


def _rows(rows, columns: int, n: int, what: str) -> list[list[str]]:
    """Rows 'node value ...' for every node exactly once, in node order."""
    out: list[Any] = [None] * n
    for row in rows:
        if len(row) != columns:
            raise ValidationError(f"{what}: expected {columns} columns, found {len(row)}")
        node = _whole(row[0], f"{what} node")
        if not 1 <= node <= n or out[node - 1] is not None:
            raise ValidationError(f"{what}: node {node} is unknown or repeated")
        out[node - 1] = row[1:]
    if None in out:
        raise ValidationError(f"{what}: node {out.index(None) + 1} is missing")
    return out


def _until_end(rows, what: str) -> list[int]:
    """Numbers of a section that is closed by -1."""
    numbers = [_whole(v, what) for row in rows for v in row]
    if not numbers or numbers[-1] != -1:
        raise ValidationError(f"{what} must end with -1")
    return numbers[:-1]


def _matrix(values: list[str], layout: str, n: int, kind: str) -> np.ndarray:
    numbers = np.array([_real(v, "EDGE_WEIGHT_SECTION") for v in values])
    if kind == "SOP" and len(numbers) == n * n + 1 and numbers[0] == n:
        numbers = numbers[1:]  # sequential ordering files repeat the dimension in front of the matrix
    if layout == "FULL_MATRIX":
        if len(numbers) != n * n:
            raise ValidationError(f"EDGE_WEIGHT_SECTION has {len(numbers)} numbers, a full matrix needs {n * n}")
        d = numbers.reshape(n, n).copy()
    elif layout in TRIANGLES:
        upper, by_row, diagonal = TRIANGLES[layout]
        # row by row through one triangle is column by column through the other
        rows, cols = np.triu_indices(n, 0 if diagonal else 1) if upper == by_row else np.tril_indices(n, 0 if diagonal else -1)
        if len(numbers) != len(rows):
            raise ValidationError(f"EDGE_WEIGHT_SECTION has {len(numbers)} numbers, {layout} needs {len(rows)}")
        if kind in {"ATSP", "SOP"}:
            raise ValidationError(f"{kind} needs a full matrix")
        d = np.zeros((n, n))
        d[rows, cols] = numbers
        d[cols, rows] = numbers
    else:
        raise ValidationError(f"unknown EDGE_WEIGHT_FORMAT {layout!r}")
    np.fill_diagonal(d, 0.0)  # a node is never followed by itself; files put 0, 9999 or similar here
    return d


def parse_tsplib95(text: str, *, max_nodes: int = 2000, rounded: bool = True) -> RoutingInstance | GraphInstance:
    """Read a TSPLIB95 problem (TSP, ATSP, CVRP, SOP or HCP).

    ``rounded=False`` keeps Euclidean distances unrounded, which some published CVRP results assume.
    """
    fields, sections = _split(text)
    kind = fields.get("TYPE", "").split()[0] if fields.get("TYPE") else ""
    if kind not in {"TSP", "ATSP", "CVRP", "SOP", "HCP"}:
        raise ValidationError(f"unsupported TYPE {kind!r}" + ("; use parse_tour" if kind == "TOUR" else ""))
    n = _whole(fields.get("DIMENSION", ""), "DIMENSION")
    if n < 2:
        raise ValidationError("DIMENSION must be at least 2")
    if n > max_nodes:
        raise ResourceLimitExceeded(f"{n} nodes; max_nodes is {max_nodes}")
    name = fields.get("NAME", "")
    routing_only = {"CAPACITY", "DISTANCE", "SERVICE_TIME", "VEHICLES"} & set(fields) | {"DEPOT_SECTION", "DEMAND_SECTION"} & set(sections)
    if kind != "CVRP" and routing_only:
        raise ValidationError(f"{', '.join(sorted(routing_only))} in a file of type {kind}")
    if "TOUR_SECTION" in sections:
        raise ValidationError("TOUR_SECTION in a problem file")
    if kind == "HCP":
        return GraphInstance(name, n, _edges(fields, sections, n), "HCP")
    if "EDGE_DATA_SECTION" in sections or "EDGE_DATA_FORMAT" in fields:
        raise FeatureNotAvailableError("routing on an incomplete graph (EDGE_DATA_SECTION) is not supported")

    points = None
    if "NODE_COORD_SECTION" in sections:
        rows = sections["NODE_COORD_SECTION"]
        width = 3 if fields.get("NODE_COORD_TYPE") == "THREED_COORDS" or fields.get("EDGE_WEIGHT_TYPE", "").endswith("3D") else 2
        points = np.array([[_real(v, "coordinate") for v in row] for row in _rows(rows, width + 1, n, "NODE_COORD_SECTION")])
    if "DISPLAY_DATA_SECTION" in sections:
        _rows(sections["DISPLAY_DATA_SECTION"], 3, n, "DISPLAY_DATA_SECTION")
    weights = fields.get("EDGE_WEIGHT_TYPE")
    if weights == "EXPLICIT":
        if "EDGE_WEIGHT_SECTION" not in sections:
            raise ValidationError("EDGE_WEIGHT_SECTION is missing")
        d = _matrix([v for row in sections["EDGE_WEIGHT_SECTION"] for v in row], fields.get("EDGE_WEIGHT_FORMAT", ""), n, kind)
    elif weights is None:
        raise ValidationError("EDGE_WEIGHT_TYPE is missing")
    else:
        if "EDGE_WEIGHT_SECTION" in sections or fields.get("EDGE_WEIGHT_FORMAT", "FUNCTION") != "FUNCTION":
            raise ValidationError(f"explicit weights together with EDGE_WEIGHT_TYPE {weights}")
        if points is None:
            raise ValidationError("NODE_COORD_SECTION is missing")
        d = tsplib_distances(points, weights, rounded=rounded)
    before = []
    if kind == "SOP":  # an entry -1 in row i, column j: j has to come before i
        before = [(int(j), int(i)) for i, j in zip(*np.where(d == -1))]
        d = np.where(d == -1, 0.0, d)
        for i, j in before:
            if (j, i) in before:
                raise ValidationError("contradicting precedences")
    if np.any(d < 0):
        raise ValidationError("negative edge weight")
    if kind in {"TSP", "CVRP"} and not np.array_equal(d, d.T):
        raise ValidationError(f"{kind} needs symmetric weights")

    fixed: list[tuple[int, int]] = []
    if "FIXED_EDGES_SECTION" in sections:
        ends = _until_end(sections["FIXED_EDGES_SECTION"], "FIXED_EDGES_SECTION")
        if len(ends) % 2 or any(not 1 <= v <= n for v in ends):
            raise ValidationError("FIXED_EDGES_SECTION needs pairs of known nodes")
        fixed = [(a - 1, b - 1) for a, b in zip(ends[::2], ends[1::2])]
    extra: dict[str, Any] = {}
    if kind == "CVRP":
        for key, present in (("CAPACITY", "CAPACITY" in fields), ("DEMAND_SECTION", "DEMAND_SECTION" in sections), ("DEPOT_SECTION", "DEPOT_SECTION" in sections)):
            if not present:
                raise ValidationError(f"{key} is missing")
        capacity = _real(fields["CAPACITY"], "CAPACITY")
        demands = tuple(_real(row[0], "demand") for row in _rows(sections["DEMAND_SECTION"], 2, n, "DEMAND_SECTION"))
        depots = _until_end(sections["DEPOT_SECTION"], "DEPOT_SECTION")
        if not depots or len(set(depots)) != len(depots) or any(not 1 <= v <= n for v in depots):
            raise ValidationError("DEPOT_SECTION needs known nodes, each once")
        if capacity < 0 or min(demands) < 0:
            raise ValidationError("capacity and demands must not be negative")
        if any(demands[v - 1] for v in depots):
            raise ValidationError("the demand of a depot must be 0")
        extra = {"capacity": capacity, "demands": demands, "depot": depots[0] - 1, "depots": tuple(v - 1 for v in depots)}
        if "VEHICLES" in fields:
            extra["vehicles"] = _whole(fields["VEHICLES"], "VEHICLES")
            if extra["vehicles"] < 1:
                raise ValidationError("VEHICLES must be positive")
        if "DISTANCE" in fields:
            extra["max_duration"] = _real(fields["DISTANCE"], "DISTANCE")
        if "SERVICE_TIME" in fields:
            service = _real(fields["SERVICE_TIME"], "SERVICE_TIME")
            extra["service_times"] = tuple(0.0 if v + 1 in depots else service for v in range(n))
        if min(extra.get("max_duration", 0), min(extra.get("service_times", (0,)))) < 0:
            raise ValidationError("DISTANCE and SERVICE_TIME must not be negative")
    return RoutingInstance(name, kind, d, tuple(range(1, n + 1)), fixed_edges=tuple(fixed), precedences=tuple(before), coordinates=points,
                           comment=fields.get("COMMENT", ""), **extra)


def _edges(fields, sections, n: int) -> tuple[tuple[int, int, float], ...]:
    layout, rows = fields.get("EDGE_DATA_FORMAT"), sections.get("EDGE_DATA_SECTION")
    unknown = set(sections) - {"EDGE_DATA_SECTION", "NODE_COORD_SECTION", "DISPLAY_DATA_SECTION"}
    if rows is None or unknown:
        raise ValidationError("EDGE_DATA_SECTION is missing" if rows is None else f"{sorted(unknown)} in a file of type HCP")
    numbers = _until_end(rows, "EDGE_DATA_SECTION")
    pairs = []
    if layout == "EDGE_LIST":
        if len(numbers) % 2:
            raise ValidationError("EDGE_DATA_SECTION needs pairs of nodes")
        pairs = list(zip(numbers[::2], numbers[1::2]))
    elif layout == "ADJ_LIST":
        start: int | None = None
        for v in numbers:
            if v == -1:
                start = None
            elif start is None:
                start = v
            else:
                pairs.append((start, v))
    else:
        raise ValidationError(f"unknown EDGE_DATA_FORMAT {layout!r}")
    if any(not 1 <= v <= n for e in pairs for v in e) or any(a == b for a, b in pairs):
        raise ValidationError("an edge names an unknown node or joins a node to itself")
    return tuple((a - 1, b - 1, 1.0) for a, b in sorted({(min(e), max(e)) for e in pairs}))


def parse_tour(text: str) -> list[list[int]]:
    """Tours of a TSPLIB95 TOUR file as lists of node numbers (counted from 1, as in the file)."""
    fields, sections = _split(text)
    if fields.get("TYPE") != "TOUR" or set(sections) != {"TOUR_SECTION"}:
        raise ValidationError("not a TOUR file")
    numbers = [_whole(v, "TOUR_SECTION") for row in sections["TOUR_SECTION"] for v in row]
    tours, current = [], []
    for v in numbers:
        if v == -1:
            if current:
                tours.append(current)
            current = []
        else:
            current.append(v)
    if current or not tours:
        raise ValidationError("every tour must end with -1")
    n = _whole(fields["DIMENSION"], "DIMENSION") if "DIMENSION" in fields else len(tours[0])
    if any(sorted(t) != list(range(1, n + 1)) for t in tours):
        raise ValidationError(f"a tour does not visit nodes 1 to {n} once each")
    return tours


# ------------------------------------------------------- Solomon, max-cut, job shop
def parse_solomon(text: str, *, rounding: str = "none", max_nodes: int = 2000) -> RoutingInstance:
    """Read Solomon's layout: VEHICLE (number, capacity) and CUSTOMER (number, x, y, demand, ready, due, service).

    ``rounding="one_decimal"`` cuts distances off after one decimal, the convention of the published exact results.
    """
    if rounding not in {"none", "one_decimal"}:
        raise ValidationError("rounding is 'none' or 'one_decimal'")
    lines = [line.strip() for line in _text(text).splitlines() if line.strip()]
    heads = [re.sub(r"[^A-Z]+", " ", line.upper()).strip() for line in lines]
    try:
        v, c = heads.index("VEHICLE"), heads.index("CUSTOMER")
    except ValueError:
        raise ValidationError("VEHICLE and CUSTOMER sections are needed") from None
    if v != 1 or c != 4 or heads[2] != "NUMBER CAPACITY" or heads[5:6] != ["CUST NO XCOORD YCOORD DEMAND READY TIME DUE DATE SERVICE TIME"]:
        raise ValidationError("the layout differs from Solomon's: name, VEHICLE, NUMBER CAPACITY, one row, CUSTOMER, column names, rows")
    fleet = lines[3].split()
    if len(fleet) != 2:
        raise ValidationError("the VEHICLE section needs a number and a capacity")
    vehicles, capacity = _whole(fleet[0], "number of vehicles"), _real(fleet[1], "capacity")
    rows = [[_real(x, "customer row") for x in line.split()] for line in lines[6:]]
    if not 2 <= len(rows) <= max_nodes:
        raise ResourceLimitExceeded(f"{len(rows)} rows; between 2 and {max_nodes} are read")
    if any(len(r) != 7 for r in rows) or [r[0] for r in rows] != list(range(len(rows))):
        raise ValidationError("each customer row has 7 numbers and the first one counts up from 0")
    table = np.array(rows)
    if vehicles < 1 or capacity < 0 or np.any(table[:, 3:] < 0) or np.any(table[:, 4] > table[:, 5]) or table[0, 3] or table[0, 6]:
        raise ValidationError("a demand, time window or service time is impossible")
    d = tsplib_distances(table[:, 1:3], "EUC_2D", rounded=False)
    if rounding == "one_decimal":
        d = np.floor(d * 10 + 1e-9) / 10
    return RoutingInstance(lines[0], "VRPTW", d, tuple(range(len(rows))), capacity=capacity, demands=tuple(table[:, 3]), vehicles=vehicles,
                           service_times=tuple(table[:, 6]), time_windows=tuple((float(a), float(b)) for a, b in table[:, 4:6]), coordinates=table[:, 1:3])


def parse_maxcut(text: str, *, name: str = "", max_nodes: int = 100_000, max_edges: int = 2_000_000) -> GraphInstance:
    """Read a graph as "nodes edges" followed by one "i j weight" line per edge; nodes count from 1, weights may be negative."""
    rows = [line.split() for line in _text(text).splitlines() if line.strip()]
    if not rows or len(rows[0]) != 2:
        raise ValidationError("the first line must be: nodes edges")
    n, m = _whole(rows[0][0], "number of nodes"), _whole(rows[0][1], "number of edges")
    if not 1 <= n <= max_nodes or not 0 <= m <= max_edges:
        raise ResourceLimitExceeded("graph size")
    if len(rows) - 1 != m:
        raise ValidationError(f"{len(rows) - 1} edges found, {m} announced")
    edges, seen = [], set()
    for row in rows[1:]:
        if len(row) != 3:
            raise ValidationError("an edge line must be: node node weight")
        a, b, w = _whole(row[0], "node"), _whole(row[1], "node"), _real(row[2], "weight")
        if not (1 <= a <= n and 1 <= b <= n) or a == b or frozenset((a, b)) in seen:
            raise ValidationError(f"edge {a}-{b} is repeated, a loop, or names an unknown node")
        seen.add(frozenset((a, b)))
        edges.append((min(a, b) - 1, max(a, b) - 1, w))
    return GraphInstance(name, n, tuple(edges))


def parse_jobshop(text: str, name: str | None = None) -> JobShopInstance:
    """Read an OR-Library job shop: "jobs machines", then one line of machine/duration pairs per job.

    A library file holds many instances, each announced by "instance <name>"; choose one with ``name``.
    """
    found = {}
    current, body = None, []
    for line in [*(_text(text).splitlines()), " instance "]:
        words = line.split()
        if words[:1] == ["instance"] and len(words) <= 2:
            if body:
                found[current or ""] = body
            current, body = (words[1] if len(words) == 2 else None), []
        elif words and not set(words[0]) <= {"+", "-"}:
            body.append(words)
    numeric = {k: v for k, v in found.items() if any(re.fullmatch(r"\d+", w) for row in v for w in row[:1])}
    if name is None:
        named = [k for k in numeric if k]
        if len(named) > 1 or not numeric:
            raise ValidationError(f"choose one of the instances by name: {', '.join(named[:10])}" if named else "no job-shop instance found")
        name = named[0] if named else ""
    if name not in numeric:
        raise ValidationError(f"no instance {name!r} in this file")
    rows = numeric[name]
    comment = []
    while rows and not (len(rows[0]) == 2 and all(re.fullmatch(r"\d+", w) for w in rows[0])):
        comment.append(" ".join(rows[0]))
        rows = rows[1:]
    if not rows:
        raise ValidationError("the line with the numbers of jobs and machines is missing")
    n, m = int(rows[0][0]), int(rows[0][1])
    if not 1 <= n <= 1000 or not 1 <= m <= 1000:
        raise ResourceLimitExceeded("job-shop size")
    if len(rows) - 1 != n:
        raise ValidationError(f"{len(rows) - 1} job lines found, {n} announced")
    jobs = []
    for k, row in enumerate(rows[1:]):
        values = [_whole(v, f"job {k}") for v in row]
        if len(values) != 2 * m or min(values) < 0 or sorted(values[::2]) != list(range(m)):
            raise ValidationError(f"job {k} must visit each of the {m} machines once and have durations of at least 0")
        jobs.append(tuple((a, float(b)) for a, b in zip(values[::2], values[1::2])))
    return JobShopInstance(name, m, tuple(jobs), " ".join(comment))


def load_instance(path, format: str | None = None, **options: Any):
    """Read an instance file. ``format`` is tsplib, solomon, maxcut or jobshop; without it the content decides."""
    path = Path(path)
    if not path.is_file():
        raise ValidationError(f"no file {path}")
    if path.stat().st_size > MAX_BYTES:
        raise ResourceLimitExceeded("instance file size")
    text = path.read_text(encoding="utf-8", errors="strict")
    if format is None:
        if re.search(r"^\s*TYPE\s*:", text, re.M):
            format = "tsplib"
        elif re.search(r"^\s*VEHICLE\s*$", text, re.M | re.I) and re.search(r"^\s*CUSTOMER\s*$", text, re.M | re.I):
            format = "solomon"
        elif re.search(r"^\s*instance\s+\S+\s*$", text, re.M):
            format = "jobshop"
        else:
            raise ValidationError("the layout is not recognised; say which it is with format='maxcut' or format='jobshop'")
    readers = {"tsplib": parse_tsplib95, "solomon": parse_solomon, "maxcut": parse_maxcut, "jobshop": parse_jobshop}
    if format not in readers:
        raise ValidationError(f"format must be one of {', '.join(readers)}")
    if format == "maxcut":
        options.setdefault("name", path.stem)
    return readers[format](text, **options)
