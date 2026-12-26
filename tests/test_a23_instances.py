"""Standard instance files. The numbers of burma14, ulysses16, P-n16-k8, C101 and ft06 are those of the public benchmark files
(TSPLIB95, CVRPLIB, OR-Library), and the optima are the published ones; the tour optima are proved again here by dynamic programming."""
import numpy as np
import pytest

import sansqrit as sq
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, SansqritError, ValidationError
from sansqrit.instances_a23 import (load_instance, parse_jobshop, parse_maxcut, parse_solomon, parse_tour, parse_tsplib95, tsplib_distances)

BURMA14 = """NAME: burma14
TYPE: TSP
COMMENT: 14-Staedte in Burma (Zaw Win)
DIMENSION: 14
EDGE_WEIGHT_TYPE: GEO
EDGE_WEIGHT_FORMAT: FUNCTION\x20
DISPLAY_DATA_TYPE: COORD_DISPLAY
NODE_COORD_SECTION
   1  16.47       96.10
   2  16.47       94.44
   3  20.09       92.54
   4  22.39       93.37
   5  25.23       97.24
   6  22.00       96.05
   7  20.47       97.02
   8  17.20       96.29
   9  16.30       97.38
  10  14.05       98.12
  11  16.53       97.38
  12  21.52       95.59
  13  19.41       97.13
  14  20.09       94.55
EOF
"""
ULYSSES16 = """NAME: ulysses16.tsp
TYPE: TSP
COMMENT: Odyssey of Ulysses (Groetschel/Padberg)
DIMENSION: 16
EDGE_WEIGHT_TYPE: GEO
DISPLAY_DATA_TYPE: COORD_DISPLAY
NODE_COORD_SECTION
 1 38.24 20.42
 2 39.57 26.15
 3 40.56 25.32
 4 36.26 23.12
 5 33.48 10.54
 6 37.56 12.19
 7 38.42 13.11
 8 37.52 20.44
 9 41.23 9.10
 10 41.17 13.05
 11 36.08 -5.21
 12 38.47 15.13
 13 38.15 15.35
 14 37.51 15.17
 15 35.49 14.32
 16 39.36 19.56
 EOF
"""
PN16 = """NAME : P-n16-k8
COMMENT : (Augerat et al, No of trucks: 8, Optimal value: 450)
TYPE : CVRP
DIMENSION : 16
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 35
NODE_COORD_SECTION
 1 30 40
 2 37 52
 3 49 49
 4 52 64
 5 31 62
 6 52 33
 7 42 41
 8 52 41
 9 57 58
 10 62 42
 11 42 57
 12 27 68
 13 43 67
 14 58 48
 15 58 27
 16 37 69
DEMAND_SECTION
1 0
2 19
3 30
4 16
5 23
6 11
7 31
8 15
9 28
10 8
11 8
12 7
13 14
14 6
15 19
16 11
DEPOT_SECTION
 1
 -1
EOF
"""
C101_25 = """C101

VEHICLE
NUMBER     CAPACITY
  25         200

CUSTOMER
CUST NO.  XCOORD.   YCOORD.    DEMAND   READY TIME  DUE DATE   SERVICE   TIME

0 40 50 0 0 1236 0
1 45 68 10 912 967 90
2 45 70 30 825 870 90
3 42 66 10 65 146 90
4 42 68 10 727 782 90
5 42 65 10 15 67 90
6 40 69 20 621 702 90
7 40 66 20 170 225 90
8 38 68 20 255 324 90
9 38 70 10 534 605 90
10 35 66 10 357 410 90
11 35 69 10 448 505 90
12 25 85 20 652 721 90
13 22 75 30 30 92 90
14 22 85 10 567 620 90
15 20 80 40 384 429 90
16 20 85 40 475 528 90
17 18 75 20 99 148 90
18 15 75 20 179 254 90
19 15 80 10 278 345 90
20 30 50 10 10 73 90
21 30 52 20 914 965 90
22 28 52 20 812 883 90
23 28 55 10 732 777 90
24 25 50 10 65 144 90
25 25 52 40 169 224 90
"""
FT06 = """ This file contains a set of job-shop test instances.
 +++++++++++++++++++++++++++++
 instance tiny
 +++++++++++++++++++++++++++++
 two jobs
 2 2
 0 3 1 2
 1 2 0 1
 +++++++++++++++++++++++++++++
 instance ft06
 +++++++++++++++++++++++++++++
 Fisher and Thompson 6x6 instance, alternate name (mt06)
 6 6
 2  1  0  3  1  6  3  7  5  3  4  6
 1  8  2  5  4 10  5 10  0 10  3  4
 2  5  3  4  5  8  0  9  1  1  4  7
 1  5  0  5  2  5  3  3  4  8  5  9
 2  9  1  3  4  5  5  4  0  3  3  1
 1  3  3  3  5  9  0 10  4  4  2  1
"""


def shortest_tour(D):
    """Held-Karp dynamic programming: a proof, independent of every solver in the package."""
    n, E = len(D), D[1:, 1:]
    m = n - 1
    C = np.full((1 << m, m), np.inf)
    C[1 << np.arange(m), np.arange(m)] = D[0, 1:]
    outside = ~(np.arange(1 << m)[:, None] >> np.arange(m)) & 1
    for S in range(1, 1 << m):
        best = (C[S][:, None] + E).min(0)
        for j in np.flatnonzero(outside[S]):
            if best[j] < C[S | 1 << j, j]:
                C[S | 1 << j, j] = best[j]
    return float((C[-1] + D[1:, 0]).min())


@pytest.mark.parametrize("text, optimum", [(BURMA14, 3323), (ULYSSES16, 6859)], ids=["burma14", "ulysses16"])
def test_published_tour_optima_are_reproduced(text, optimum):
    inst = parse_tsplib95(text)
    assert shortest_tour(inst.distances) == optimum
    pytest.importorskip("ortools")
    r = inst.solve(time_limit=2)
    assert r.feasible and r.objective == optimum
    stops = r.solution["routes"][0]["stops"]
    assert sorted(map(int, stops)) == list(range(2, inst.size + 1))


def test_published_cvrp_optimum():
    inst = parse_tsplib95(PN16)
    assert inst.capacity == 35 and sum(inst.demands) == 246 and inst.vehicles is None
    assert "vehicle capacity" in inst.constraints()
    heuristic = inst.solve(solver="heuristic-savings")
    assert heuristic.objective >= 450
    pytest.importorskip("ortools")
    assert inst.solve(time_limit=3).objective == 450
    with pytest.raises(SansqritError):  # 246 units do not fit into seven vehicles of 35
        inst.solve(vehicles=7)


def test_distance_functions_by_hand():
    p = [(0, 0), (3, 4), (1, 1)]
    assert tsplib_distances(p, "EUC_2D").tolist() == [[0, 5, 1], [5, 0, 4], [1, 4, 0]]
    assert tsplib_distances(p, "EUC_2D", rounded=False)[0, 2] == pytest.approx(2 ** .5)
    assert tsplib_distances(p, "CEIL_2D").tolist() == [[0, 5, 2], [5, 0, 4], [2, 4, 0]]
    assert tsplib_distances(p, "MAN_2D")[0].tolist() == [0, 7, 2] and tsplib_distances(p, "MAX_2D")[0].tolist() == [0, 4, 1]
    assert tsplib_distances([(0, 0), (.5, 2.4)], "MAX_2D")[0, 1] == 2 and tsplib_distances([(0, 0), (.5, 1)], "MAN_2D")[0, 1] == 2
    # ATT: sqrt(25/10) = 1.58 -> nearest 2; sqrt(14.4) = 3.79 -> 4; sqrt(1.6) = 1.26 -> nearest 1 is too small -> 2
    assert tsplib_distances(p, "ATT")[0, 1] == 2 and tsplib_distances([(0, 0), (12, 0)], "ATT")[0, 1] == 4 and tsplib_distances([(0, 0), (4, 0)], "ATT")[0, 1] == 2
    q = [(0, 0, 0), (1, 2, 2), (2, 3, 6)]
    assert [tsplib_distances(q, k)[0].tolist() for k in ("EUC_3D", "MAN_3D", "MAX_3D")] == [[0, 3, 7], [0, 5, 11], [0, 2, 6]]
    with pytest.raises(FeatureNotAvailableError):
        tsplib_distances(q, "XRAY1")
    with pytest.raises(ValidationError):
        tsplib_distances(q, "EUC_2D")


LAYOUTS = {"FULL_MATRIX": "0 1 2 3 1 0 4 5 2 4 0 6 3 5 6 0", "UPPER_ROW": "1 2 3 4 5 6", "LOWER_ROW": "1 2 4 3 5 6", "UPPER_DIAG_ROW": "0 1 2 3 0 4 5 0 6 0",
           "LOWER_DIAG_ROW": "0 1 0 2 4 0 3 5 6 0", "UPPER_COL": "1 2 4 3 5 6", "LOWER_COL": "1 2 3 4 5 6", "UPPER_DIAG_COL": "0 1 0 2 4 0 3 5 6 0", "LOWER_DIAG_COL": "0 1 2 3 0 4 5 0 6 0"}


def explicit(layout, numbers, kind="TSP", extra=""):
    return f"NAME: m\nTYPE: {kind}\nDIMENSION: 4\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: {layout}\nEDGE_WEIGHT_SECTION\n{numbers}\n{extra}EOF\n"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_matrix_layouts(layout):
    D = parse_tsplib95(explicit(layout, LAYOUTS[layout])).distances
    assert D.tolist() == [[0, 1, 2, 3], [1, 0, 4, 5], [2, 4, 0, 6], [3, 5, 6, 0]]
    with pytest.raises(ValidationError):
        parse_tsplib95(explicit(layout, LAYOUTS[layout] + " 7"))


def test_directed_tour_keeps_directions():
    inst = parse_tsplib95(explicit("FULL_MATRIX", "9 1 9 9 9 9 1 9 9 9 9 1 1 9 9 9", "ATSP"))
    r = inst.solve(solver="highs")
    assert r.objective == 4 and r.solution["routes"][0]["stops"] == ["2", "3", "4"]
    assert inst.evaluate([[3, 2, 1]])["cost"] == 36


def test_every_constraint_is_kept_and_checked():
    fixed = parse_tsplib95(explicit("UPPER_ROW", "1 2 3 4 5 6", extra="FIXED_EDGES_SECTION\n2 4\n-1\n"))
    assert "fixed edges" in fixed.constraints()
    assert fixed.evaluate([[1, 2, 3]])["violations"] == ["fixed edge 2-4 is not used"] and fixed.evaluate([[2, 1, 3]])["feasible"]
    with pytest.raises(FeatureNotAvailableError, match="fixed edges"):
        fixed.solve()
    sop = parse_tsplib95(explicit("FULL_MATRIX", "4\n0 1 2 3 -1 0 4 5 -1 -1 0 6 -1 -1 -1 0", "SOP"))
    assert (1, 2) in sop.precedences and sop.evaluate([[0, 1, 2, 3]]) == {"cost": 11.0, "feasible": True, "violations": [], "routes": 1}
    assert "node 2 must come before node 3" in sop.evaluate([[0, 2, 1, 3]])["violations"]
    with pytest.raises(FeatureNotAvailableError, match="precedences"):
        sop.solve()
    two = parse_tsplib95(PN16.replace(" 1\n -1", " 1\n 2\n -1").replace("\n2 19\n", "\n2 0\n"))
    with pytest.raises(FeatureNotAvailableError, match="choice of depot"):
        two.solve()


def test_depot_that_is_not_the_first_node():
    text = PN16.replace("DEPOT_SECTION\n 1\n", "DEPOT_SECTION\n 16\n").replace("\n1 0\n", "\n1 11\n").replace("\n16 11\n", "\n16 0\n")
    inst = parse_tsplib95(text)
    r = inst.solve(solver="heuristic-savings")
    assert inst.depot == 15 and r.solution["depot"] == "16" and sorted(int(s) for x in r.solution["routes"] for s in x["stops"]) == list(range(1, 16))


def test_route_duration_includes_service_time():
    free = parse_tsplib95(PN16).solve(solver="heuristic-savings")
    longest = max(r["distance"] for r in free.solution["routes"])
    limited = parse_tsplib95(PN16.replace("CAPACITY : 35", "CAPACITY : 35\nDISTANCE : 85\nSERVICE_TIME : 10\nVEHICLES : 15"))
    assert limited.constraints()[-1] == "route duration" and limited.vehicles == 15
    r = limited.solve(solver="heuristic-savings")
    for x in r.solution["routes"]:
        assert x["distance"] + 10 * len(x["stops"]) <= 85
    broken = limited.evaluate([x["stops"] for x in free.solution["routes"]], labelled=True)
    assert longest > 75 and not broken["feasible"] and "duration" in broken["violations"][0]
    only_distance = parse_tsplib95(PN16.replace("CAPACITY : 35", "CAPACITY : 35\nDISTANCE : 76"))
    r = only_distance.solve(solver="heuristic-savings")
    assert max(x["distance"] for x in r.solution["routes"]) <= 76
    with pytest.raises(SansqritError):
        parse_tsplib95(PN16.replace("CAPACITY : 35", "CAPACITY : 35\nDISTANCE : 0")).solve(solver="heuristic-savings")


@pytest.mark.parametrize("old, new", [
    ("CAPACITY : 35\n", ""), ("CAPACITY : 35", "CAPACITY : 35\nMAX_STOPS : 3"), ("CAPACITY : 35", "CAPACITY : 35\nCAPACITY : 40"), (" 16 37 69\n", ""), (" 16 37 69\n", " 15 37 69\n"),
    ("\n1 0\n", "\n1 5\n"), (" -1\nEOF", "EOF"), ("DEMAND_SECTION", "PICKUP_SECTION"), ("EUC_2D", "SPECIAL"), ("EOF\n", "EOF\n17 1 1\n"), ("DIMENSION : 16", "DIMENSION : 1"),
    ("TYPE : CVRP", "TYPE : TSP"), ("TYPE : CVRP", "TYPE : PDPTW"), (" 2 37 52", " 2 37 nan"), (" 2 37 52", " 2 37 52 9"), ("\n2 19\n", "\n2 -19\n")])
def test_malformed_or_unknown_content_is_refused(old, new):
    assert old in PN16
    with pytest.raises(SansqritError):
        parse_tsplib95(PN16.replace(old, new, 1))


def test_size_limits():
    with pytest.raises(ResourceLimitExceeded):
        parse_tsplib95(PN16, max_nodes=10)
    with pytest.raises(ResourceLimitExceeded):
        parse_maxcut("5 1\n1 2 1\n", max_nodes=4)


def test_graph_and_tour_files():
    head = "NAME: h\nTYPE: HCP\nDIMENSION: 4\nEDGE_DATA_FORMAT: {}\nEDGE_DATA_SECTION\n{}\nEOF\n"
    a = parse_tsplib95(head.format("EDGE_LIST", "1 2\n2 3\n3 4\n4 1\n-1"))
    b = parse_tsplib95(head.format("ADJ_LIST", "1 2 4 -1\n2 3 -1\n3 4 -1\n-1"))
    assert a.edges == b.edges == ((0, 1, 1), (0, 3, 1), (1, 2, 1), (2, 3, 1))
    assert a.is_hamiltonian_cycle([0, 1, 2, 3]) and not a.is_hamiltonian_cycle([0, 2, 1, 3])
    with pytest.raises(FeatureNotAvailableError):
        a.solve()
    tour = "NAME: t\nTYPE: TOUR\nDIMENSION: 4\nTOUR_SECTION\n1 3\n2 4 -1\n-1\nEOF\n"
    assert parse_tour(tour) == [[1, 3, 2, 4]]
    for bad in (tour.replace("2 4 -1\n-1", "2 4"), tour.replace("1 3", "1 1")):
        with pytest.raises(ValidationError):
            parse_tour(bad)
    assert parse_tsplib95(explicit("UPPER_ROW", "1 2 3 4 5 6")).evaluate([parse_tour(tour)[0]], labelled=True)["cost"] == 2 + 4 + 5 + 3


def test_time_window_instance():
    inst = parse_solomon(C101_25)
    assert inst.size == 26 and inst.vehicles == 25 and inst.service_times[1] == 90 and inst.time_windows[13] == (30, 92)
    r = inst.solve(solver="heuristic-savings")
    assert r.feasible and len(r.solution["routes"]) <= 25
    late = inst.evaluate([[1, 5], *[[k] for k in range(2, 26) if k != 5]])
    assert late["violations"] == ["route 0 reaches node 5 too late"]
    for old, new in (("25         200", "25"), ("\n7 40", "\n8 40"), ("CUST NO.  XCOORD.", "CUST NO.  LATITUDE"), ("170 225", "225 170")):
        with pytest.raises(SansqritError):
            parse_solomon(C101_25.replace(old, new, 1))


def test_maxcut_layout():
    inst = parse_maxcut("4 5\n1 2 1\n2 3 1\n3 4 1\n1 4 1\n1 3 -2\n", name="square")
    r = inst.solve()
    assert r.objective == 4 == inst.cut_value(r.solution["partition"])
    for bad in ("4 2\n1 2 1\n", "4 1\n1 5 1\n", "4 1\n2 2 1\n", "4 2\n1 2 1\n2 1 1\n", "4 1\n1 2\n", ""):
        with pytest.raises(SansqritError):
            parse_maxcut(bad)


def test_job_shop_library_file():
    inst = parse_jobshop(FT06, "ft06")
    assert inst.machines == 6 and inst.jobs[0][:2] == ((2, 1), (0, 3)) and "Fisher" in inst.comment
    r = inst.solve()
    assert r.solution["makespan"] == 55 and r.status == "optimal"
    assert parse_jobshop(FT06, "tiny").solve().solution["makespan"] == 5
    clash = parse_jobshop(FT06, "tiny").evaluate([[0, 3], [0, 2]])
    assert not clash["feasible"] and "machine 0" in clash["violations"][0]
    for bad in (None, "ft10"):
        with pytest.raises(ValidationError):
            parse_jobshop(FT06, bad)
    for old, new in ((" 0 3 1 2\n", " 0 3 0 2\n"), (" 0 3 1 2\n", ""), (" 0 3 1 2\n", " 0 3 1\n")):
        with pytest.raises(ValidationError):
            parse_jobshop(FT06.replace(old, new), "tiny")


def test_files_are_recognised_by_content(tmp_path):
    for name, text, kind in (("a.vrp", PN16, "CVRP"), ("b.txt", C101_25, "VRPTW"), ("c.tsp", BURMA14, "TSP")):
        (tmp_path / name).write_text(text, encoding="utf-8")
        assert load_instance(tmp_path / name).kind == kind
    (tmp_path / "j.txt").write_text(FT06, encoding="utf-8")
    assert load_instance(tmp_path / "j.txt", name="ft06").machines == 6
    (tmp_path / "g.txt").write_text("2 1\n1 2 1\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="format="):
        load_instance(tmp_path / "g.txt")
    assert load_instance(tmp_path / "g.txt", format="maxcut").name == "g"


def test_routing_solver_respects_tight_fractional_times():
    """Times used to be rounded to 0.001, so a chain of exact fits could end up late."""
    pytest.importorskip("ortools")
    rng = np.random.default_rng(3)
    for k in range(6):
        pts = rng.uniform(0, 10, (9, 2))
        D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
        t, windows = 0.0, [(0.0, 1000.0)]
        for j in range(1, 9):
            t += D[j - 1, j]
            windows.append((t if k % 2 else 0.0, t))  # only the order 1, 2, ... 8 can work
        r = sq.run("logistics.vehicle_routing", distance_matrix=D, demands=[0] + [1] * 8, vehicles=[8], time_windows=windows, solver="ortools-routing", time_limit=1)
        assert r.feasible and [int(v) for v in r.solution["routes"][0]["stops"]] == list(range(1, 9))
        assert all(a <= windows[int(s)][1] + 1e-6 for x in r.solution["routes"] for s, a in zip(x["stops"], x["arrivals"]))
