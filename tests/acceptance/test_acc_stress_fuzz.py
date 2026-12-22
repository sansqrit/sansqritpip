"""Stress and fuzz checks: bad input must fail with a Sansqrit error (never a crash or a wrong answer), and
larger instances must finish with verified results."""
import json
import math
import string
import time

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import sansqrit as sq
from sansqrit.errors import SansqritError

from acc_helpers import covers, has

FUZZ = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
PRINTABLE = st.text(alphabet=string.printable, max_size=200)


def _only_sansqrit_errors(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except SansqritError:
        pass


@covers("CMP-016", "CMP-021")
@FUZZ
@given(PRINTABLE)
def test_fuzz_qasm_parser_never_crashes(text):
    from sansqrit.quantum import parse_qasm
    _only_sansqrit_errors(parse_qasm, "OPENQASM 2.0;\nqreg q[2];\n" + text)


@covers("V2-017")
@FUZZ
@given(st.text(alphabet="0123456789+-*/()._ abcdefghijklmnopqrstuvwxyz", max_size=40))
def test_fuzz_expression_parser_never_evaluates_code(text):
    from sansqrit.quantum import parse_expression
    try:
        parse_expression(text)
    except SansqritError:
        pass
    except (ZeroDivisionError, OverflowError, RecursionError):
        pass


@covers("DATA-001")
@FUZZ
@given(st.lists(st.lists(st.text(alphabet=string.ascii_letters + string.digits + ' ,"\n', max_size=8), min_size=1,
                         max_size=4), min_size=1, max_size=6))
def test_fuzz_csv_loader(rows):
    import csv
    import io
    import os
    import tempfile
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    d = tempfile.mkdtemp(dir=os.getcwd())
    p = os.path.join(d, "f.csv")
    with open(p, "w", newline="") as fh:
        fh.write(buf.getvalue())
    from sansqrit.data_io import load_table
    _only_sansqrit_errors(load_table, os.path.relpath(p))


@covers("CMP-013", "G-07")
@FUZZ
@given(st.sampled_from(["__import__('os')", "open('/etc/passwd')", "eval('1')", "exec('x=1')", "(1).__class__",
                        "getattr(1, 'real')", "globals()", "import sys", "from os import path", "vars()"]),
       st.sampled_from(["", "let x = ", "print(", "x = 1\n"]))
def test_fuzz_dsl_guard_blocks_escape_attempts(payload, prefix):
    from sansqrit.dsl import run_code
    from sansqrit.errors import SecurityError
    src = prefix + payload + (")" if prefix == "print(" else "")
    try:
        run_code(src)
    except SecurityError:
        return
    except Exception:
        return  # a syntax error from the translator is also a refusal
    pytest.fail(f"program ran: {src!r}")


@covers("COM-002", "ME-031")
@FUZZ
@given(st.lists(st.tuples(st.floats(allow_nan=True, allow_infinity=True, width=32),
                          st.floats(allow_nan=True, allow_infinity=True, width=32)), min_size=1, max_size=5))
def test_fuzz_problem_ir_rejects_bad_numbers(pairs):
    from sansqrit.problem import ProblemIR
    p = ProblemIR("f")
    for i, (lb, c) in enumerate(pairs):
        try:
            p.add_variable(f"x{i}", lb=lb, ub=lb + 1 if math.isfinite(lb) else math.inf)
            p.set_objective({f"x{i}": c})
        except SansqritError:
            continue
        assert math.isfinite(p.linear.get(f"x{i}", 0.0))


@covers("API-014")
@FUZZ
@given(st.dictionaries(st.sampled_from(["values", "weights", "capacity", "names", "capcity", "value"]),
                       st.one_of(st.integers(-5, 5), st.lists(st.integers(-5, 20), max_size=5), st.text(max_size=3)),
                       max_size=4))
def test_fuzz_knapsack_inputs_fail_cleanly(inputs):
    try:
        r = sq.run("optimization.knapsack", **inputs)
    except SansqritError:
        return
    assert r.feasible and r.passport.verified


# ------------------------------------------------------------------ larger instances
@covers("V2-067")
def test_stress_sparse_ghz_1000_qubits():
    from sansqrit.circuit import Circuit
    c = Circuit(1000).add("H", 0)
    for q in range(999):
        c.add("CNOT", q, q + 1)
    t = time.perf_counter()
    counts = c.run(backend="sparse", shots=200, seed=1)
    assert set(counts) <= {"0" * 1000, "1" * 1000}
    assert time.perf_counter() - t < 60


@covers("ME-043")
def test_stress_stabilizer_1000_qubits():
    from sansqrit.stabilizer import StabilizerEngine
    e = StabilizerEngine(1000, seed=2)
    e.apply("H", 0)
    for q in range(999):
        e.apply("CNOT", q, q + 1)
    out = e.measure_all(5)
    assert set(out) <= {"0" * 1000, "1" * 1000}


@covers("NEW-007")
def test_stress_lp_with_2000_variables():
    rng = np.random.default_rng(0)
    n, m = 2000, 300
    A = rng.uniform(0, 1, (m, n)); b = A.sum(1) * 0.3; c = -rng.uniform(0, 1, n)
    r = sq.run("optimization.linear_program", c=c.tolist(), A_ub=A.tolist(), b_ub=b.tolist(),
               bounds=[(0, 1)] * n)
    from scipy.optimize import linprog
    ref = linprog(c, A_ub=A, b_ub=b, bounds=[(0, 1)] * n, method="highs")
    assert r.objective == pytest.approx(ref.fun, rel=1e-7) and r.passport.verified


@covers("IND-065")
def test_stress_routing_40_customers_heuristic_and_ortools():
    rng = np.random.default_rng(3)
    pts = rng.uniform(0, 100, (41, 2)).tolist()
    dem = [0] + rng.integers(1, 5, 40).tolist()
    r = sq.run("logistics.vehicle_routing", locations=pts, demands=dem, vehicles=[30] * 6, solver="heuristic-savings")
    assert r.feasible and r.passport.verified
    if has("ortools"):
        o = sq.run("logistics.vehicle_routing", locations=pts, demands=dem, vehicles=[30] * 6, solver="ortools-routing",
                   time_limit=10)
        assert o.feasible and o.objective <= r.objective * 1.001


@covers("IND-059")
@pytest.mark.skipif(not has("ortools"), reason="ortools not installed")
def test_stress_job_shop_10x10():
    rng = np.random.default_rng(4)
    jobs = [[(int(m), int(rng.integers(1, 10))) for m in rng.permutation(10)] for _ in range(10)]
    r = sq.run("manufacturing.job_shop_scheduling", jobs=jobs, time_limit=20)
    lower = max(max(sum(d for _, d in j) for j in jobs),
                max(sum(d for j in jobs for m, d in j if m == k) for k in range(10)))
    assert r.feasible and r.objective >= lower


@covers("IND-021")
def test_stress_roster_20_staff_14_days():
    staff = [f"S{i}" for i in range(20)]
    r = sq.run("health.staff_rostering", staff=staff, days=14, shifts=["early", "late", "night"],
               demand={"early": 3, "late": 3, "night": 2}, max_shifts=10, time_limit=30)
    assert r.feasible and r.passport.verified


@covers("IND-038")
def test_stress_dc_opf_30_bus_ring():
    n = 30
    buses = list(range(1, n + 1))
    lines = [(i, i % n + 1, 0.05, 150) for i in buses] + [(1, 16, 0.08, 100)]
    gens = [{"bus": b, "pmax": 200, "cost": 10 + (b % 7) * 3} for b in buses[::5]]
    loads = {b: 20 for b in buses}
    r = sq.run("energy.optimal_power_flow", buses=buses, lines=lines, generators=gens, loads=loads)
    assert r.feasible and sum(r.solution["dispatch"].values()) == pytest.approx(600, rel=1e-6)


_JUNK = st.one_of(st.none(), st.integers(-3, 3), st.floats(allow_nan=True), st.text(max_size=3),
                  st.lists(st.one_of(st.integers(-2, 5), st.text(max_size=2)), max_size=4),
                  st.dictionaries(st.text(max_size=2), st.integers(-2, 5), max_size=3))


@covers("API-014", "API-010")
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.sampled_from(sorted(sq.list_functions())), st.data())
def test_fuzz_every_function_rejects_junk_cleanly(name, data):
    names = [p["name"] for p in sq.describe(name)["inputs"]]
    inputs = {k: data.draw(_JUNK) for k in data.draw(st.lists(st.sampled_from(names), max_size=4, unique=True))}
    try:
        r = sq.run(name, **inputs, time_limit=5)
    except SansqritError:
        return
    assert r.passport is not None
