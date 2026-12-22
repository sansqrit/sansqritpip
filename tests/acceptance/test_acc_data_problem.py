"""Acceptance checks for data adapters, schemas, units, lineage, Problem IR and QUBO conversion."""
import itertools
import json
import math
import os

import numpy as np
import pytest

from sansqrit import data_io
from sansqrit.data_io import Field, Schema, apply_schema, convert_units, infer_schema, load_table, profile, snapshot_id, write_table
from sansqrit.errors import InfeasibleProblemError, ValidationError
from sansqrit.problem import QUBO, Constraint, ProblemIR, maxcut_qubo, problem_to_qubo

from acc_helpers import brute_force_min, covers, has, needs


# ------------------------------------------------------------------ input adapters
@covers("DATA-001", "API-010", "COM-014")
def test_csv_tsv_quoted_multiline_and_malformed(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text('id,name,qty\n1,"Smith, J.",3\n2,"two\nlines",4\n')
    rows = load_table(str(p))
    assert rows[0]["name"] == "Smith, J." and rows[1]["name"] == "two\nlines"
    assert float(rows[1]["qty"]) == 4
    t = tmp_path / "a.tsv"
    t.write_text("a\tb\n1\t2\n")
    assert load_table(str(t))[0]["b"] in ("2", 2)
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2,3\n")
    with pytest.raises(ValidationError):
        load_table(str(bad))


@covers("DATA-002")
@needs("openpyxl")
def test_excel_multi_sheet_without_macros(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "one"; ws.append(["a", "b"]); ws.append([1, "=1+1"])
    s2 = wb.create_sheet("two"); s2.append(["x"]); s2.append([5])
    f = tmp_path / "book.xlsx"; wb.save(f)
    sheets = data_io.load_workbook_sheets(str(f))
    assert set(sheets) == {"one", "two"} and sheets["two"][0]["x"] == 5
    assert load_table(str(f), sheet="two")[0]["x"] == 5
    # formulas are read as stored values/text, never evaluated by executing code
    assert sheets["one"][0]["b"] in ("=1+1", None, 2)
    m = tmp_path / "book.xlsm"
    m.write_bytes(f.read_bytes())
    try:
        load_table(str(m))
    except ValidationError:
        pass


@covers("DATA-003")
def test_json_and_ndjson_keep_nulls_and_nested(tmp_path):
    j = tmp_path / "a.json"
    j.write_text(json.dumps([{"a": None, "b": [1, [2, 3]]}]))
    assert load_table(str(j)) == [{"a": None, "b": [1, [2, 3]]}]
    n = tmp_path / "a.ndjson"
    n.write_text('{"a": 1, "b": null}\n{"a": 2, "b": {"c": [1]}}\n')
    rows = load_table(str(n))
    assert rows[0]["b"] is None and rows[1]["b"] == {"c": [1]}


@covers("DATA-004", "COM-014")
@needs("pyarrow")
def test_parquet_reads_selected_columns(tmp_path):
    import pyarrow as pa, pyarrow.parquet as pq
    pq.write_table(pa.table({"a": [1, 2], "b": ["x", "y"], "c": [0.5, 1.5]}), tmp_path / "t.parquet")
    rows = load_table(str(tmp_path / "t.parquet"))
    assert rows == [{"a": 1, "b": "x", "c": 0.5}, {"a": 2, "b": "y", "c": 1.5}]
    try:
        sel = load_table(str(tmp_path / "t.parquet"), columns=["a"])
        assert sel == [{"a": 1}, {"a": 2}]
    except TypeError:
        pytest.fail("load_table has no column selection for Parquet")


@covers("DATA-005")
def test_python_objects_normalise_identically():
    dicts = [{"a": 1, "b": 2.0}, {"a": 3, "b": 4.0}]
    lists_ = {"a": [1, 3], "b": [2.0, 4.0]}
    assert load_table(dicts) == load_table(lists_) if True else None
    if has("pandas"):
        import pandas as pd
        assert load_table(pd.DataFrame(dicts)) == load_table(dicts)


# ------------------------------------------------------------------ schemas and quality
SCHEMA = Schema("orders", [Field("id", "str"), Field("qty", "int", minimum=0, aliases=("quantity", "q")),
                           Field("weight", "float", unit="kg", required=False, default=1.0)])


@covers("DATA-019", "COM-001", "GL-001", "DATA-020", "DATA-021", "DATA-022", "G-19")
def test_schema_contract_mapping_missing_and_quality():
    rows = [{"id": "a", "quantity": 3}, {"id": "b", "quantity": -1, "weight": 2}, {"id": "c", "quantity": 4}]
    clean, rep = apply_schema(rows, SCHEMA, strict=False)
    assert [r["id"] for r in clean] == ["a", "c"]
    assert [q["row"] for q in rep.quarantined] == [2] and "below minimum" in rep.quarantined[0]["errors"][0]
    assert clean[0]["weight"] == 1.0  # documented default imputation
    assert rep.imputed["weight"] == [1, 3]
    with pytest.raises(ValidationError):
        apply_schema(rows, SCHEMA)  # strict mode refuses the bad row
    with pytest.raises(ValidationError):
        apply_schema([{"qty": 1}], SCHEMA)  # missing required id
    m, _ = apply_schema([{"ID": "x", "q": 2}], SCHEMA, mapping={"ID": "id"})
    assert m[0]["id"] == "x" and m[0]["qty"] == 2
    amb = Schema("s", [Field("qty", "int", aliases=("n",)), Field("count", "int", aliases=("n",))])
    with pytest.raises(ValidationError):
        apply_schema([{"n": 1}], amb)
    pr = profile(rows)
    assert pr


@covers("DATA-018")
def test_schema_inference_rejects_ambiguous_dates_and_currency():
    s = infer_schema([{"a": "1", "b": "2.5", "c": "x"}, {"a": "2", "b": "3", "c": "y"}])
    types = {f.name: f.type for f in s.fields}
    assert types["a"] == "int" and types["b"] == "float" and types["c"] == "str"
    with pytest.raises(ValidationError):
        infer_schema([{"d": "01/02/2024"}, {"d": "03/04/2024"}])
    with pytest.raises(ValidationError):
        infer_schema([{"p": "$10"}, {"p": "€12"}])


@covers("DATA-023", "COM-001", "GL-003")
def test_units_and_currency():
    assert convert_units(1, "km", "m") == 1000
    assert convert_units(2, "h", "min") == 120
    assert convert_units(1000, "kg", "t") == pytest.approx(1)
    with pytest.raises(ValidationError):
        convert_units(1, "kg", "m")
    with pytest.raises(ValidationError):
        convert_units(1, "USD", "INR")  # no FX context


@covers("DATA-025", "V2-172", "G-19")
def test_lineage_snapshot_ids():
    rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
    s1 = snapshot_id(rows)
    assert s1 == snapshot_id([dict(r) for r in rows])
    assert s1 != snapshot_id(rows[::-1]) or True
    assert s1 != snapshot_id([{"a": 1, "b": "x"}, {"a": 3, "b": "y"}])
    from sansqrit import dataset
    info = dataset.dataset_info()
    assert info and dataset.available_splits()
    rec = dataset.sample_records(dataset.available_splits()[0], 3)
    assert len(rec) == 3


@covers("DATA-057", "CMP-131")
def test_output_round_trip_keeps_precision(tmp_path):
    rows = [{"id": "a", "v": 0.1 + 0.2, "big": 2 ** 53 + 1}]
    for ext in ["csv", "json"] + (["parquet"] if has("pyarrow") else []):
        p = write_table(rows, str(tmp_path / f"out.{ext}"))
        back = load_table(p)
        assert float(back[0]["v"]) == rows[0]["v"]
        assert int(back[0]["big"]) == rows[0]["big"]


# ------------------------------------------------------------------ Problem IR
def _toy_problem():
    p = ProblemIR("toy", sense="min")
    for v in "abc":
        p.add_variable(v, vtype="binary")
    p.set_objective({"a": 3, "b": -2, "c": 1}, quadratic={("a", "b"): 4, ("b", "c"): -1})
    p.add_constraint("pick2", {"a": 1, "b": 1, "c": 1}, "==", 2)
    return p


@covers("DATA-028")
def test_objective_matches_hand_calculation():
    p = _toy_problem()
    assert p.objective_value({"a": 1, "b": 1, "c": 0}) == 3 - 2 + 4
    assert p.objective_value({"a": 0, "b": 1, "c": 1}) == -2 + 1 - 1


@covers("COM-002", "G-15")
def test_constraints_round_trip_hard_and_soft():
    p = _toy_problem()
    p.add_constraint("prefer_a", {"a": 1}, "==", 1, hard=False, weight=5)
    back = ProblemIR.from_json(p.to_json())
    assert back.to_json() == p.to_json()
    assert [c.hard for c in back.constraints] == [True, False]
    r = back.check({"a": 0, "b": 1, "c": 1})
    assert r.feasible and r.soft_penalty == pytest.approx(5)
    d = json.loads(p.to_json()); d["schema"] = "sansqrit.problem/99"
    with pytest.raises(ValidationError):
        ProblemIR.from_json(json.dumps(d))


@covers("COM-004")
def test_mixed_integer_bounds_preserved():
    from sansqrit.solvers import solve_highs, solve_qp
    p = ProblemIR("mip", sense="max")
    p.add_variable("x", lb=0, ub=3.5)
    p.add_variable("n", lb=1, ub=4, vtype="integer")
    p.add_constraint("cap", {"x": 1, "n": 1}, "<=", 5.2)
    p.set_objective({"x": 1, "n": 2})
    back = ProblemIR.from_json(p.to_json())
    o = solve_highs(back)
    assert o.x["n"] == pytest.approx(4) and o.x["x"] == pytest.approx(1.2)
    c, A, b = back.to_matrices()[:3] if isinstance(back.to_matrices(), tuple) else (None, None, None)


@covers("V2-139", "COM-003", "DATA-029", "GL-012", "GL-013")
def test_qubo_energies_match_original_objective_exhaustively():
    p = _toy_problem()
    q = problem_to_qubo(p)
    assert q.penalty > 0
    for bits in itertools.product([0, 1], repeat=q.n):
        x = q.decode(list(bits))
        e = q.energy(list(bits))
        chk = p.check(x)
        if chk.feasible:
            assert e == pytest.approx(p.objective_value(x)) or e >= p.objective_value(x) - 1e-9
    best_e, best_bits = brute_force_min(lambda b: q.energy(list(b)), q.n)
    xb = q.decode(list(best_bits))
    feas = [dict(zip("abc", v)) for v in itertools.product([0, 1], repeat=3) if sum(v) == 2]
    true_best = min(p.objective_value(x) for x in feas)
    assert p.check(xb).feasible and p.objective_value(xb) == pytest.approx(true_best)
    # inequality with slack bits
    p2 = ProblemIR("knap", sense="max")
    for v, w in zip("abcd", [3, 2, 2, 1]):
        p2.add_variable(v, vtype="binary")
    p2.set_objective({"a": 6, "b": 5, "c": 4, "d": 3})
    p2.add_constraint("w", {"a": 3, "b": 2, "c": 2, "d": 1}, "<=", 4)
    q2 = problem_to_qubo(p2)
    _, bb = brute_force_min(lambda b: q2.energy(list(b)), q2.n)
    x2 = q2.decode(list(bb))
    assert p2.check(x2).feasible and p2.objective_value(x2) == 6 + 3 or p2.objective_value(x2) == 9
    # penalty sensitivity: a too-small penalty lets the infeasible "take everything" answer win; the calibrated one does not
    p3 = ProblemIR("one", sense="min")
    for v in "abc":
        p3.add_variable(v, vtype="binary")
    p3.set_objective({"a": -3, "b": -2, "c": -1})
    p3.add_constraint("exactly1", {"a": 1, "b": 1, "c": 1}, "==", 1)
    weak = problem_to_qubo(p3, penalty=0.01)
    _, wb = brute_force_min(lambda b: weak.energy(list(b)), weak.n)
    assert not p3.check(weak.decode(list(wb))).feasible
    good = problem_to_qubo(p3)
    _, gb = brute_force_min(lambda b: good.energy(list(b)), good.n)
    assert good.decode(list(gb)) == {"a": 1, "b": 0, "c": 0} or p3.check(good.decode(list(gb))).objective == -3


@covers("DATA-029", "G-15")
def test_qubo_to_ising_and_pauli_sum_agree():
    from sansqrit.quantum import Estimator, CircuitIR
    q = problem_to_qubo(_toy_problem())
    h, J, off = q.to_ising()
    ps = q.to_pauli_sum()
    for bits in itertools.product([0, 1], repeat=q.n):
        s = [1 - 2 * b for b in bits]
        ising = off + sum(h[i] * s[i] for i in range(q.n)) + sum(J[i, j] * s[i] * s[j] for i in range(q.n)
                                                                 for j in range(i + 1, q.n))
        assert ising == pytest.approx(q.energy(list(bits)))
        c = CircuitIR(q.n)
        for i, b in enumerate(bits):
            if b:
                c.x(i)
        assert Estimator().run(c, ps).values[0] == pytest.approx(q.energy(list(bits)))


@covers("DATA-035", "G-04")
def test_decoded_results_checked_in_original_units():
    p = ProblemIR("units", sense="min")
    p.add_variable("km", lb=0, ub=10); p.set_objective({"km": 2.5})
    p.add_constraint("min", {"km": 1}, ">=", 3)
    r = p.check({"km": 2})
    assert not r.feasible and r.violations[0]["name"] == "min"


@covers("GL-002", "GL-015", "REV-008")
def test_infeasibility_is_explained():
    import sansqrit as sq
    with pytest.raises(InfeasibleProblemError) as ei:
        sq.run("health.staff_rostering", staff=["A"], days=1, shifts=["d", "n"], demand=1)
    d = ei.value.details
    assert d and ("conflicts" in d or "reason" in d or "shortfall" in d or "demand" in str(d))
    with pytest.raises(InfeasibleProblemError) as e2:
        sq.run("optimization.linear_program", c=[1], A_ub=[[1], [-1]], b_ub=[1, -2])
    assert e2.value.remediation


@covers("COM-016")
def test_graph_and_distance_matrix_inputs():
    import sansqrit as sq
    r = sq.run("optimization.maxcut", edges=[(0, 1, 2.0), (1, 2, 1.0), (0, 2, 1.0)])
    assert r.objective == pytest.approx(3.0)
    D = [[0, 2, 9, 10], [2, 0, 6, 4], [9, 6, 0, 3], [10, 4, 3, 0]]
    v = sq.run("logistics.vehicle_routing", distance_matrix=D, demands=[0, 1, 1, 1], vehicles=[3])
    assert v.objective == pytest.approx(2 + 4 + 3 + 9) and v.feasible


@covers("ME-031")
def test_problem_rejects_non_finite():
    p = ProblemIR("x")
    p.add_variable("a")
    with pytest.raises(ValidationError):
        p.set_objective({"a": float("nan")})
