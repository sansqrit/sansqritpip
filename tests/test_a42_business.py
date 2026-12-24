"""REV-003, REV-005, REV-006, REV-007 and DATA-014."""
import itertools
import json
import random
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from sansqrit.drafting_a42 import draft_problem
from sansqrit.errors import ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.glossary_a42 import Glossary
from sansqrit.sciformat_a42 import Quantity, load_quantities, save_quantities, unit_factor
from sansqrit.solvers.highs import solve_highs
from sansqrit.workflow_a42 import export_workflow, replay, run_workflow, sample_sandbox, write_builder


def test_draft_is_the_stated_problem_and_shows_assumptions():
    out = draft_problem("Maximize 3 chairs + 5 tables; chairs + 2 tables at most 40\nchairs between 0 and 20\ntables is a whole number.")
    assert out["status"] == "drafted" and out["statements"] == {"s1": "chairs + 2 tables at most 40"}
    assert solve_highs(out["problem"]).objective == pytest.approx(110)
    said = " | ".join(out["assumptions"])
    assert "tables is not negative and has no upper limit" in said and "chairs may take fractions" in said
    low = draft_problem("minimize a - 2 b\na >= 3\nb no more than 4\na can be negative\nb is yes or no\na no less than 1")
    assert low["status"] == "drafted" and solve_highs(low["problem"]).objective == pytest.approx(1)


@pytest.mark.parametrize("text, word", [
    ("x at least 5\nx at most 3", "cannot hold together"), ("x between 5 and 3", "contradiction on x"), ("x between 4 and 9\nx is yes or no", "contradiction"),
    ("x + y at least 10\nx at most 3\ny at most 3", "cannot hold together"), ("x is a whole number\n2 x exactly 3", "cannot hold together"),
    ("please make it cheap", "not understood"), ("maximize x\nminimize x", "more than one objective"), ("x at most many", "not understood"),
    ("x y at most 3", "not understood"), ("x is yes or no\nx is a whole number", "not understood")])
def test_contradictions_and_unread_lines_are_refused(text, word):
    out = draft_problem(text)
    assert out["status"] == "rejected" and out["problem"] is None and word in " ".join(out["reasons"])


def test_draft_limits():
    for bad in ("", "   ", None):
        with pytest.raises(ValidationError):
            draft_problem(bad)
    with pytest.raises(ResourceLimitExceeded):
        draft_problem("x at most 1\n" * 3, max_statements=2)


def test_glossary_reports_every_ambiguity():
    g = Glossary({"customer_id": ["client", "account no"], "amount": ["total", "value"], "net": ["value"]})
    assert g.conflicts() == {"value": ["amount", "net"]}
    out = g.map_columns(["Client", "Account-No.", "Value", "totl", "other"])
    reasons = {a["column"]: a["reason"] for a in out["ambiguous"]}
    assert reasons == {"Client": "several columns claim the term", "Account-No.": "several columns claim the term", "Value": "several terms claim it"}
    assert out["mapping"] == {} and not out["ready"] and out["unmapped"] == ["totl", "other"] and out["suggestions"] == {"totl": ["amount"]}
    picked = g.map_columns(["Client", "Account-No.", "Value"], choices={"Client": "customer_id", "Account-No.": "net", "Value": "amount"})
    assert picked["ready"] and picked["mapping"] == {"Client": "customer_id", "Account-No.": "net", "Value": "amount"}
    for bad in ({}, {"a": "b"}, {"a": [""]}):
        with pytest.raises((ValidationError, ResourceLimitExceeded)):
            Glossary(bad)
    for columns, choices in (([""], None), (["a", "a"], None), (["a"], {"b": "net"}), (["a"], {"a": "zz"})):
        with pytest.raises(ValidationError):
            g.map_columns(columns, choices=choices)


FORMATS = ["npz", "nc", pytest.param("h5", id="h5")]


@pytest.mark.parametrize("kind", FORMATS)
def test_units_dimensions_and_metadata_survive_files(tmp_path, kind):
    if kind == "h5":
        pytest.importorskip("h5py")
    data = {"energy": Quantity(np.array([[1.5, -2.25], [0.0, 4.0]]), "eV", ("state", "run"), {"state": [0, 1]}, {"method": "exact", "tags": ["a"], "note": "é"}),
            "wave": Quantity(np.array([1 + 2j, -3j]), "1", ("basis",)), "count": Quantity(np.array([3, 4], dtype=np.int64), "mol", ("i",)),
            "t": Quantity(2.5, "ms")}
    path = tmp_path / f"data.{kind}"
    save_quantities(path, data)
    back = load_quantities(path)
    for name, q in data.items():
        b = back[name]
        assert (b.unit, b.dims, b.metadata, b.values.dtype, b.values.shape) == (q.unit, q.dims, q.metadata, q.values.dtype, q.values.shape)
        assert np.array_equal(b.values, q.values) and all(np.array_equal(b.coords[k], v) for k, v in q.coords.items())


def test_units_convert_and_refuse(tmp_path):
    assert unit_factor("hartree", "eV") == pytest.approx(27.211386, rel=1e-7)
    assert unit_factor("kg m^2 s^-2", "J") == 1.0 and unit_factor("MHz", "s^-1") == 1e6
    assert Quantity([1.0], "angstrom", ("i",)).to("nm").values[0] == pytest.approx(0.1)
    for a, b in (("m", "s"), ("parsec", "m"), ("m^x", "m"), ("", "m")):
        with pytest.raises(ValidationError):
            unit_factor(a, b)
    for bad in (lambda: Quantity([1], "m"), lambda: Quantity([1], "m", ("a b",)), lambda: Quantity([1], "m", ("i",), {"j": [1]}),
                lambda: Quantity([1], "m", ("i",), {}, {"x": float("nan")}), lambda: Quantity(["a"], "m", ("i",)),
                lambda: save_quantities(tmp_path / "a.txt", {"a": Quantity(1, "m")}), lambda: save_quantities(tmp_path / "a.npz", {}),
                lambda: save_quantities(tmp_path / "a.nc", {"a": Quantity(np.array([2**40]), "m", ("i",))})):
        with pytest.raises(ValidationError):
            bad()
    (tmp_path / "bad.nc").write_bytes(b"not a file")
    with pytest.raises(ValidationError):
        load_quantities(tmp_path / "bad.nc")


def definition(rows, bound):
    return {"schema": "sansqrit.workflow/1", "name": "w", "csv": "n,v,w\n" + "\n".join(f"i{k},{v},{w}" for k, (v, w) in enumerate(rows)),
            "id": "n", "value": "v", "limits": [{"column": "w", "sense": "<=", "bound": bound}]}


@pytest.mark.parametrize("seed", range(10))
def test_workflow_finds_the_best_rows_and_replays(seed):
    r = random.Random(seed)
    rows = [(r.randint(1, 20), r.randint(1, 9)) for _ in range(8)]
    out = run_workflow(definition(rows, 20))
    best = max(sum(rows[i][0] for i in s) for k in range(9) for s in itertools.combinations(range(8), k) if sum(rows[i][1] for i in s) <= 20)
    assert out["total"] == best and out["used"]["w"] <= 20
    record = json.loads(json.dumps(export_workflow(definition(rows, 20), out)))
    assert replay(record)["same_total"]
    record["result"]["total"] += 1
    with pytest.raises(VerificationError):
        replay(record)


def test_workflow_refuses_wrong_definitions():
    good = definition([(1, 1), (2, 2)], 2)
    assert run_workflow({**good, "require": ["i0"], "forbid": ["i1"]})["chosen"] == ["i0"]
    assert run_workflow({**good, "require": ["i0", "i1"]})["status"] == "infeasible"
    for change in ({"schema": "x"}, {"code": "import os"}, {"csv": ""}, {"id": "zz"}, {"limits": [{"column": "zz"}]}, {"csv": "n,v,w\na,x,1"},
                   {"csv": "n,v,w\na,1,1\na,1,1"}, {"require": ["zz"]}, {"limits": [{"column": "w", "sense": "<", "bound": 1}]},
                   {"limits": [{"column": "w", "bound": "inf"}]}):
        with pytest.raises(ValidationError):
            run_workflow({**good, **change})
    with pytest.raises(ResourceLimitExceeded):
        run_workflow(good, max_rows=1)
    with pytest.raises(VerificationError):
        export_workflow(definition([(9, 9)], 1), run_workflow(good))


def test_sandbox_runs_offline_within_five_minutes(tmp_path):
    out = sample_sandbox(tmp_path / "box")
    assert out["status"] == "optimal" and out["total"] == 33 and out["seconds"] < 300
    assert {p.name for p in (tmp_path / "box").iterdir()} == {"sample.csv", "workflow.json", "record.json", "builder.html"}
    done = subprocess.run([sys.executable, "-m", "sansqrit.workflow_a42", str(tmp_path / "cli")], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and json.loads(done.stdout)["total"] == 33


def test_the_builder_page_writes_a_definition_that_runs(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    write_builder(tmp_path / "b.html")
    page = (tmp_path / "b.html").read_text(encoding="utf-8")
    assert "http://" not in page and "https://" not in page
    script = re.search(r"<script>(.*)</script>", page, re.S).group(1)
    functions = script[:script.index("const el =")]
    form = {"name": "n", "csv": "p,v,c\na,5,3\nb,4,2\nc,3,2", "id": "p", "value": "v", "column": "c", "bound": "4", "require": "", "forbid": " "}
    code = functions + f"console.log(JSON.stringify(definitionOf({json.dumps(form)})));\ntry{{definitionOf({json.dumps({**form, 'bound': ''})})}}catch(e){{console.log(e.message)}}"
    done = subprocess.run([node, "-e", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    first, second = done.stdout.strip().splitlines()
    assert run_workflow(json.loads(first))["chosen"] == ["b", "c"] and second == "The limit must be a number."
    whole = subprocess.run([node, "--check", "-"], input=script, capture_output=True, text=True, timeout=60)
    assert whole.returncode == 0, whole.stderr
