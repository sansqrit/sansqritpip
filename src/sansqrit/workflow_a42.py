"""Workflows built without code: a page builds the definition, this module runs it reproducibly (REV-005, REV-006).

    write_builder("builder.html")                  # open it, fill the form, download workflow.json
    result = run_workflow(json.load(open("workflow.json")))
    record = export_workflow(definition, result);  replay(record)     # same definition, same output, or VerificationError

    python -m sansqrit.workflow_a42 my-folder      # offline sample: writes the data and the definition and runs them

The workflow takes a table and chooses rows: the largest total of one column, with limits on the sums of other columns.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from .errors import ResourceLimitExceeded, ValidationError, VerificationError
from .problem.ir import ProblemIR
from .solvers.highs import solve_highs

__all__ = ["export_workflow", "replay", "run_workflow", "sample_sandbox", "write_builder"]

SCHEMA = "sansqrit.workflow/1"


def _number(text, what: str) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise ValidationError(f"{what} is not a number: {text!r}") from None
    if not math.isfinite(value):
        raise ValidationError(f"{what} must be finite")
    return value


def _digest(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def run_workflow(definition: Mapping[str, Any], *, max_rows: int = 5000, time_limit: float = 60.0) -> dict[str, Any]:
    d = definition
    if not isinstance(d, Mapping) or d.get("schema") != SCHEMA or set(d) - {"schema", "name", "csv", "id", "value", "limits", "require", "forbid"}:
        raise ValidationError(f"not a workflow of the form {SCHEMA}")
    rows = list(csv.DictReader(io.StringIO(str(d.get("csv", "")).strip())))
    if not rows:
        raise ValidationError("the table has no rows")
    if len(rows) > max_rows:
        raise ResourceLimitExceeded(f"at most {max_rows} rows")
    columns = set(rows[0])
    key, value = d.get("id"), d.get("value")
    limits = d.get("limits", [])
    if key not in columns or value not in columns or not isinstance(limits, list) or any(not isinstance(x, Mapping) or x.get("column") not in columns for x in limits):
        raise ValidationError("the name column, the value column and every limit must be columns of the table")
    ids = [r[key] for r in rows]
    if len(set(ids)) != len(ids) or any(not i for i in ids):
        raise ValidationError("the name column must hold different, non-empty names")
    require, forbid = list(d.get("require", [])), list(d.get("forbid", []))
    if set(require + forbid) - set(ids):
        raise ValidationError("required and forbidden names must be rows of the table")
    p = ProblemIR("workflow", sense="max")
    for k in range(len(rows)):
        p.add_variable(f"r{k}", vtype="binary")
    p.set_objective({f"r{k}": _number(r[value], f"row {k + 1}, {value}") for k, r in enumerate(rows)})
    for n, limit in enumerate(limits):
        sense = limit.get("sense", "<=")
        if sense not in ("<=", ">=", "=="):
            raise ValidationError("a limit uses <=, >= or ==")
        p.add_constraint(f"limit{n}", {f"r{k}": _number(r[limit["column"]], f"row {k + 1}, {limit['column']}") for k, r in enumerate(rows)},
                         sense, _number(limit.get("bound"), "the bound of a limit"))
    for k, i in enumerate(ids):
        if i in require:
            p.add_constraint(f"need{k}", {f"r{k}": 1}, "==", 1)
        if i in forbid:
            p.add_constraint(f"ban{k}", {f"r{k}": 1}, "==", 0)
    solved = solve_highs(p, time_limit=time_limit, mip_rel_gap=0.0)
    if solved.status == "infeasible":
        return {"status": "infeasible", "chosen": [], "total": None, "used": {}, "definition_digest": _digest(dict(d))}
    if solved.status != "optimal" or not p.check(solved.x).feasible:
        raise VerificationError(f"no verified plan: {solved.status}")
    chosen = [i for k, i in enumerate(ids) if round(solved.x[f"r{k}"])]
    used = {x["column"]: round(sum(float(r[x["column"]]) for r in rows if r[key] in set(chosen)), 9) for x in limits}
    return {"status": "optimal", "chosen": chosen, "total": round(float(solved.objective), 9), "used": used, "definition_digest": _digest(dict(d))}


def export_workflow(definition: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    from . import __version__
    if result.get("definition_digest") != _digest(dict(definition)):
        raise VerificationError("the result belongs to another definition")
    body = {"definition": dict(definition), "result": dict(result), "sansqrit": __version__}
    return {**body, "digest": _digest(body)}


def replay(record: Mapping[str, Any]) -> dict[str, Any]:
    """Run the stored definition again. The total must be the same; another equally good choice of rows is reported."""
    body = {k: record.get(k) for k in ("definition", "result", "sansqrit")}
    if not isinstance(record, Mapping) or record.get("digest") != _digest(body):
        raise VerificationError("the record was changed after it was written")
    fresh = run_workflow(record["definition"])
    if (fresh["status"], fresh["total"]) != (record["result"]["status"], record["result"]["total"]):
        raise VerificationError(f"the workflow now gives {fresh['status']} {fresh['total']}, recorded was {record['result']['status']} {record['result']['total']}")
    return {"same_total": True, "same_rows": fresh["chosen"] == record["result"]["chosen"], "result": fresh}


_PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Sansqrit workflow builder</title>
<style>body{font:15px sans-serif;max-width:52em;margin:2em auto;padding:0 1em}label{display:block;margin:.8em 0}textarea{width:100%;height:9em}
input,select,textarea,button{font:inherit}pre{background:#f4f4f4;padding:1em;overflow:auto}</style>
<h1>Choose the best rows of a table</h1>
<label>Table (CSV with a header line)<textarea id="csv">__SAMPLE__</textarea></label>
<button type="button" id="read">Read the columns</button>
<label>Name of the workflow <input id="name" value="my workflow"></label>
<label>Column with the names <select id="id"></select></label>
<label>Make the total of this column as large as possible <select id="value"></select></label>
<label>Limit: total of <select id="column"></select> at most <input id="bound" type="number" value="10"></label>
<label>Names that must be chosen (separated by commas) <input id="require"></label>
<label>Names that may not be chosen <input id="forbid"></label>
<button type="button" id="build">Build the definition</button> <a id="save" download="workflow.json" hidden>Download workflow.json</a>
<p id="message" role="status"></p><pre id="out"></pre>
<script>
const columnsOf = text => (text.trim().split(/\\r?\\n/)[0] || "").split(",").map(s => s.trim()).filter(s => s);
const namesOf = text => text.split(",").map(s => s.trim()).filter(s => s);
function definitionOf(f) {
  const columns = columnsOf(f.csv);
  for (const c of [f.id, f.value, f.column]) if (!columns.includes(c)) throw new Error("Choose a column of the table.");
  if (f.bound === "" || !Number.isFinite(Number(f.bound))) throw new Error("The limit must be a number.");
  return {schema: "sansqrit.workflow/1", name: f.name, csv: f.csv.trim(), id: f.id, value: f.value,
          limits: [{column: f.column, sense: "<=", bound: Number(f.bound)}], require: namesOf(f.require), forbid: namesOf(f.forbid)};
}
const el = id => document.getElementById(id);
function read() {
  const columns = columnsOf(el("csv").value);
  ["id", "value", "column"].forEach((key, at) => {
    el(key).replaceChildren(...columns.map(c => new Option(c, c)));
    el(key).value = columns[Math.min(at, columns.length - 1)] || "";
  });
}
el("read").onclick = read;
el("build").onclick = () => {
  try {
    const d = definitionOf(Object.fromEntries(["name", "csv", "id", "value", "column", "bound", "require", "forbid"].map(k => [k, el(k).value])));
    const text = JSON.stringify(d, null, 2);
    el("out").textContent = text; el("message").textContent = "Run it with: run_workflow(json.load(open('workflow.json')))";
    el("save").href = "data:application/json;charset=utf-8," + encodeURIComponent(text); el("save").hidden = false;
  } catch (e) { el("message").textContent = e.message; el("out").textContent = ""; el("save").hidden = true; }
};
read();
</script></html>
"""

_SAMPLE = "project,value,cost,people\nwebsite,12,4,2\nwarehouse,19,7,3\nreporting,8,3,1\ntraining,6,2,2\nmigration,15,6,3"


def write_builder(path) -> None:
    Path(path).write_text(_PAGE.replace("__SAMPLE__", _SAMPLE), encoding="utf-8")


def sample_sandbox(folder) -> dict[str, Any]:
    """Everything offline: sample data, definition, builder page, run and replayable record."""
    started = time.perf_counter()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    definition = {"schema": SCHEMA, "name": "sample: pick projects", "csv": _SAMPLE, "id": "project", "value": "value",
                  "limits": [{"column": "cost", "sense": "<=", "bound": 12}, {"column": "people", "sense": "<=", "bound": 6}], "require": [], "forbid": []}
    record = export_workflow(definition, run_workflow(definition))
    (folder / "sample.csv").write_text(_SAMPLE + "\n", encoding="utf-8")
    (folder / "workflow.json").write_text(json.dumps(definition, indent=2), encoding="utf-8")
    (folder / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    write_builder(folder / "builder.html")
    replay(record)
    return {**record["result"], "folder": str(folder), "seconds": time.perf_counter() - started, "note": "made-up sample data"}


if __name__ == "__main__":
    print(json.dumps(sample_sandbox(sys.argv[1] if len(sys.argv) > 1 else "sansqrit-sandbox"), indent=2))
