"""Run every industry study and write the results as a table.

python tools/industry_report.py --out docs/INDUSTRY_STUDIES.md [--json rows.json] [--instances 10] [--jobs 3]
"""
from __future__ import annotations

import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def one(id: str, instances: int) -> dict:
    from sansqrit.industry_a25 import study
    s = study(id, instances=instances)
    c, r = s.case, s.summary
    return {"id": id, "title": c.title, "method": c.method, "baseline": c.baseline, "measure": c.measures[0], "gap": r["gap"], "feasible": r["feasible"]["candidate"], "instances": instances,
            "seconds": r["seconds"], "verdict": r["verdict"], "variables": max(x["variables"] for x in s.rows), "bits": max(x["bits"] for x in s.rows), "penalty": s.settings["penalty"]}


def table(rows: list[dict]) -> str:
    import sansqrit
    kept = sum(r["feasible"] == r["instances"] for r in rows)
    equal = sum(r["gap"]["mean"] is not None and abs(r["gap"]["mean"]) <= 1e-9 for r in rows)
    ahead = [r["title"] for r in rows if r["gap"]["high"] is not None and r["gap"]["high"] < -1e-9]
    slower = sum(r["seconds"]["candidate"] > r["seconds"]["baseline"] for r in rows)
    lines = [
        "# Industry studies", "",
        f"Written by `tools/industry_report.py` with Sansqrit {sansqrit.__version__} and Python {platform.python_version()}; do not edit it by hand.", "",
        f"Each of the {len(rows)} studies compares a method with the established classical one on {rows[0]['instances']} generated instances that were not used for tuning.",
        "The instances are small and are not data of any company. The QUBO is solved by simulated annealing on a classical computer; no quantum computer was used.", "",
        "- **Gap**: how much worse the method is than the baseline in the first measure, with a 95 percent bootstrap interval. Negative means better than the baseline.",
        "- **Rules kept**: instances in which the answer keeps every constraint. The gap covers only these.",
        "- **Seconds**: mean time from building the instance to the checked answer, without tuning, on one shared desktop computer.", "",
        f"In {kept} of {len(rows)} studies the method kept every rule in every instance. In {equal} studies it matched the baseline exactly on the instances compared. It was slower in {slower} studies. "
        + (f"It was better than the baseline in: {', '.join(ahead)}." if ahead else "It was better than the baseline in none of them."), "",
        "| Study | Method | Baseline | Measure | Gap | Rules kept | Seconds, method | Seconds, baseline |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = r["gap"]
        gap = "none to compare" if g["mean"] is None else f"{g['mean'] + 0.0:.1%} ({g['low'] + 0.0:.1%} to {g['high'] + 0.0:.1%})"
        lines.append(f"| {r['id']} {r['title']} | {r['method']} | {r['baseline']} | {r['measure'].replace('_', ' ')} | {gap} | {r['feasible']} of {r['instances']} | {r['seconds']['candidate']:.2f} | {r['seconds']['baseline']:.2f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    from sansqrit.industry_a25 import list_studies
    ids = [c["id"] for c in list_studies()]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(one, ids, [a.instances] * len(ids)))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
    Path(a.out).write_text(table(rows), encoding="utf-8", newline="\n")
    print(f"{len(rows)} studies written to {a.out}")
