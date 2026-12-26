"""Run every top-level .sq example and write a JSON report.

    python scripts/run_examples.py examples report.json [--jobs 3]

Report: {"total", "passed", "failed", "seconds", "results": [{"file", "category", "status", "seconds", "error"}]}.
The exit code is 1 if any example fails.
"""
import argparse
import collections
import concurrent.futures
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

CATEGORIES = [("error_correction", r"qec|surface|syndrome|stabilizer"), ("noise", r"noise|noisy|density"),
              ("algorithms", r"qaoa|vqe|grover|shor|qft|phase_estimation|qpe"),
              ("scaling", r"shard|sparse|mps|tensor|distributed|gpu|lookup|thread"), ("export", r"qasm|export|hardware")]


def _start(folder):
    os.environ["SANSQRIT_WORKSPACE"] = folder
    os.environ["SANSQRIT_HOME"] = str(Path(folder) / "home")
    os.chdir(folder)  # examples may write files


def _run(path):
    from sansqrit.dsl import run_file
    text = Path(path).name.lower()
    category = next((c for c, pattern in CATEGORIES if re.search(pattern, text)), "circuits")
    start, error = time.perf_counter(), ""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            run_file(path)
    except (Exception, SystemExit) as exc:
        error = f"{type(exc).__name__}: {exc}"[:500]
    return {"file": Path(path).name, "category": category, "status": "fail" if error else "pass",
            "seconds": round(time.perf_counter() - start, 4), "error": error}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("examples")
    ap.add_argument("report")
    ap.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args()
    files = [str(p.resolve()) for p in sorted(Path(a.examples).glob("*.sq"))]
    report = Path(a.report).resolve()
    if not files:
        raise SystemExit("no .sq files found")
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        with concurrent.futures.ProcessPoolExecutor(a.jobs, initializer=_start, initargs=(folder,)) as pool:
            results = list(pool.map(_run, files, chunksize=8))
    failed = [x for x in results if x["status"] != "pass"]
    report.write_text(json.dumps({"total": len(results), "passed": len(results) - len(failed), "failed": len(failed),
                                  "seconds": round(time.perf_counter() - start, 1),
                                  "categories": collections.Counter(x["category"] for x in results), "results": results},
                                 indent=1), encoding="utf-8")
    print(f"{len(results) - len(failed)} of {len(results)} examples passed")
    for x in failed:
        print(x["file"], x["error"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
