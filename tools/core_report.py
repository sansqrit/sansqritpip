"""Measure the matrix core here and write docs/CORE_REPORT.md.

    python tools/core_report.py                 # print
    python tools/core_report.py --write         # also write the report and its numbers
    python tools/core_report.py --check         # fail if a comparison of results in the stored report is not reproduced

Every method is named with the established work it comes from. Times belong to one computer; differences of results must hold everywhere.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT, NUMBERS = ROOT / "docs/CORE_REPORT.md", ROOT / "docs/core_report.json"
LIMITS = {"kernels": 1e-12, "products": 1e-12, "expressions": 1e-12, "partition": 1e-12, "forms": 1e-6}
KNOWN = [
    ("Kernels that use the structure of a gate", "`core_a31`", "Standard in statevector simulators, for example qsim and Qiskit Aer", "None. The parts are found from the matrix instead of a list of gate names"),
    ("Product with a stored plan", "`product_a27`, `mkl_a31`", "Two-stage sparse products (Gustavson 1978); MKL's `mkl_sparse_sp2m` keeps the plan as well", "None"),
    ("Expressions as a graph without duplicates", "`expression_a31`", "Hash-consing (Ershov 1958) and common subexpressions in compilers", "None. Limits on work and memory are part of the call"),
    ("Decision diagrams kept across calls", "`cache_a31`", "QMDD (Miller and Thornton 2006) and MQT Core", "None"),
    ("Cutting a circuit into groups", "`partition_a31`", "Tensor network contraction with slicing (Markov and Shi 2008) and Schrödinger-Feynman simulation", "None"),
    ("Matrix product states and limited bonds", "`structures_a29`", "Vidal 2003", "None"),
    ("Tableaus for Clifford circuits", "`stabilizer`", "Aaronson and Gottesman 2004", "None"),
    ("Choice of an engine by forecast bytes", "`planner_a31`", "Aer's automatic method and cost models of tensor network libraries", "None. Every refusal is listed with its reason"),
]


def best(f, repeats):
    out = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        out = min(out, time.perf_counter() - start)
    return out


def circuits(n):
    from sansqrit.quantum.circuit_ir import CircuitIR, qft_circuit
    a = CircuitIR(n)
    for q in range(n):
        a.append("Ry", [q], [.3]).append("Rz", [q], [.4])
    for q in range(n - 1):
        a.cx(q, q + 1)
    for q in range(n - 1):
        a.append("RZZ", [q, q + 1], [.2])
    return {"ansatz": a, "Fourier transform": qft_circuit(n)}


def measure() -> dict:
    from sansqrit import __version__
    from sansqrit.core_a31 import core_mode, evolve_structured
    from sansqrit.expression_a31 import sharing_study
    from sansqrit.mkl_a31 import reuse_study
    from sansqrit.partition_a31 import partition_study
    from sansqrit.study_a31 import family_study
    kernels = []
    for n in (4, 8, 12, 16, 20):
        for name, c in circuits(n).items():
            start, repeats = np.zeros(1 << n, complex), 3 if n > 16 else 15
            start[0] = 1

            def plain():
                with core_mode("reference"):
                    return c.statevector()
            gap = float(np.abs(plain() - evolve_structured(c, start)).max())
            a, b = best(plain, repeats), best(lambda: evolve_structured(c, start), repeats)
            kernels.append({"circuit": name, "qubits": n, "plain_seconds": a, "structured_seconds": b, "difference": gap})
    products = reuse_study(repeats=5)
    expressions = sharing_study()
    partition = partition_study()
    forms = [r for r in family_study(widths=[8, 12]) if r["form"] in ("dense", "sparse", "train", "diagram", "stabilizer") or r["failure"]]
    return {"schema": "sansqrit.core-report/1", "version": __version__, "computer": {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__, "threads": "one"},
            "kernels": kernels, "products": products, "expressions": expressions, "partition": partition, "forms": forms}


def gaps(r: dict) -> dict:
    """The largest difference of each part from its reference."""
    worst = lambda rows, *keys: max((row[k] for row in rows for k in keys if row.get(k) is not None), default=None)
    return {"kernels": worst(r["kernels"], "difference"), "products": worst(r["products"], "largest_difference"), "expressions": worst(r["expressions"], "largest_difference"),
            "partition": worst(r["partition"], *{k for row in r["partition"] for k in row if "difference" in k}), "forms": worst([x for x in r["forms"] if not x["failure"]], "error")}


def table(head, rows):
    show = lambda v: "" if v is None else f"{v:.3g}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(show(v) for v in r) + " |" for r in rows)])


def text(r: dict) -> str:
    w = gaps(r)
    ratio = lambda k: k["plain_seconds"] / k["structured_seconds"]
    slower = [k for k in r["kernels"] if ratio(k) < 1]
    return f"""# What the matrix core contributes, and what it does not

Made by `python tools/core_report.py --write` with Sansqrit {r['version']} on {r['computer']['system']} {r['computer']['machine']}, Python {r['computer']['python']}, NumPy {r['computer']['numpy']}, one thread. The numbers are in `core_report.json`.

**No method in this package is new.** Each one is established work, listed below with its source. What Sansqrit adds is one way to call them, limits that are checked before memory is used, and a comparison with a second method. No comparison with a graphics card or a cluster was made.

## Methods and their sources

{table(["Part", "Module", "Established work", "New here"], KNOWN)}

## Gate kernels against the plain loop

{table(["Circuit", "Qubits", "Plain, s", "Structured, s", "Faster by", "Largest difference"], [(k["circuit"], k["qubits"], k["plain_seconds"], k["structured_seconds"], ratio(k), k["difference"]) for k in r["kernels"]])}

The structured kernels were slower in {len(slower)} of {len(r["kernels"])} cases{": " + ", ".join(f"{k['circuit']} on {k['qubits']}" for k in slower) if slower else ""}. Below 12 qubits Sansqrit therefore uses the plain loop for gates on one or two qubits.

## Sparse products with the same structure and new values

{table(["Matrices", "Engine", "Plan, s", "New values, s", "Pays after", "Largest difference"], [(p["workload"], p["engine"], p["plan_seconds"], p["numeric_seconds"], p["pays_after"], p["largest_difference"]) for p in r["products"]])}

{"MKL was measured in the same run." if any(p["engine"] == "MKL" for p in r["products"]) else "MKL was not installed in this run, so its rows are missing."}

## Rows of large expressions

{table(["Qubits", "Gates", "Nodes", "First time, s", "Again, s", "Additions first", "Additions again"], [(e["qubits"], e["gates"], e["nodes"], e["cold_seconds"], e["warm_seconds"], e["cold_terms"], e["warm_terms"]) for e in r["expressions"]])}

## One state in several forms

{table(["Family", "Qubits", "Form", "Bytes", "Seconds", "Error", "Why not"], [(f["family"], f["qubits"], f["form"], f["bytes"], f["seconds"], f["error"], f["failure"].replace("|", "/")[:110]) for f in r["forms"]])}

## Largest differences

{table(["Part", "Largest difference", "Limit"], [(k, v, LIMITS[k]) for k, v in w.items()])}

`python tools/core_report.py --check` measures again and fails if one of these limits is passed. Times are not checked; they belong to one computer.
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--write", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    r = measure()
    bad = {k: v for k, v in gaps(r).items() if v is None or not v <= LIMITS[k]}
    if a.write and not bad:
        NUMBERS.write_text(json.dumps(r, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
        REPORT.write_text(text(r), encoding="utf-8", newline="\n")
    if a.check:
        stored = json.loads(NUMBERS.read_text(encoding="utf-8"))
        same = lambda x: [(k["circuit"], k["qubits"]) for k in x["kernels"]]
        if stored["schema"] != r["schema"] or same(stored) != same(r) or {k: v for k, v in gaps(stored).items() if not v <= LIMITS[k]}:
            bad["stored report"] = "does not belong to this tool"
    elif not a.write:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text(r))
    print("differences:", gaps(r), "| failed:" if bad else "| ok", bad or "")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
