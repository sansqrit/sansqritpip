"""Compare the speed of this source tree with the last release, on one machine and in one run.

    python tools/performance_gate.py --baseline-src <old>/src [--current-src src] [--report report.json]
    python tools/performance_gate.py --baseline-git <commit>       takes the old source from the git history
    python tools/performance_gate.py                               uses the commit in tools/performance_baseline.json

Old and new code run in alternating processes, so a busy or slow machine affects both. A workload is only compared if both
versions return the same answer to the same input; otherwise it is reported as "incomparable" and no speed is stated.
A regression is a slowdown that is reproducible: the median and the fastest time must both be over the limit, in two separate
measurements. Other programs can only make a sample slower, so the fastest time is the steadiest figure on a busy machine.
A slowdown seen in one measurement only is reported as "uncertain". ``release_a16.performance_gate`` checks that the two records
are comparable at all.

Exit code 1 means a regression without an approval in tools/performance_baseline.json, or a workload that cannot be compared and
is not approved. An approval names the workload, the largest accepted ratio, the version it is valid for, a reason and a person.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "tools/performance_baseline.json"


# ------------------------------------------------------------------ workloads
def workloads() -> dict:
    """name -> function that returns a comparable answer. They use only functions that exist in both versions."""
    import numpy as np
    import sansqrit as sq
    from sansqrit import dsl
    from sansqrit.quantum import PauliSum, qft_circuit
    from sansqrit.quantum.qasm_io import circuit_to_qasm3, parse_qasm

    def layers(n, depth, seed=1):
        rng, c = np.random.default_rng(seed), sq.CircuitIR(n)
        for d in range(depth):
            for q in range(n):
                c.ry(float(rng.uniform(0, 3)), q)
                c.rz(float(rng.uniform(0, 3)), q)
            for q in range(d % 2, n - 1, 2):
                c.cx(q, q + 1)
        return c

    dense, wide = layers(13, 8), layers(20, 12)
    text = circuit_to_qasm3(wide)
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 10, (31, 2)).tolist()
    values, weights = [int(v) for v in rng.integers(5, 40, 40)], [int(v) for v in rng.integers(3, 20, 40)]
    from sansqrit.decision.logistics import VehicleRouting, _solve
    routing = VehicleRouting().validate({"locations": pts, "demands": [0] + [1] * 30, "vehicles": [8] * 5})
    program = "let total = 0\nfor i in range(400) {\n    total += i * i\n}\n" + "\n".join(f"fn f{k}(x) {{\n    return x + {k}\n}}" for k in range(150))
    observable = PauliSum(13, {"Z" * 13: 1.0, "X" + "I" * 12: 0.5})

    def clifford():
        engine = sq.QuantumEngine.create(300, backend="stabilizer")
        for q in range(300):
            engine.H(q)
        for q in range(299):
            engine.CNOT(q, q + 1)
        return 300

    from sansqrit.compiler import CompilerTarget, compile_circuit
    from sansqrit.routing_a22 import sabre_route
    medium = layers(8, 6)
    line = CompilerTarget(coupling=tuple((q, q + 1) for q in range(7)), name="line")
    far = layers(12, 1)
    for a in range(12):
        far.cx(a, (5 * a + 3) % 12 if (5 * a + 3) % 12 != a else (a + 1) % 12)
    grid = [(a, b) for a in range(12) for b in range(12) if (b == a + 1 and a % 4 != 3) or b == a + 4]

    return {
        "compile_for_line": lambda: compile_circuit(medium, target=line).circuit.to_dict(),
        "route_on_grid": lambda: sabre_route(far, grid, seed=1).circuit.to_dict(),
        "statevector_13_qubits": lambda: np.round(np.abs(dense.statevector()[:64]) ** 2, 9).tolist(),
        "statevector_qft_14": lambda: np.round(np.abs(qft_circuit(14).statevector()[:64]) ** 2, 9).tolist(),
        "expectation_13_qubits": lambda: round(float(np.real(observable.expectation(dense.statevector()))), 9),
        "stabilizer_300_qubits": clifford,
        "openqasm3_read": lambda: len(parse_qasm(text)),
        "openqasm3_write": lambda: hashlib.sha256(circuit_to_qasm3(wide).encode()).hexdigest(),
        "language_translation": lambda: hashlib.sha256("".join(dsl.translate(program).split()).encode()).hexdigest(),
        "knapsack_highs": lambda: sq.run("optimization.knapsack", values=values, weights=weights, capacity=150).objective,
        "routing_savings_30": lambda: round(_solve("heuristic-savings", routing, None).objective, 9),
    }


def load(path: str | None) -> dict:
    if path is None:
        return workloads()
    spec = importlib.util.spec_from_file_location("gate_workloads", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.workloads()


def child(path: str | None, names: list[str], inner: int) -> None:
    out = {}
    for name, call in load(path).items():
        if names and name not in names:
            continue
        try:
            answer = call()
            started = time.perf_counter()
            call()
            loops = max(1, min(200, int(0.02 / max(time.perf_counter() - started, 1e-7))))  # at least about 20 ms per timing
            best = float("inf")
            for _ in range(inner):
                started = time.perf_counter()
                for _ in range(loops):
                    call()
                best = min(best, (time.perf_counter() - started) / loops)
            out[name] = {"seconds": best, "answer": hashlib.sha256(json.dumps(answer, sort_keys=True).encode()).hexdigest()}
        except Exception as exc:  # a workload that fails must not look fast
            out[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    print("@result " + json.dumps(out))


# ----------------------------------------------------------------- measurement
def sample(src: Path, path: str | None, names, inner: int) -> dict:
    env = {**os.environ, "PYTHONPATH": str(src), "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        env["SANSQRIT_HOME"] = work
        r = subprocess.run([sys.executable, "-W", "ignore", str(Path(__file__).resolve()), "--child", path or "-", str(inner), *names], cwd=work, env=env, capture_output=True, text=True, timeout=900)
    line = next((x for x in r.stdout.splitlines() if x.startswith("@result ")), None)
    if r.returncode or line is None:
        raise SystemExit(f"measuring {src} failed: {r.stderr[-800:]}")
    return json.loads(line[8:])


def measure(baseline: Path, current: Path, path: str | None = None, *, names=(), samples: int = 5, inner: int = 3) -> dict:
    """Alternating samples: {workload: (old rows, new rows)}."""
    rows: dict[str, tuple[list, list]] = {}
    for k in range(samples):
        order = [(0, baseline), (1, current)]
        for side, src in order if k % 2 == 0 else order[::-1]:
            for name, row in sample(src, path, list(names), inner).items():
                rows.setdefault(name, ([], []))[side].append(row)
    return rows


def judge(rows: dict, *, limit: float, samples: int) -> dict:
    from sansqrit.release_a16 import performance_gate
    machine = f"{platform.platform()} {platform.machine()} Python {platform.python_version()}"
    out = {}
    for name, sides in rows.items():
        errors = [r["error"] for side in sides for r in side if "error" in r]
        answers = [{r.get("answer") for r in side} for side in sides]
        if errors or any(len(side) != samples for side in sides):
            out[name] = {"status": "incomparable", "why": errors[0] if errors else "only one version has this workload"}
        elif len(answers[0]) != 1 or answers[0] != answers[1]:
            out[name] = {"status": "incomparable", "why": "the two versions return different answers"}
        else:
            # matching answers in every process are the verified reference that performance_gate asks for
            record = [{"workload_digest": name, "backend": "cpu", "timing_boundary": "call, imports and first call excluded", "environment": machine,
                       "reference_digest": min(answers[0]), "reference_verified": True, "seconds": [r["seconds"] for r in side]} for side in sides]
            out[name] = performance_gate(record[0], record[1], relative_limit=limit, min_repeats=min(5, samples))
            out[name]["fastest_ratio"] = min(record[1]["seconds"]) / min(record[0]["seconds"])
            out[name]["seconds"] = {"baseline": record[0]["seconds"], "current": record[1]["seconds"]}
    return out


def approvals(policy: dict, version: str) -> dict:
    out = {}
    for a in policy.get("approvals", []):
        if set(a) != {"workload", "max_ratio", "version", "reason", "approved_by"} or not all(str(v).strip() for v in a.values()):
            raise SystemExit(f"an approval needs workload, max_ratio, version, reason and approved_by: {a}")
        if a["version"] == version:
            out[a["workload"]] = a
    return out


def compare(baseline: Path, current: Path, path: str | None = None, *, policy: dict | None = None, version: str = "", limit: float = 0.25, samples: int = 5, inner: int = 3) -> dict:
    if not 3 <= samples <= 100:
        raise SystemExit("between 3 and 100 samples")
    first = judge(measure(baseline, current, path, samples=samples, inner=inner), limit=limit, samples=samples)
    over = lambda r: [r.get(k, 0) > 1 + limit for k in ("median_ratio", "fastest_ratio")]
    slow = [n for n, r in first.items() if any(over(r))]
    if slow:
        again = judge(measure(baseline, current, path, names=slow, samples=samples, inner=inner), limit=limit, samples=samples)
        for n in slow:
            first[n]["second_measurement"] = {k: again[n].get(k) for k in ("status", "median_ratio", "fastest_ratio")}
            first[n]["status"] = "regression" if all(over(first[n]) + over(again[n])) else "uncertain"
    allowed = approvals(policy or {}, version)
    failed = []
    for name, r in first.items():
        a = allowed.get(name)
        if r["status"] in {"regression", "incomparable"}:
            ratio = max(r.get("median_ratio", 0), (r.get("second_measurement") or {}).get("median_ratio") or 0)
            if a and ratio <= a["max_ratio"]:
                r["approved"] = {"reason": a["reason"], "by": a["approved_by"], "max_ratio": a["max_ratio"]}
            else:
                failed.append(name)
    return {"passed": not failed, "failed": failed, "limit": limit, "samples": samples, "python": platform.python_version(), "machine": platform.platform(), "results": first}


def from_git(commit: str, into: Path) -> Path:
    archive = into / "baseline.tar"
    with archive.open("wb") as f:
        r = subprocess.run(["git", "-C", str(ROOT), "archive", commit, "src"], stdout=f)
    if r.returncode:
        raise SystemExit(f"commit {commit} is not in this repository; fetch it, or give --baseline-src")
    with tarfile.open(archive) as t:
        if hasattr(tarfile, "data_filter"):
            t.extractall(into, filter="data")
        else:
            t.extractall(into)
    return into / "src"


def main() -> int:
    if sys.argv[1:2] == ["--child"]:
        child(None if sys.argv[2] == "-" else sys.argv[2], sys.argv[4:], int(sys.argv[3]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline-src")
    ap.add_argument("--baseline-git")
    ap.add_argument("--current-src", default=str(ROOT / "src"))
    ap.add_argument("--limit", type=float, default=0.25, help="slowdown that counts as a regression (0.25 = 25 percent)")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--report")
    a = ap.parse_args()
    sys.path.insert(0, a.current_src)
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    import sansqrit
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        old = Path(a.baseline_src).resolve() if a.baseline_src else from_git(a.baseline_git or policy["baseline"]["commit"], Path(work))
        report = compare(old, Path(a.current_src).resolve(), policy=policy, version=sansqrit.__version__, limit=a.limit, samples=a.samples)
    report["baseline"] = a.baseline_src or a.baseline_git or policy["baseline"]
    for name, r in report["results"].items():
        ratio = f"new/old {r['median_ratio']:.2f} (median) {r['fastest_ratio']:.2f} (fastest)" if "median_ratio" in r else r.get("why", "")
        print(f"{r['status']:<13}{name:<26}{ratio}" + (f"   approved: {r['approved']['reason']}" if "approved" in r else ""))
    print("passed" if report["passed"] else "FAILED: " + ", ".join(report["failed"]))
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
