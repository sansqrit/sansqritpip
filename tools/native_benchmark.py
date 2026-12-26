"""Cold and warm time and peak memory of binding values into a formula plan, C++ kernel against NumPy (V2-073).

    python tools/native_benchmark.py            # prints one JSON line per method, and a GitHub notice in CI

Cold is a new process: import, plan and first bind. Warm is the median of 30 further binds. Peak memory is the largest
resident size of that process, so it includes Python, NumPy and SciPy.
"""
import json
import os
import platform
import subprocess
import sys
import time

SIZE, PER_ROW = 3000, 12


def peak_bytes() -> int:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), *((n, ctypes.c_size_t) for n in (
                "peak", "current", "quota_peak_paged", "quota_paged", "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile"))]

        counters = Counters(cb=ctypes.sizeof(Counters))
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError("cannot read the memory use")
        return counters.peak
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def one(method: str) -> dict:
    started = time.perf_counter()
    import numpy as np

    from sansqrit.matrix_engine import MatrixEngine, SparseMatrix
    rng = np.random.default_rng(1)

    def matrix():
        entries = {(i, int(j)): complex(rng.normal(), rng.normal()) for i in range(SIZE) for j in rng.choice(SIZE, PER_ROW, replace=False)}
        return SparseMatrix.from_entries((SIZE, SIZE), entries)

    a, b = matrix(), matrix()
    engine = MatrixEngine(max_terms=2_000_000, max_cached_terms=4_000_000)
    plan = engine.plan(a, b)
    left, right = [v for _, _, v in a.entries], [v for _, _, v in b.entries]
    _, values = plan.bind_values(left, right, method=method)
    cold = time.perf_counter() - started
    times = []
    for _ in range(30):
        t = time.perf_counter()
        plan.bind_values(left, right, method=method)
        times.append(time.perf_counter() - t)
    return {"method": method, "terms": len(plan.terms), "outputs": len(values), "cold_seconds": round(cold, 4),
            "warm_seconds": round(sorted(times)[15], 6), "peak_bytes": peak_bytes(), "sum": [round(float(values.sum().real), 6), round(float(values.sum().imag), 6)]}


def main() -> int:
    if len(sys.argv) == 2:
        print(json.dumps(one(sys.argv[1])))
        return 0
    results = []
    for method in ("numpy", "cpp"):
        done = subprocess.run([sys.executable, os.path.abspath(__file__), method], capture_output=True, text=True, timeout=600)
        if done.returncode:
            print(done.stderr[-2000:], file=sys.stderr)
            return 1
        results.append(json.loads(done.stdout.splitlines()[-1]))
        print(done.stdout.strip())
    a, b = results
    if a["outputs"] != b["outputs"] or any(abs(x - y) > 1e-5 for x, y in zip(a["sum"], b["sum"])):
        print("the two methods disagree", file=sys.stderr)
        return 1
    if os.environ.get("GITHUB_ACTIONS"):
        text = "; ".join(f"{r['method']}: cold {r['cold_seconds']} s, warm {r['warm_seconds']} s, peak {r['peak_bytes'] >> 20} MiB" for r in results)
        print(f"::notice title=native kernel on {platform.system()} {platform.machine()}::{a['terms']} terms; {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
