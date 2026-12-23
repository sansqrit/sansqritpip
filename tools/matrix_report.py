"""Measure matrix files, stores and products next to SciPy and write the results, also where SciPy is better.

python tools/matrix_report.py --out docs/MATRIX_STORAGE_RESULTS.md [--json rows.json] [--repeats 15]

Run it on an idle computer. It takes about three minutes.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp


def timed(f, repeats: int) -> dict:
    """Median, 95th percentile and a 95 percent bootstrap interval of the median, in milliseconds. The first call is not counted."""
    f()
    ms = []
    for _ in range(repeats):
        t = time.perf_counter()
        f()
        ms.append(1000 * (time.perf_counter() - t))
    rng = np.random.default_rng(0)
    m = np.median(rng.choice(ms, (1000, len(ms))), axis=1)
    return {"median": statistics.median(ms), "p95": float(np.percentile(ms, 95)), "low": float(np.percentile(m, 2.5)), "high": float(np.percentile(m, 97.5))}


def peak(f) -> float:
    """Largest traced memory during a call, in megabytes."""
    tracemalloc.start()
    try:
        f()
        return tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()


def peak_rss() -> float:
    """Largest memory of this process so far, in megabytes, as the operating system counts it."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "e", "f")]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError("the memory counter is not available")
        return c.peak / 1e6
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 1e6


def random_sparse(n: int, count: int, seed: int, complex_values: bool = False):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=count) + (1j * rng.normal(size=count) if complex_values else 0)
    m = sp.csr_matrix((v, (rng.integers(n, size=count), rng.integers(n, size=count))), shape=(n, n))
    m.sum_duplicates()
    m.sort_indices()
    return m


def ising(n: int):
    x, z, one = sp.csr_matrix([[0.0, 1], [1, 0]]), sp.csr_matrix([[1.0, 0], [0, -1]]), sp.identity(2, format="csr")

    def at(ops):
        m = sp.identity(1, format="csr")
        for q in range(n):
            m = sp.kron(m, ops.get(q, one), format="csr")
        return m

    return sum((at({q: z, q + 1: z}) for q in range(n - 1)), sp.csr_matrix((1 << n, 1 << n))) + 0.7 * sum((at({q: x}) for q in range(n)), sp.csr_matrix((1 << n, 1 << n)))


def corpus() -> dict:
    rng = np.random.default_rng(0)
    n = 4000
    shift = sp.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) * 7 + 3) % n)), shape=(n, n))
    return {
        "band of five, few different values": sp.diags([1.0, -4.0, 6.0, -4.0, 1.0], [-2, -1, 0, 1, 2], shape=(n, n), format="csr"),
        "random positions, random real values": random_sparse(n, 40000, 1),
        "random positions, random complex values": random_sparse(n, 40000, 2, True),
        "small dense blocks": sp.block_diag([rng.normal(size=(8, 8)) for _ in range(500)], format="csr"),
        "permutation": shift,
        "Ising energy of 12 spins": ising(12).tocsr(),
        "full, random": sp.csr_matrix(rng.normal(size=(200, 200))),
    }


# ------------------------------------------------------------------ sections
def files(folder: Path, repeats: int) -> list[dict]:
    from sansqrit.smx_a27 import SmxFile, encode_smx, write_smx
    rows = []
    for name, m in corpus().items():
        plain = m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
        buffer = io.BytesIO()
        sp.save_npz(buffer, m)
        p, q = folder / "m.smx", folder / "m.npz"
        report = write_smx(p, m)
        q.write_bytes(buffer.getvalue())
        x = np.random.default_rng(1).normal(size=m.shape[1])
        i, j = (int(a[len(a) // 2]) for a in m.nonzero())
        want = m @ x

        def read():
            with SmxFile(p) as f:
                return f.apply(x)

        def entry():
            with SmxFile(p) as f:
                return f.entry(i, j)

        with SmxFile(p) as f:
            back = f.read(max_entries=10 ** 7)
        exact = back.nnz == m.nnz and all(m[a, b] == v for a, b, v in back.entries[:: max(1, back.nnz // 500)]) and entry() == m[i, j] and np.allclose(read(), want, rtol=1e-12, atol=1e-9)
        rows.append({"matrix": name, "entries": int(m.nnz), "memory_bytes": plain, "npz_bytes": len(buffer.getvalue()), "smx_bytes": report["bytes"], "layout": report["layout"], "codec": report["codec"], "header_bytes": report["header_bytes"], "exact": bool(exact),
                     "write_ms": timed(lambda: encode_smx(m, layout=report["layout"], codec=report["codec"]), 5)["median"], "npz_write_ms": timed(lambda: sp.save_npz(io.BytesIO(), m), 5)["median"],
                     "apply_ms": timed(read, repeats)["median"], "npz_apply_ms": timed(lambda: sp.load_npz(q) @ x, repeats)["median"], "entry_ms": timed(entry, repeats)["median"], "npz_entry_ms": timed(lambda: sp.load_npz(q)[i, j], repeats)["median"],
                     "peak_mb": peak(read), "npz_peak_mb": peak(lambda: sp.load_npz(q) @ x)})
    return rows


def codecs(repeats: int) -> list[dict]:
    from sansqrit.smx_a27 import CODECS, compress, decompress
    rng = np.random.default_rng(0)
    smooth = np.sin(np.linspace(0, 6, 1 << 17))
    data = {"random numbers": rng.normal(size=1 << 17), "smooth numbers": smooth, "sorted positions": np.sort(rng.integers(1 << 40, size=1 << 17)).astype("<u8"), "eight different numbers": rng.choice(rng.normal(size=8), 1 << 17)}
    rows = []
    for name, a in data.items():
        raw = a.tobytes()
        for codec in CODECS:
            packed = compress(raw, codec, 8)
            if decompress(packed, codec, 8, len(raw)) != raw:
                raise SystemExit("a codec lost data")
            rows.append({"data": name, "codec": codec, "ratio": len(raw) / len(packed), "pack_mb_s": len(raw) / 1e3 / timed(lambda: compress(raw, codec, 8), 3)["median"],
                         "unpack_mb_s": len(raw) / 1e3 / timed(lambda: decompress(packed, codec, 8, len(raw)), 3)["median"], "peak_mb": peak(lambda: decompress(packed, codec, 8, len(raw)))})
    return rows


def parts(folder: Path) -> list[dict]:
    from sansqrit.smx_a27 import SmxFile, write_smx
    m = random_sparse(20000, 200000, 3)
    rows = []
    for size in (256, 1024, 4096, 16384, 1 << 18):
        r = write_smx(folder / "p.smx", m, layout="csr", codec="shuffle+zlib", part_entries=size)
        with SmxFile(folder / "p.smx") as f:
            header = f.stats["bytes_read"]
            for k in range(50):
                f._cache.clear()
                f.rows(397 * k, 397 * k + 1)
            asked = sum(int(m.indptr[397 * k + 1] - m.indptr[397 * k]) for k in range(50)) * 16
            rows.append({"entries_per_part": size, "parts": r["parts"], "file_bytes": r["bytes"], "header_bytes": header, "read_per_asked": (f.stats["bytes_read"] - header) / asked, "unpacked_per_asked": f.stats["bytes_unpacked"] / asked})
    return rows


def places(folder: Path, repeats: int) -> list[dict]:
    """One row of a matrix, from memory, a kept part, a file, a mapped file and a Parquet table."""
    from sansqrit.matrix_engine import SparseMatrix
    from sansqrit.smx_a27 import SmxFile, write_smx
    from sansqrit.store_a27 import read_parquet, write_parquet
    m = random_sparse(5000, 50000, 4)
    write_smx(folder / "a.smx", m, layout="csr", codec="shuffle+zlib", part_entries=1024)
    k = 2500
    want = {(k, int(j)): complex(v) for j, v in zip(m.indices[m.indptr[k]:m.indptr[k + 1]], m.data[m.indptr[k]:m.indptr[k + 1]])}
    rows = []

    def add(name, f, bytes_, opened=None):
        got = f()
        if (dict(((i, j), v) for i, j, v in got.entries) if isinstance(got, SparseMatrix) else got) != want:
            raise SystemExit(f"{name} gave a wrong row")
        rows.append({"place": name, "bytes": bytes_, **timed(f, repeats)})

    add("memory (SciPy CSR)", lambda: {(k, int(j)): complex(v) for j, v in zip(m.indices[m.indptr[k]:m.indptr[k + 1]], m.data[m.indptr[k]:m.indptr[k + 1]])}, m.data.nbytes + m.indices.nbytes + m.indptr.nbytes)
    size = (folder / "a.smx").stat().st_size
    with SmxFile(folder / "a.smx") as f, SmxFile(folder / "a.smx", keep_parts=0) as g, SmxFile(folder / "a.smx", keep_parts=0, mapped=True) as h:
        add("SMX, part already unpacked", lambda: f.rows(k, k + 1), size)
        add("SMX, file open", lambda: g.rows(k, k + 1), size)
        add("SMX, file mapped", lambda: h.rows(k, k + 1), size)

    def cold():
        with SmxFile(folder / "a.smx") as f:
            return f.rows(k, k + 1)

    add("SMX, opened each time", cold, size)
    try:
        write_parquet(folder / "a.parquet", {"m": SparseMatrix.from_scipy(m)})
        add("Parquet", lambda: read_parquet(folder / "a.parquet", "m", rows=(k, k + 1)), (folder / "a.parquet").stat().st_size)
    except ImportError:
        pass
    except Exception as exc:
        if "pyarrow" not in str(exc):
            raise
    return rows


CHILD = """
import sys
sys.path.insert(0, sys.argv[3])
from matrix_report import peak_rss, random_sparse
from sansqrit.product_a27 import ProductPlan
n, count = map(int, sys.argv[1].split(','))
a, b = random_sparse(n, count, 5), random_sparse(n, count, 6)
a @ random_sparse(n, 10, 1)
start = peak_rss()
if sys.argv[2] == 'plan':
    p = ProductPlan(a, b); p.values(a.data, b.data)
else:
    a @ b
print(peak_rss() - start)
"""


def lookup_parts(folder: Path, repeats: int) -> dict:
    """Where the time of reading one part goes: the disk, the digest, unpacking, and placing the numbers."""
    import hashlib

    from sansqrit.smx_a27 import SmxFile, _decode, decompress, write_smx
    m = random_sparse(5000, 50000, 4)
    out = {}
    for codec in ("raw", "shuffle+zlib", "bitshuffle+zlib"):
        write_smx(folder / "l.smx", m, layout="csr", codec=codec, part_entries=4096)
        with SmxFile(folder / "l.smx", keep_parts=0) as f:
            p = f.parts[5]
            blob = f._get(f._base + p["offset"], sum(p["packed"]))

            def unpack():
                at, streams = 0, []
                for item, raw, packed in zip(p["items"], p["raw"], p["packed"]):
                    streams.append(decompress(blob[at:at + packed], codec, item, raw))
                    at += packed
                return streams

            streams = unpack()
            out[codec] = {"read": timed(lambda: f._get(f._base + p["offset"], sum(p["packed"])), repeats)["median"], "digest": timed(lambda: hashlib.sha256(blob).hexdigest(), repeats)["median"],
                          "unpack": timed(unpack, repeats)["median"], "place": timed(lambda: _decode("csr", p, streams, f.real), repeats)["median"], "bytes": sum(p["packed"])}
    return out


def whole(folder: Path, repeats: int) -> list[dict]:
    """A complete product from memory, from a file and from a mapped file."""
    from sansqrit.smx_a27 import SmxFile, write_smx
    m = random_sparse(20000, 400000, 7)
    x = np.random.default_rng(0).normal(size=20000)
    want, size = m @ x, m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
    rows = [{"place": "memory (SciPy CSR)", **timed(lambda: m @ x, repeats), "peak_mb": size / 1e6}]
    for codec in ("raw", "shuffle+zlib"):
        write_smx(folder / "w.smx", m, layout="csr", codec=codec, part_entries=8192)
        for mapped in (False, True):
            def run():
                with SmxFile(folder / "w.smx", mapped=mapped) as f:
                    return f.apply(x)
            if not np.allclose(run(), want, rtol=1e-12, atol=1e-12):
                raise SystemExit("wrong product")
            rows.append({"place": f"SMX {'mapped' if mapped else 'file'}, {codec}", **timed(run, max(3, repeats // 3)), "peak_mb": peak(run)})
    return [{**r, "mb_s": size / 1e3 / r["median"]} for r in rows]


def catalogue(folder: Path, repeats: int) -> list[dict]:
    """Find one of 500 matrices and count its entries: a Parquet catalogue next to a compressed JSON list."""
    import gzip

    from sansqrit.matrix_engine import SparseMatrix
    from sansqrit.store_a27 import read_parquet, write_parquet
    rng = np.random.default_rng(1)
    items = {f"m{k:03}": SparseMatrix.from_entries((1 << 500, 1 << 500), {(int.from_bytes(rng.bytes(62), "big"), int(rng.integers(1000))): complex(rng.normal()) for _ in range(40)}) for k in range(500)}
    try:
        r = write_parquet(folder / "c.parquet", items)
    except Exception as exc:
        if "pyarrow" in str(exc):
            return []
        raise
    lines = "\n".join(json.dumps([n, [str(s) for s in m.shape], [[str(i), j, v.real, v.imag] for i, j, v in m.entries]]) for n, m in items.items())
    (folder / "c.json.gz").write_bytes(gzip.compress(lines.encode()))

    def scan():
        for line in gzip.decompress((folder / "c.json.gz").read_bytes()).decode().splitlines():
            n, shape, e = json.loads(line)
            if n == "m321":
                return SparseMatrix(tuple(map(int, shape)), tuple((int(i), j, complex(a, b)) for i, j, a, b in e))

    if read_parquet(folder / "c.parquet", "m321") != items["m321"] or scan() != items["m321"]:
        raise SystemExit("the catalogue returned another matrix")
    return [{"catalogue": "Parquet", "bytes": r["bytes"], **timed(lambda: read_parquet(folder / "c.parquet", "m321"), repeats)}, {"catalogue": "compressed JSON lines", "bytes": (folder / "c.json.gz").stat().st_size, **timed(scan, repeats)}]


def ways(repeats: int) -> dict:
    """The same product with the same number of multiplications, computed in five ways."""
    from sansqrit.matrix_engine import MatrixEngine, SparseMatrix
    from sansqrit.product_a27 import ProductPlan
    a, b = random_sparse(120, 1500, 8, True), random_sparse(120, 1500, 9, True)
    x, y, da, db = SparseMatrix.from_scipy(a), SparseMatrix.from_scipy(b), a.toarray(), b.toarray()
    engine = MatrixEngine()
    formula, plan = engine.plan(x, y), ProductPlan(a, b)
    want = da @ db
    if not np.allclose(formula.evaluate(x, y).to_dense(), want) or not np.allclose(plan.matrix(a.data, b.data).to_dense(), want) or not np.allclose((a @ b).toarray(), want):
        raise SystemExit("wrong product")
    out = {"products": plan.products, "ways": [
        ("stored formula, read term by term in Python", timed(lambda: formula.evaluate(x, y), 5)), ("stored formula, bound with NumPy", timed(lambda: plan.values(a.data, b.data), repeats)),
        ("SciPy, compiled, no formula", timed(lambda: a @ b, repeats)), ("dense BLAS, no formula", timed(lambda: da @ db, repeats))]}
    engine.stats.update(plan_hits=0, plan_misses=0)
    for _ in range(20):
        engine.multiply(x, y)
    fresh = MatrixEngine()
    t = time.perf_counter()
    fresh.multiply(x, y)
    out["ways"].append(("matrix engine with its cache", timed(lambda: engine.multiply(x, y), repeats)))
    return {**out, "engine_hits": engine.stats["plan_hits"], "engine_misses": engine.stats["plan_misses"], "engine_cold_ms": 1000 * (time.perf_counter() - t)}


def implicit(repeats: int) -> list[dict]:
    """Gates as rules on bits next to explicit sparse matrices of the full register."""
    from sansqrit.lower_a27 import lower
    from sansqrit.quantum import CircuitIR
    rows = []
    for n in (8, 11, 14):
        c = CircuitIR(n)
        c.x(0).cx(0, n - 1).ccx(0, n - 1, 1).cp(0.3, 1, n - 1).swap(1, n // 2).t(0)
        gates = []
        for ins in c.instructions:
            one = CircuitIR(n)
            one.append(ins.name, ins.qubits, ins.params)
            d = 1 << n
            m = sp.identity(1, format="csr", dtype=complex)
            q = lower(one).steps[0]
            v = lower(one).matrices()[0]
            col = np.arange(d)
            local = np.zeros(d, int)
            for w in q.wires:
                local = local * 2 + ((col >> w) & 1)
            to = np.array([r[0] for r in q.rows])
            m = sp.coo_matrix((v[to[local], local], ((col & ~q.mask) | np.array(q.offsets)[to[local]], col)), shape=(d, d)).tocsr()
            gates.append(m)
        p = lower(c, fuse=False)

        def explicit():
            x = np.zeros(1 << n, complex)
            x[0] = 1
            for g in gates:
                x = g @ x
            return x

        s, x = p.run()[0], explicit()
        if any(abs(x[k] - a) > 1e-14 for k, a in s.items()) or abs(np.linalg.norm(x) - 1) > 1e-12:
            raise SystemExit("wrong state")
        rows.append({"qubits": n, "gates": len(gates), "explicit_bytes": sum(g.data.nbytes + g.indices.nbytes + g.indptr.nbytes for g in gates), "rule_bytes": sum(m.nbytes for m in p.matrices()), "explicit_ms": timed(explicit, repeats)["median"], "rule_ms": timed(p.run, repeats)["median"]})
    return rows


def guard() -> list[dict]:
    """Forecast of the largest memory next to what the route really used."""
    from sansqrit import product_a27 as q
    one = np.ones((400, 1))
    cases = {"outer product": (sp.csr_matrix(one), sp.csr_matrix(one.T)), "random, 1 percent": (random_sparse(1000, 10000, 1), random_sparse(1000, 10000, 2)), "random, 10 percent": (random_sparse(400, 16000, 1), random_sparse(400, 16000, 2)),
             "band": (sp.diags([1.0, 2.0, 1.0], [-1, 0, 1], shape=(5000, 5000), format="csr"),) * 2}
    rows = []
    for name, (a, b) in cases.items():
        m = q._Compact(a, b)
        f = q._forecast(m)
        q._run("csr", m)
        real = (a @ b).nnz
        rows.append({"case": name, "products": f.products, "bound": f.max_entries, "entries": int(real), "forecast_mb": f.route_bytes["csr"] / 1e6, "used_mb": peak(lambda: q._run("csr", m))})
    if any(r["used_mb"] > r["forecast_mb"] + 0.1 or r["entries"] > r["bound"] for r in rows):
        raise SystemExit("a forecast was too low")
    return rows


def reuse(repeats: int) -> list[dict]:
    """New values on the same positions: SciPy from scratch, or a plan that is built once."""
    from sansqrit.product_a27 import ProductPlan
    rows = []
    for n, count in ((50, 300), (400, 4000), (2000, 20000), (2000, 100000), (300, 30000)):
        a, b = random_sparse(n, count, 5), random_sparse(n, count, 6)
        plan = ProductPlan(a, b)
        c = a @ b
        c.sort_indices()
        got = plan.values(a.data, b.data)
        if not np.allclose(sorted(got.real), sorted(c.data), rtol=1e-9, atol=1e-9) or len(got) != c.nnz:
            raise SystemExit("the plan gave another product")
        fresh, bind, build = timed(lambda: a @ b, repeats), timed(lambda: plan.values(a.data, b.data), repeats), timed(lambda: ProductPlan(a, b), max(3, repeats // 3))
        gain = fresh["median"] - bind["median"]
        rss = {k: float(subprocess.run([sys.executable, "-W", "ignore", "-c", CHILD, f"{n},{count}", k, str(Path(__file__).parent)], capture_output=True, text=True, check=True, env=os.environ).stdout) for k in ("scipy", "plan")}
        rows.append({"rows": n, "entries": count, "products": plan.products, "result": int(c.nnz), "scipy": fresh, "bind": bind, "build": build, "plan_bytes": plan.bytes, "break_even": build["median"] / gain if gain > 0 else None, "rss_mb": rss})
    return rows


def sweeps() -> list[dict]:
    from sansqrit.quantum import CircuitIR
    from sansqrit.store_a27 import encode_sweep, read_sweep
    rows = []
    for name, last in (("a phase on one qubit changes", lambda c, a: c.p(a, 7)), ("the first rotation changes", None), ("nothing changes", lambda c, a: c)):
        states = []
        for k in range(48):
            c = CircuitIR(8)
            for q in range(8):
                c.ry(0.3 + 0.1 * q + (0.01 * k if last is None and q == 0 else 0), q)
            for q in range(7):
                c.cx(q, q + 1)
            if last is not None:
                last(c, 0.01 * k)
            states.append(np.asarray(c.statevector()))
        t = time.perf_counter()
        data, r = encode_sweep(states)
        pack = time.perf_counter() - t
        t = time.perf_counter()
        ok = all(read_sweep(data, k).tobytes() == s.tobytes() for k, s in enumerate(states))
        rows.append({"sweep": name, **r, "pack_ms": 1000 * pack / 48, "read_ms": 1000 * (time.perf_counter() - t) / 48, "exact": ok})
    return rows


def widths() -> list[dict]:
    """From 1 to 500 qubits: what is stored for each family and which output was asked for, or the refusal."""
    from sansqrit.errors import ResourceLimitExceeded
    from sansqrit.lower_a27 import SeparableState, lower
    from sansqrit.quantum import CircuitIR

    def ghz(n):
        c = CircuitIR(n)
        c.h(0)
        for q in range(n - 1):
            c.cx(q, q + 1)
        s, r = lower(c).run()
        return f"{len(s)} amplitudes", "full state", abs(sum(abs(a) ** 2 for a in s.values()) - 1) < 1e-12 and set(s) == {0, (1 << n) - 1}

    def product(n):
        c = CircuitIR(n)
        for q in range(n):
            c.ry(0.5, q)
        s = SeparableState(c)
        return f"{s.stored} amplitudes", "each qubit's probability", all(abs(s.marginal(q) - np.sin(0.25) ** 2) < 1e-12 for q in range(n))

    def adder(n):
        c = CircuitIR(n)
        for q in range(0, n, 2):
            c.x(q)
        for q in range(n - 2):
            c.ccx(q, q + 1, q + 2)
        s, r = lower(c).run()
        bits = [1 - q % 2 for q in range(n)]
        for q in range(n - 2):
            bits[q + 2] ^= bits[q] & bits[q + 1]
        return f"{len(s)} amplitude", "full state", set(s) == {sum(b << q for q, b in enumerate(bits))}

    def mixed(n):
        c = CircuitIR(n)
        for layer in range(2):
            for q in range(n):
                c.ry(0.3 + 0.1 * q + layer, q)
            for q in range(n - 1):
                c.cx(q, q + 1)
        s, r = lower(c).run(max_support=1 << 14)
        want = c.statevector() if n <= 12 else None
        return f"{len(s)} amplitudes", "full state", want is not None and np.allclose([s.get(k, 0) for k in range(1 << n)], want, atol=1e-12)

    rows = []
    for name, f in (("GHZ", ghz), ("product of rotations", product), ("reversible logic", adder), ("layers of rotations and CNOT", mixed)):
        for n in (1, 2, 5, 10, 20, 50, 100, 200, 500):
            t = time.perf_counter()
            try:
                stored, output, ok = f(n)
                rows.append({"family": name, "qubits": n, "stored": stored, "output": output, "result": "correct" if ok else "WRONG"})
            except ResourceLimitExceeded as exc:
                rows.append({"family": name, "qubits": n, "stored": "-", "output": "full state", "result": f"refused: {exc}"})
            rows[-1]["ms"] = 1000 * (time.perf_counter() - t)
    return rows


# ------------------------------------------------------------------ text
def text(r: dict) -> str:
    kb = lambda b: f"{b / 1000:,.1f}"
    L = ["# Matrix files, stores and products: measured results", "",
         f"Written by `tools/matrix_report.py` with Sansqrit {r['versions']['sansqrit']}, Python {r['versions']['python']}, NumPy {r['versions']['numpy']} and SciPy {r['versions']['scipy']}; do not edit it by hand.", "",
         "The independent baseline is SciPy. All timings are medians on one desktop computer with one thread, so expect other numbers elsewhere. Every result was compared with SciPy or an exact answer first.", "",
         "## Files", "", "`npz` is SciPy's compressed file. The time for a product includes opening the file and the check of every digest.", "",
         "| Matrix | Entries | In memory, kB | npz, kB | SMX, kB | Chosen | Product, ms: npz / SMX | One entry, ms: npz / SMX | Peak, MB: npz / SMX |", "|---|---|---|---|---|---|---|---|---|"]
    for x in r["files"]:
        L.append(f"| {x['matrix']} | {x['entries']:,} | {kb(x['memory_bytes'])} | {kb(x['npz_bytes'])} | {kb(x['smx_bytes'])} | {x['layout']}, {x['codec']} | {x['npz_apply_ms']:.1f} / {x['apply_ms']:.1f} | {x['npz_entry_ms']:.1f} / {x['entry_ms']:.1f} | {x['npz_peak_mb']:.1f} / {x['peak_mb']:.1f} |")
    larger, slower = [x["matrix"] for x in r["files"] if x["smx_bytes"] >= x["npz_bytes"]], [x["matrix"] for x in r["files"] if x["apply_ms"] > x["npz_apply_ms"]]
    L += ["", f"SMX was smaller than npz in {len(r['files']) - len(larger)} of {len(r['files'])} cases" + (f" and not smaller for: {', '.join(larger)}" if larger else "") + f". A full product from the file was slower than with npz in {len(slower)} of {len(r['files'])} cases.",
          f"Writing is slower: with the layout already chosen SMX took {min(x['write_ms'] / x['npz_write_ms'] for x in r['files']):.1f} to {max(x['write_ms'] / x['npz_write_ms'] for x in r['files']):.1f} times as long as npz, and `auto` tries up to 24 combinations.", "",
          "## Codecs", "", "One megabyte of 8-byte numbers. `zstd` needs Python 3.14 and is used only when you ask for it.", "", "| Data | Codec | Times smaller | Pack, MB/s | Unpack, MB/s | Peak, MB |", "|---|---|---|---|---|---|"]
    L += [f"| {x['data']} | {x['codec']} | {x['ratio']:.2f} | {x['pack_mb_s']:.0f} | {x['unpack_mb_s']:.0f} | {x['peak_mb']:.1f} |" for x in r["codecs"]]
    L += ["", "`raw` only copies. Random numbers cannot be compressed much by any lossless codec.", "", "## Reading a part", "", "50 single rows of a matrix with 200,000 entries. Smaller parts read less for a small question but make the file and its header larger.", "",
          "| Entries per part | Parts | File, kB | Header, kB | Bytes read per byte asked | Bytes unpacked per byte asked |", "|---|---|---|---|---|---|"]
    L += [f"| {x['entries_per_part']:,} | {x['parts']} | {kb(x['file_bytes'])} | {kb(x['header_bytes'])} | {x['read_per_asked']:.1f} | {x['unpacked_per_asked']:.1f} |" for x in r["parts"]]
    L += ["", "## Where a row is kept", "", "One row of a matrix with 50,000 entries.", "", "| Place | Size, kB | Median, ms | 95 % interval | 95th percentile |", "|---|---|---|---|---|"]
    L += [f"| {x['place']} | {kb(x['bytes'])} | {x['median']:.3f} | {x['low']:.3f} to {x['high']:.3f} | {x['p95']:.3f} |" for x in r["places"]]
    L += ["", "Use memory in inner loops, and files or Parquet to keep and to find things.", "", "Where the time of one part of 4,096 entries goes, in ms:", "", "| Codec | Packed, kB | Read | Digest | Unpack | Place |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {kb(x['bytes'])} | {x['read']:.3f} | {x['digest']:.3f} | {x['unpack']:.3f} | {x['place']:.3f} |" for k, x in r["lookup"].items()]
    L += ["", "A complete product with a matrix of 400,000 entries. For SciPy the peak is the matrix itself, which must be in memory.", "", "| Place | ms | MB/s | Peak, MB |", "|---|---|---|---|"]
    L += [f"| {x['place']} | {x['median']:.1f} | {x['mb_s']:.0f} | {x['peak_mb']:.1f} |" for x in r["whole"]]
    if r["catalogue"]:
        L += ["", "Finding one of 500 matrices with positions of 500 bits:", "", "| Catalogue | Size, kB | Median, ms |", "|---|---|---|"]
        L += [f"| {x['catalogue']} | {kb(x['bytes'])} | {x['median']:.1f} |" for x in r["catalogue"]]
    w = r["ways"]
    L += ["", "## A stored formula still has to be calculated", "", f"The same product with {w['products']:,} multiplications:", "", "| Way | Median, ms | 95th percentile |", "|---|---|---|"]
    L += [f"| {name} | {t['median']:.3f} | {t['p95']:.3f} |" for name, t in w["ways"]]
    L += ["", f"The matrix engine found its plan in {w['engine_hits']} of {w['engine_hits'] + w['engine_misses']} calls; the first call of a new engine took {w['engine_cold_ms']:.1f} ms. Keeping a formula saves the search for matching positions, not the multiplications.", "", "## Reusing the structure of a product", "",
          "The positions stay the same and the values change. SciPy multiplies from scratch; a plan is built once and then only bound to new values. Break-even is the number of products after which the plan has paid for itself.", "",
          "| Size | Entries in each | Multiplications | SciPy, ms | Bind, ms | Build, ms | Break-even | Plan, MB | Extra process memory, MB: SciPy / plan |", "|---|---|---|---|---|---|---|---|---|"]
    show = lambda t: f"{t['median']:.2f} ({t['low']:.2f} to {t['high']:.2f}; p95 {t['p95']:.2f})"
    paid = lambda x: "never" if x["break_even"] is None else f"{x['break_even']:.0f}"
    L += [f"| {x['rows']} | {x['entries']:,} | {x['products']:,} | {show(x['scipy'])} | {show(x['bind'])} | {x['build']['median']:.2f} | {paid(x)} | {x['plan_bytes'] / 1e6:.1f} | {x['rss_mb']['scipy']:.0f} / {x['rss_mb']['plan']:.0f} |" for x in r["reuse"]]
    never = sum(x["break_even"] is None for x in r["reuse"])
    L += ["", f"Binding was not faster than SciPy in {never} of {len(r['reuse'])} cases. A plan is therefore never chosen automatically. It is useful for looking at where a result comes from and for zeros that must keep their place; for speed, measure your own case.", "",
          "## Parameter sweeps", "", "48 states of 8 qubits. Differences help only if many numbers stay the same.", "", "| Sweep | Raw, kB | Each alone, kB | With differences, kB | Stored as difference | Write, ms each | Read, ms each |", "|---|---|---|---|---|---|---|"]
    L += [f"| {x['sweep']} | {kb(x['raw_bytes'])} | {kb(x['bytes_stored_alone'])} | {kb(x['bytes'])} | {x['stored_as_change']} of {x['snapshots']} | {x['pack_ms']:.2f} | {x['read_ms']:.2f} |" for x in r["sweeps"]]
    L += ["", "## Rules instead of tables", "", "Six gates that move or phase basis states, on one basis state.", "", "| Qubits | Matrices of the full register, kB | Rules, kB | Matrices, ms | Rules, ms |", "|---|---|---|---|---|"]
    L += [f"| {x['qubits']} | {kb(x['explicit_bytes'])} | {kb(x['rule_bytes'])} | {x['explicit_ms']:.2f} | {x['rule_ms']:.2f} |" for x in r["implicit"]]
    L += ["", "The time of building the matrices is not counted.", "", "## Forecast of the memory", "", "| Product | Multiplications | Entries at most | Entries | Forecast, MB | Used, MB |", "|---|---|---|---|---|---|"]
    L += [f"| {x['case']} | {x['products']:,} | {x['bound']:,} | {x['entries']:,} | {x['forecast_mb']:.2f} | {x['used_mb']:.2f} |" for x in r["guard"]]
    L += ["", "The forecast is an upper bound, so some products that would fit are refused.", "", "## 1 to 500 qubits", "", "Width alone says little: what counts is how many amplitudes a family needs. `refused` means that the limit was reached and nothing was returned.", "", "| Family | Qubits | Stored | Output | Result | ms |", "|---|---|---|---|---|---|"]
    L += [f"| {x['family']} | {x['qubits']} | {x['stored']} | {x['output']} | {x['result']} | {x['ms']:.1f} |" for x in r["widths"]]
    L += ["", "## What this does not show", "", "- No GPU, no cluster and no vendor library with reusable symbolic products (such as cuSPARSE or MKL) was measured.", "- LZ4 and ZFP were not measured; neither is part of Python or of this package.",
          "- The methods are established ones: compressed sparse rows, content addressing, byte shuffling, symbolic and numeric phases of sparse products. Nothing here is a new algorithm.", ""]
    return "\n".join(L)


def main() -> None:
    import sansqrit
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    ap.add_argument("--repeats", type=int, default=15)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        r = {"versions": {"sansqrit": sansqrit.__version__, "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}, "files": files(folder, a.repeats), "codecs": codecs(a.repeats), "parts": parts(folder), "places": places(folder, a.repeats),
             "lookup": lookup_parts(folder, a.repeats), "whole": whole(folder, a.repeats), "catalogue": catalogue(folder, a.repeats), "ways": ways(a.repeats), "implicit": implicit(a.repeats), "guard": guard(), "reuse": reuse(a.repeats), "sweeps": sweeps(), "widths": widths()}
    bad = [x for x in r["files"] + r["sweeps"] if not x["exact"]] + [x for x in r["widths"] if x["result"] == "WRONG"]
    if bad:
        raise SystemExit(f"wrong results, nothing was written: {bad}")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    Path(a.out).write_text(text(r), encoding="utf-8", newline="\n")
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
