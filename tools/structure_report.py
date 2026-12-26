"""Measure compressed states and matrices next to dense and sparse arrays, MQT DDSIM and Stim, also where the compressed form is worse.

python tools/structure_report.py --out docs/STRUCTURE_RESULTS.md [--json rows.json] [--quick]

Run it on an idle computer. MQT DDSIM (``mqt.ddsim``) and Stim are compared when they are installed; otherwise their columns say so.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import scipy
import scipy.sparse as sp

import sansqrit
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix
from sansqrit.noise_a11 import exact_noisy
from sansqrit.quantum.circuit_ir import CircuitIR, ghz_circuit, qft_circuit
from sansqrit.sampler_a29 import PauliNoise, StabilizerState, frame_sample, stim_text
from sansqrit.structures_a29 import NearManager, Train, circuit_diagram, compare_forms
from sansqrit.weighted_dd import DDManager

try:
    import mqt.core.dd as mqt_dd
    from mqt.core import load as mqt_load
    from mqt.ddsim import CircuitSimulator
except (ImportError, OSError):
    mqt_dd = None
try:
    import stim
except ImportError:
    stim = None

QUICK = False


def timed(f, budget=0.4, most=25):
    """Median milliseconds; slow functions run less often."""
    out, start = [], time.perf_counter()
    while len(out) < (2 if QUICK else most) and (len(out) < 3 or time.perf_counter() - start < budget):
        t = time.perf_counter()
        f()
        out.append(1000 * (time.perf_counter() - t))
        if out[-1] > 1000 * budget:
            break
    return statistics.median(out)


def peak(f):
    """Peak kilobytes that Python and NumPy allocate during f."""
    tracemalloc.start()
    try:
        f()
        return tracemalloc.get_traced_memory()[1] / 1024
    finally:
        tracemalloc.stop()


def number(x):
    if x is None:
        return "-"
    if isinstance(x, str) or isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:.2g}" if abs(x) < 10 else f"{x:,.0f}"


def table(rows, columns):
    head = [title for _, title in columns]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|",
                      *("| " + " | ".join(number(r.get(k)) for k, _ in columns) + " |" for r in rows)])


# ------------------------------------------------------------------------- inputs
def matrices(n):
    size, rng = 1 << n, np.random.default_rng(n)
    h = np.eye(1)
    for _ in range(n):
        h = np.kron(h, np.array([[1, 1], [1, -1]]) / math.sqrt(2))
    k = np.arange(size)
    shuffle = np.zeros((size, size))
    shuffle[(5 * k + 3) % size, k] = 1
    sparse = np.zeros((size, size))
    sparse[rng.integers(size, size=4 * size), rng.integers(size, size=4 * size)] = rng.normal(size=4 * size)
    return {"Hadamard on every qubit": h + 0j, "Fourier transform": np.exp(2j * np.pi * np.outer(k, k) / size) / math.sqrt(size),
            "5x + 3 modulo the size": shuffle + 0j, "random phases on the diagonal": np.diag(np.exp(1j * rng.uniform(0, 6, size))),
            "random, 4 entries per row": sparse + 0j, "random, all entries": rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))}


def pairs(n):
    """Every qubit of the lower half is entangled with one of the upper half: good for no order that keeps the halves apart."""
    c = CircuitIR(n)
    for k in range(n // 2):
        c.h(k)
        c.rz(0.1 + k, k)
        c.cx(k, k + n // 2)
        c.ry(0.3 * k + 0.2, k + n // 2)
    return c


def layers(n, depth, seed=0):
    c, rng = CircuitIR(n), np.random.default_rng(seed)
    for d in range(depth):
        for q in range(n):
            c.ry(float(rng.uniform(-3, 3)), q)
        for q in range(d % 2, n - 1, 2):
            c.cz(q, q + 1)
    return c


def fourier(n):
    c = CircuitIR(n)
    c.x(0)
    c.x(n // 2)
    for i in qft_circuit(n):
        c.append(i.name, i.qubits, i.params)
    return c


def clifford(n, depth=6, seed=0):
    c, rng = CircuitIR(n), np.random.default_rng(seed)
    for _ in range(depth):
        for q in range(n):
            c.append(["H", "S", "X"][rng.integers(3)], [q])
        w = rng.permutation(n)
        for a in range(0, n - 1, 2):
            c.cx(int(w[a]), int(w[a + 1]))
    return c


def repetition(distance, rounds):
    n, c, bit = 2 * distance - 1, None, 0
    c = CircuitIR(n, rounds * (distance - 1) + distance)
    for _ in range(rounds):
        for side in (0, 1):
            for a in range(distance - 1):
                c.cx(a + side, distance + a)
        for a in range(distance - 1):
            c.measure(distance + a, bit)
            c.reset(distance + a)
            bit += 1
    c.measure(list(range(distance)), list(range(bit, bit + distance)))
    return c


# ------------------------------------------------------------------------- sections
def products(n):
    rows = []
    for name, a in matrices(n).items():
        b, exact, s = a.conj().T, a @ a.conj().T, sp.csr_matrix(a)
        t = s.conj().T.tocsr()
        m = NearManager(max_work=10_000_000)
        x, y = m.from_dense(a), m.from_dense(b)
        z = m.multiply(x, y)

        def fresh():
            m._mul.clear()
            m._sum.clear()
            return m.multiply(x, y)
        row = {"matrix": name, "entries": int(np.count_nonzero(a)), "nodes": x.node_count, "product_nodes": z.node_count, "error": float(np.abs(z.to_dense() - exact).max()),
               "dense_ms": timed(lambda: a @ b), "csr_ms": timed(lambda: s @ t), "diagram_ms": timed(fresh), "dense_kb": peak(lambda: a @ b), "csr_kb": peak(lambda: s @ t), "diagram_kb": peak(fresh)}
        if mqt_dd is not None:
            p = mqt_dd.DDPackage(n)
            u, v = p.from_matrix(np.ascontiguousarray(a)), p.from_matrix(np.ascontiguousarray(b))
            w = p.matrix_multiply(u, v)
            row["mqt_nodes"] = u.size() - 1
            row["mqt_error"] = float(np.abs(np.asarray(w.get_matrix(n)) - exact).max())
            times = []
            for _ in range(3):  # its own caches would answer a repeated product, so every run gets a new package
                p = mqt_dd.DDPackage(n)
                u, v = p.from_matrix(np.ascontiguousarray(a)), p.from_matrix(np.ascontiguousarray(b))
                start = time.perf_counter()
                p.matrix_multiply(u, v)
                times.append(1000 * (time.perf_counter() - start))
            row["mqt_ms"] = statistics.median(times)
        rows.append(row)
    return rows


def orders():
    small, large = (8, 10) if QUICK else (14, 20)
    cases = {f"GHZ, {large}": ghz_circuit(large), f"Fourier transform of one basis state, {large}": fourier(large), f"entangled pairs across the middle, {small}": pairs(small),
             f"entangled pairs across the middle, {large}": pairs(large), "random layers, 8": layers(6 if QUICK else 8, 4)}
    rows = []
    for name, c in cases.items():
        row = {"circuit": name}
        exact = c.statevector()
        rng = np.random.default_rng(0)
        probe = [int(v) for v in rng.integers(1 << c.n_qubits, size=200)]
        for kind, reorder in (("fixed", False), ("live", True)):
            try:
                d = circuit_diagram(c, reorder=reorder)
            except ResourceLimitExceeded as e:
                row[f"{kind}_nodes"] = f"limit: {e}"
                continue
            off = max(abs(d.entry(k) - exact[k]) for k in probe)
            row |= {f"{kind}_nodes": d.node_count, f"{kind}_peak": d.report["peak_nodes"], f"{kind}_ms": 1000 * d.report["seconds"], f"{kind}_error": off, f"{kind}_kb": peak(lambda r=reorder: circuit_diagram(c, reorder=r))}
            if reorder:
                row |= {"reorderings": d.report["reorderings"], "reordering_ms": 1000 * d.report["reordering_seconds"]}
        if mqt_dd is not None:
            q, times = mqt_load(c.to_qasm3()), []
            for _ in range(3):
                sim = CircuitSimulator(q)
                start = time.perf_counter()
                sim.simulate(1)
                times.append(1000 * (time.perf_counter() - start))
            row |= {"ddsim_ms": statistics.median(times), "ddsim_nodes": sim.get_constructed_dd().size() - 1}
        rows.append(row)
    return rows


def trains():
    n, rows = 8 if QUICK else 12, []
    for name, c in {"GHZ": ghz_circuit(n), "Fourier transform of one basis state": fourier(n), "local layers, depth 4": layers(n, 4), "local layers, depth 16": layers(n, 16)}.items():
        v = c.statevector()
        for limit in (1024, 8):
            t = Train.from_circuit(c, max_bond=limit)
            r = t.report()
            rows.append({"object": f"state: {name}", "limit": limit, "tensors": r["tensors"], "bond": r["max_bond"], "bytes": r["bytes"], "dense_bytes": v.nbytes, "ms": 1000 * r["seconds"],
                         "fidelity": abs(np.vdot(v, t.to_dense())) ** 2 / t.norm() ** 2, "distance": float(np.linalg.norm(t.to_dense() - v)), "bound": r["error"]})
    m = 5 if QUICK else 7
    for name, a in matrices(m).items():
        for limit in (1024, 8):
            t = Train.from_dense(a, max_bond=limit, tolerance=1e-13)
            r = t.report()
            ms = timed(lambda: Train.from_dense(a, max_bond=limit, tolerance=1e-13))
            rows.append({"object": f"matrix: {name}", "limit": limit, "tensors": r["tensors"], "bond": r["max_bond"], "bytes": r["bytes"], "dense_bytes": a.nbytes, "ms": ms,
                         "fidelity": t.fidelity(Train.from_dense(a)), "distance": float(np.linalg.norm(t.to_dense() - a)), "bound": r["error"]})
    return rows


def choices(n):
    engine, rows = MatrixEngine(), []
    for name, a in matrices(n).items():
        s = SparseMatrix.from_dense(a)
        m = NearManager(max_work=10_000_000)
        x = m.from_dense(a)
        t = Train.from_dense(a, tolerance=1e-13)

        def diagram():
            m._mul.clear()
            m._sum.clear()
            m.multiply(x, x)
        modes = {k: (lambda k=k: engine.multiply_adaptive(s, s, method=k)) for k in ("formula", "csr", "dense")} | {"diagram": diagram, "train": lambda: (t @ t).compress(tolerance=1e-13)}
        row = {"matrix": name}
        for k, f in modes.items():
            try:
                row[f"{k}_ms"], row[f"{k}_kb"] = timed(f), peak(f)
            except ResourceLimitExceeded:
                row[f"{k}_ms"] = "limit"
        row["chosen"] = engine.multiply_adaptive(s, s)[1]
        measured = {k: row[f"{k}_ms"] for k in ("formula", "csr", "dense") if isinstance(row[f"{k}_ms"], float)}
        row["fastest"] = min(measured, key=measured.get)
        row["loss"] = measured[row["chosen"]] / measured[row["fastest"]]
        rows.append(row)
    return rows


def span(pays):
    if pays is None:
        return "never"
    first, last = pays
    return f"{first:,} to {last:,}" if last is not None else f"from {first:,} on" if first else "always"


def break_even(n):
    rows, cases = [], {f"{k}, {n}": v for k, v in matrices(n).items()}
    if not QUICK:
        cases["Hadamard on every qubit, 10"] = matrices(10)["Hadamard on every qubit"]
    for name, a in cases.items():
        r = compare_forms(SparseMatrix.from_dense(a), repeats=2 if QUICK else 5)
        for f, x in r.rows.items():
            if "failed" in x:
                rows.append({"matrix": name, "form": f, "build_ms": "limit"})
                continue
            rows.append({"matrix": name, "form": f, "build_ms": 1000 * x["build_seconds"], "read_ms": 1000 * x["read_seconds"], "use_ms": 1000 * x["use_seconds"], "bytes": x["bytes"],
                         "peak_kb": x["build_peak_bytes"] / 1024, "cold": None if f == "dense" else span(r.break_even(f)), "warm": None if f == "dense" else span(r.break_even(f, warm=True)),
                         "best": ", ".join(w for w, k in (("1 use", dict(uses=1)), ("10,000 uses", dict(uses=10_000)), ("10,000 uses, stored", dict(uses=10_000, warm=True))) if r.choose(**k)["form"] == f)})
    return rows


def reach():
    """What each representation manages for a workload and a width, with limits that keep every single run short."""
    widths = (8, 40) if QUICK else (12, 16, 60, 500)
    work = {"GHZ": ghz_circuit, "Fourier transform of one basis state": fourier, "entangled pairs across the middle": pairs, "local layers, depth 6": lambda n: layers(n, 6), "random Clifford gates": clifford}
    rows = []
    for name, make in work.items():
        for n in widths:
            if name.startswith("Fourier") and n > 60:
                continue  # 125,000 gates take minutes
            c = make(n)
            row = {"workload": name, "width": n, "gates": len(c)}

            def attempt(f):
                start = time.perf_counter()
                try:
                    return f() + f", {number(1000 * (time.perf_counter() - start))} ms"
                except FeatureNotAvailableError:
                    return "not a Clifford circuit"
                except (ResourceLimitExceeded, MemoryError):
                    return "beyond the limit"

            def vector():
                if n > 16:
                    raise ResourceLimitExceeded("more than 2^16 amplitudes")
                return f"exact, {number(int(np.count_nonzero(np.abs(c.statevector()) > 1e-12)))} amplitudes"
            row["vector"] = attempt(vector)
            row["diagram"] = attempt(lambda: f"exact, {number(circuit_diagram(c, reorder=False, max_nodes=2_000, max_work=50_000).node_count)} nodes")
            row["train"] = attempt(lambda: f"exact, bond {number(Train.from_circuit(c, max_bond=64, tolerance=1e-10, exact=True).report()['max_bond'])}")
            row["tableau"] = attempt(lambda: f"exact, {number(len(StabilizerState.from_circuit(c).to_bytes()))} bytes")
            rows.append(row)
    return rows


def tableaus():
    rows = []
    for n in (10, 100) if QUICK else (10, 100, 500, 1000):
        c = clifford(n)
        start = time.perf_counter()
        s = StabilizerState.from_circuit(c)
        built = 1000 * (time.perf_counter() - start)
        data = s.to_bytes()
        rows.append({"qubits": n, "gates": len(c), "build_ms": built, "bytes": len(data), "dense": f"2^{n + 4}", "expect_ms": timed(lambda: s.expectation({0: "Z", n - 1: "X"})), "sample_ms": timed(lambda: s.sample(1000, seed=1))})
    return rows


def sampling():
    rows, noise = [], PauliNoise(0.002, 0.01, 0.01)
    shots = 20_000 if QUICK else 200_000
    small = repetition(3, 1)
    exact = exact_noisy(small, noise.to_model(small), max_branches=4096, max_work=10**9)["probabilities"]
    counts = frame_sample(small, shots, noise=noise, seed=5).counts()
    distance = sum(abs(exact.get(k, 0) - counts.get(k, 0) / shots) for k in {*exact, *counts}) / 2
    expected = sum(math.sqrt(2 * p * (1 - p) / math.pi / shots) for p in exact.values() if 0 < p < 1) / 2
    for distance_, rounds in ((3, 3), (9, 9)) if QUICK else ((3, 3), (9, 9), (25, 25)):
        c = repetition(distance_, rounds)
        ours = frame_sample(c, shots, noise=noise, seed=1)
        row = {"circuit": f"distance {distance_}, {rounds} rounds", "qubits": c.n_qubits, "bits": c.n_clbits, "ms": timed(lambda: frame_sample(c, shots, noise=noise, seed=1), most=5), "kb": peak(lambda: frame_sample(c, shots, noise=noise, seed=1)),
               "rate": float(ours.bits().mean())}
        if stim is not None:
            other = stim.Circuit(stim_text(c, noise=noise))
            sampler = other.compile_sampler(seed=1)
            row |= {"stim_ms": timed(lambda: sampler.sample_bit_packed(shots), most=5), "stim_rate": float(sampler.sample(shots).mean())}
            each = np.abs(ours.bits().mean(0) - sampler.sample(shots).mean(0))
            row["largest"] = float((each / np.sqrt(2 * np.maximum(ours.bits().mean(0) * (1 - ours.bits().mean(0)), 1e-9) / shots)).max())
        rows.append(row)
    return rows, {"shots": shots, "distance": distance, "expected": expected}


# ------------------------------------------------------------------------- report
def main() -> int:
    global QUICK
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--json", type=Path)
    a.add_argument("--quick", action="store_true")
    o = a.parse_args()
    QUICK = o.quick
    start = time.perf_counter()
    n, m = (4, 5) if QUICK else (6, 8)
    data = {}
    for name, f in (("products", lambda: products(n)), ("orders", orders), ("trains", trains), ("choices", lambda: choices(n)), ("break_even", lambda: break_even(m)),
                    ("reach", reach), ("tableaus", tableaus), ("sampling", sampling)):
        t = time.perf_counter()
        data[name] = f()
        print(f"{name}: {time.perf_counter() - t:.1f} s", flush=True)
    data["sampling"], check = data["sampling"]
    data["sampling_check"] = check
    have = f"MQT DDSIM {'is included' if mqt_dd is not None else 'was not installed'}, Stim {'is included' if stim is not None else 'was not installed'}"
    small = [r for r in data["break_even"] if r["form"] in {"diagram", "train"} and r.get("cold", "never").startswith(("from", "always"))]
    kept = [r for r in data["break_even"] if r["form"] in {"diagram", "train"} and r.get("warm", "never").startswith(("from", "always"))]
    text = f"""# Compressed states and matrices: measured results

Written by `tools/structure_report.py` with Sansqrit {sansqrit.__version__}, NumPy {np.__version__}, SciPy {scipy.__version__}, Python {platform.python_version()} on {platform.system()}, one thread. {have}.

Times are medians on one computer and only comparable within a table. "Peak" is what Python and NumPy allocate; the memory of MQT DDSIM and Stim, which are written in C++, is not visible to it. "Limit" means that a set limit stopped the calculation. Nothing here is a claim about other computers or other problems.

## Products of matrices on {n} qubits

A matrix times its conjugate transpose. A decision diagram is small when the matrix repeats itself. For random entries it takes more memory than the plain matrix. The diagrams of MQT DDSIM, written in C++, are much faster than ours, written in Python.

{table(data["products"], [("matrix", "matrix"), ("entries", "entries"), ("nodes", "nodes"), ("mqt_nodes", "nodes, MQT"), ("dense_ms", "dense, ms"), ("csr_ms", "CSR, ms"), ("diagram_ms", "diagram, ms"), ("mqt_ms", "MQT, ms"), ("dense_kb", "dense, peak kB"), ("csr_kb", "CSR, peak kB"), ("diagram_kb", "diagram, peak kB"), ("error", "largest error"), ("mqt_error", "largest error, MQT")])}

## The order of the qubits in a diagram

"Fixed" keeps the order of the circuit. "Live" reorders the levels while the circuit runs (`circuit_diagram`). The nodes are those of the final state. Reordering pays only when the order matters; otherwise it costs time.

{table(data["orders"], [("circuit", "circuit, qubits"), ("fixed_nodes", "fixed, nodes"), ("live_nodes", "live, nodes"), ("ddsim_nodes", "DDSIM, nodes"), ("fixed_peak", "fixed, most nodes"), ("live_peak", "live, most nodes"), ("fixed_ms", "fixed, ms"), ("live_ms", "live, ms"), ("reordering_ms", "of which reordering, ms"), ("ddsim_ms", "DDSIM, ms"), ("fixed_kb", "fixed, peak kB"), ("live_kb", "live, peak kB"), ("live_error", "largest error, live")])}

## Tensor trains

"Bound" is what the train itself reports as the largest possible distance to the exact object; "distance" is the measured one. The bound does not count rounding errors, so a distance of about 1e-13 can stand next to a bound of 0.

{table(data["trains"], [("object", "object"), ("limit", "largest bond allowed"), ("tensors", "tensors"), ("bond", "bond"), ("bytes", "bytes"), ("dense_bytes", "bytes, dense"), ("ms", "ms"), ("fidelity", "fidelity"), ("distance", "distance"), ("bound", "bound")])}

## Which way of multiplying?

Every way that can multiply the matrix with itself, and what `multiply_adaptive` chooses among the first three without measuring. "Loss" is the time of its choice divided by that of the fastest of the three.

{table(data["choices"], [("matrix", "matrix"), ("formula_ms", "formula, ms"), ("csr_ms", "CSR, ms"), ("dense_ms", "dense, ms"), ("diagram_ms", "diagram, ms"), ("train_ms", "train, ms"), ("formula_kb", "formula, peak kB"), ("csr_kb", "CSR, peak kB"), ("dense_kb", "dense, peak kB"), ("diagram_kb", "diagram, peak kB"), ("train_kb", "train, peak kB"), ("chosen", "chosen"), ("fastest", "fastest"), ("loss", "loss")])}

## When does a compressed form pay?

A use is one product with a full vector. "Pays" says for how many uses the form takes less time in total than the dense matrix: first when both must be built (cold), then when both are read from storage (warm). A form that is quick to read but slow to use pays for a few uses only. In this run {len(small)} of {len([r for r in data["break_even"] if r["form"] in {"diagram", "train"}])} diagrams and trains pay for any large number of uses when built anew, and {len(kept)} when read from storage. `compare_forms` measures the same for your matrix.

{table(data["break_even"], [("matrix", "matrix, qubits"), ("form", "form"), ("build_ms", "build, ms"), ("read_ms", "read, ms"), ("use_ms", "use, ms"), ("bytes", "bytes"), ("peak_kb", "peak while building, kB"), ("cold", "pays, cold"), ("warm", "pays, warm"), ("best", "best for")])}

## How far does each representation reach?

Limits: 2^16 amplitudes for the full vector; 2,000 nodes and 50,000 steps per product for a diagram in the order of the circuit; bond 64 for a train, without cutting; any width for a tableau, but Clifford gates only. A large width is possible only for circuits with structure.

{table(data["reach"], [("workload", "workload"), ("width", "qubits"), ("gates", "gates"), ("vector", "full vector"), ("diagram", "decision diagram"), ("train", "tensor train"), ("tableau", "tableau")])}

## Clifford circuits

Stored tableaus, the expectation of a product of two Pauli operators, and 1000 samples of all qubits:

{table(data["tableaus"], [("qubits", "qubits"), ("gates", "gates"), ("build_ms", "build, ms"), ("bytes", "stored bytes"), ("dense", "bytes of the full vector"), ("expect_ms", "expectation, ms"), ("sample_ms", "1000 samples, ms")])}

Repetition code with noise, {number(check["shots"])} shots (`frame_sample`). For the smallest code (distance 3, one round) the distance to the exact distribution is {number(check["distance"])}; chance alone gives about {number(check["expected"])}. "Largest difference" compares every measured bit with Stim in standard deviations. Chance alone gives about 3.3 for the largest of 625 bits.

{table(data["sampling"], [("circuit", "code"), ("qubits", "qubits"), ("bits", "bits"), ("ms", "ms"), ("stim_ms", "Stim, ms"), ("kb", "peak kB"), ("rate", "share of ones"), ("stim_rate", "share of ones, Stim"), ("largest", "largest difference")])}
"""
    o.out.write_text(text, encoding="utf-8", newline="\n")
    if o.json:
        o.json.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {o.out} after {time.perf_counter() - start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
