"""Measure the learning modules next to classical methods and write the results, also where the classical method is better.

python tools/learning_report.py --out docs/LEARNING_RESULTS.md [--json rows.json] [--quick]

Run it on an idle computer. Times are measured first and alone; the comparisons then use three processes. With scikit-learn installed
two real data sets are included. No cloud, GPU or quantum computer is used.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import scipy

import sansqrit
from sansqrit import autodiff_a28 as ad
from sansqrit import learned_a28 as ln
from sansqrit import study_a28 as st
from sansqrit import train_a28 as tr
from sansqrit.families_a28 import graph_study, image_study, sequence_study, tensor_study
from sansqrit.generative_a24 import BoltzmannMachine, Task
from sansqrit.kernels_a28 import FidelityKernel, KernelBlocks, LandmarkKernel, ProjectedKernel, RepairedKernel, TrainedKernel, feature_map, landmark_study
from sansqrit.learn_a24 import convolutional, graph_network, recurrent, reuploading
from sansqrit.modelops_a28 import reduction_study, resource_audit
from sansqrit.quantum import CircuitIR, Parameter

QUICK = False
seeds = lambda n=5: tuple(range(2 if QUICK else n))
steps = lambda n: 15 if QUICK else n


def ms(f, repeats=15):
    """Median time in milliseconds; the first call is not counted."""
    f()
    out = []
    for _ in range(3 if QUICK else repeats):
        t = time.perf_counter()
        f()
        out.append(1000 * (time.perf_counter() - t))
    return statistics.median(out)


def pair(f, g, repeats=41):
    """Median times of two functions that take turns, so a slow moment of the computer hits both."""
    f(), g()
    out = ([], [])
    for k in range(5 if QUICK else repeats):
        for i in ((0, 1) if k % 2 else (1, 0)):
            t = time.perf_counter()
            (f, g)[i]()
            out[i].append(1000 * (time.perf_counter() - t))
    return statistics.median(out[0]), statistics.median(out[1])


def row(*cells):
    return [f"{c:.3g}" if isinstance(c, float) else str(c) for c in cells]


# ------------------------------------------------------------------ times (alone)
def swept(n, layers):
    a, b, c = Parameter("a"), Parameter("b"), CircuitIR(n)
    for _ in range(layers):
        for q in range(n):
            c.ry(a, q).rz(2 * b, q)
        for q in range(n - 1):
            c.rzz(a + b, q, q + 1)
    return c, a, b


def sweeps():
    rows = []
    v = np.random.default_rng(0).normal(size=(50, 2))
    for n, layers in ((3, 2), (6, 2), (8, 3)):
        c, a, b = swept(n, layers)
        z = np.array([1.0 - 2 * (k & 1) for k in range(1 << n)])
        fresh = lambda p: float(np.abs(np.asarray(c.bind({a: float(p[0]), b: float(p[1])}).statevector())) ** 2 @ z)

        def cold():
            ln.ParameterSweep._plans.clear()
            return ln.ParameterSweep(c, (0,))
        cold_ms, warm_ms = ms(cold), ms(lambda: ln.ParameterSweep(c, (0,)))
        s = ln.ParameterSweep(c, (0,))
        together, one_by_one = ms(lambda: s.values(v)), ms(lambda: [fresh(p) for p in v], 5)
        slope = ms(lambda: s.gradients(v))
        h = 1e-6
        want = np.array([[(fresh(p + h * e) - fresh(p - h * e)) / (2 * h) for e in np.eye(2)] for p in v[:5]])
        e = s.evaluations()
        rows.append(row(n, len(c.instructions), cold_ms, warm_ms, together / 50, one_by_one / 50, slope / 50, e["shifted circuits"], e["central differences"], f"{max(abs(s.values(v) - [fresh(p) for p in v]).max(), 0):.0e}", f"{abs(s.gradients(v)[1][:5] - want).max():.0e}"))
    return {"title": "One circuit, 50 parameter settings (MR-020, MR-021, GL-041)", "head": ["qubits", "gates", "prepare, cold ms", "prepare, warm ms", "value, ms per setting", "new circuit each time, ms", "value and all derivatives, ms", "shifted circuits", "circuits for differences", "largest error, values", "against differences"], "rows": rows,
            "text": "Two parameters are shared by all gates. 'New circuit each time' binds a fresh circuit and simulates it. The last column is limited by the finite differences themselves."}


def controls():
    rows, r = [], np.random.default_rng(0)
    for name, repeat in (("the same structure 40 times", True), ("40 random structures (negative control)", False)):
        ln.ParameterSweep._plans.clear()
        circuits = []
        for k in range(40):
            g, t, c = np.random.default_rng(0 if repeat else k + 1), Parameter("t"), CircuitIR(6)
            for _ in range(40):
                q = g.choice(6, 2, replace=False).tolist()
                c.ry(t, q[0]) if g.random() < 0.4 else c.cx(*q)
            circuits.append(c)
        used, start = 0, time.perf_counter()
        for c in circuits:
            used += ln.ParameterSweep(c, (0,)).reused
        rows.append(row(name, used, 1000 * (time.perf_counter() - start) / 40))
    x = r.normal(size=(160, 4))
    k = FidelityKernel(feature_map(4))
    blocks = KernelBlocks(k)
    t = time.perf_counter(); first = blocks(x[:128]); cold = time.perf_counter() - t
    t = time.perf_counter(); blocks(x[:128]); warm = time.perf_counter() - t
    t = time.perf_counter(); grown = blocks(x); more = time.perf_counter() - t
    t = time.perf_counter(); full = k(x); plain = time.perf_counter() - t
    rows += [row("kernel of 128 rows, first time", 0, 1000 * cold), row("kernel of 128 rows, again", "all blocks", 1000 * warm), row("32 rows added", "all old blocks", 1000 * more), row("kernel of 160 rows without blocks", "-", 1000 * plain)]
    assert np.abs(grown - full).max() < 1e-12 and np.abs(first - full[:128, :128]).max() < 1e-12
    return {"title": "What is reused, and what is not (GL-042, GL-046)", "head": ["work", "reused", "ms"], "rows": rows, "text": "Random structures never repeat, so nothing is reused. For kernels calculated exactly on this computer the blocks can be slower than starting again; they pay off when each entry is measured with shots. All results are equal to the direct ones."}


def compiled():
    rows = []
    for m in (reuploading(4, qubits=4, layers=3), convolutional(8), recurrent(6), graph_network(5)):
        c = ln.compile_model(m)
        r = c.report()
        x, w = np.random.default_rng(0).normal(size=(32, m.n_features)), np.random.default_rng(1).normal(size=m.n_weights)
        d = np.tile(m._z, (32, 1))
        before, after = pair(lambda: m.gradient(x, w, d), lambda: c.gradient(x, w, d))
        rows.append(row(m.name, f"{r['before']['gates']} to {r['after']['gates']}", f"{r['before']['shifted_circuits']} to {r['after']['shifted_circuits']}", 1000 * r["compile_seconds"], before, after, f"{np.abs(c.gradient(x, w, d) - m.gradient(x, w, d)).max():.0e}"))
    return {"title": "Shorter circuits with the same derivatives (QML-029)", "head": ["model", "gates", "shifted circuits", "compile, ms", "derivative before, ms", "after, ms", "largest difference"], "rows": rows, "text": "Derivatives for 32 rows; both models were timed in turns. The saving matters most on hardware, where each shifted circuit is a run."}


def simulators():
    def circuit(kind, n, gates, seed):
        r, c = np.random.default_rng(seed), CircuitIR(n)
        for _ in range(gates):
            a, b = r.choice(n, 2, replace=False).tolist()
            k = r.integers(4)
            if kind == "clifford":
                (c.h(a), c.s(a), c.cx(a, b), c.cz(a, b))[k]
            elif kind == "sparse":
                c.x(a) if k == 0 else c.t(a) if k == 1 else c.cx(a, b) if k == 2 else c.cp(0.3, a, b)
            else:
                c.ry(float(r.normal()), a) if k < 2 else c.rz(0.4, a) if k == 2 else c.cx(a, b)
        if kind == "sparse":
            for q in range(3):
                c.h(q)
        return c
    r, kinds = np.random.default_rng(1), ("clifford", "sparse", "dense")
    make = lambda count, seed: [circuit(kinds[k % 3], int(r.integers(4, 15)), int(r.integers(10, 90)), seed + k) for k in range(count)]
    s = ln.SimulatorChooser(max_bytes=1 << 28)
    fit = s.learn(make(30 if QUICK else 75, 0), repeats=2, steps=steps(300))
    e = s.evaluate(make(9 if QUICK else 36, 10_000), repeats=2)
    rows = [row("learned", e["seconds"]["learned"], f"{e['learned_picked_best']:.0%}"), row("usual rule", e["seconds"]["rule"], f"{e['rule_picked_best']:.0%}"), row("best possible", e["seconds"]["best"], "100%")]
    t = e["seconds"]
    verdict = "faster than" if t["learned"] < 0.95 * t["rule"] else "slower than" if t["learned"] > 1.05 * t["rule"] else "about as fast as"
    return {"title": "Which simulator: learned choice on new circuits (GL-060, QML-028)", "head": ["choice", "seconds for all circuits", "within 10% of the best"], "rows": rows,
            "text": f"The learned choice was {verdict} the usual rule. Trained on {sum(v['runs'] for v in fit.values())} runs, tested on {len(e['rows'])} new circuits of 4 to 14 qubits. The predicted time is wrong by a factor of {e['median_error_factor']:.2g} in the median. Memory is not predicted but calculated, and routes above the limit are never offered. The model belongs to the computer it was trained on."}


def orders():
    train = [ln.random_network(int(6 + k % 4), seed=k) for k in range(12 if QUICK else 60)]
    learner = ln.OrderLearner()
    learner.learn(train, steps=steps(300))
    rows = []
    for n in (8, 10, 12):
        q = {"greedy": [], "learned alone": [], "cheaper of both": []}
        for k in range(8 if QUICK else 40):
            net = ln.random_network(n, seed=10_000 + 100 * n + k)
            best = net.best()[1]
            for name, o in (("greedy", ln.greedy_order(net)), ("learned alone", learner.raw_order(net)), ("cheaper of both", learner.order(net))):
                q[name].append(net.cost(o)["multiplications"] / best)
        rows.append(row(n, *(float(np.exp(np.mean(np.log(v)))) for v in q.values()), *(float(max(v)) for v in q.values())))
    return {"title": "Order of tensor contractions on new networks (GL-061)", "head": ["tensors", "greedy", "learned alone", "cheaper of both", "greedy, worst", "learned, worst", "cheaper of both, worst"], "rows": rows, "text": "Multiplications divided by those of the best order (1 is perfect; geometric mean). Trained on the best orders of networks with 6 to 9 tensors. The costs are formulas, so the package compares both orders before it starts and takes the cheaper one."}


def caches():
    def trace(n, seed, loops):
        r, out = np.random.default_rng(seed), []
        for k in range(n):
            if loops:
                out.append((f"loop {k % 14}", 100, 0.02) if k % 3 else (f"hot {k // 3 % 4}", 100, 0.05))
            elif r.random() < 0.5:
                j = int(r.zipf(1.6)) % 40
                out.append((f"hot {j}", 60 + 20 * (j % 5), 0.01 * (1 + j % 7)))
            else:
                out.append((f"once {seed} {k}", 100, 0.02))
        return out
    rows = []
    for name, loops in (("half of the requests never return", False), ("a loop longer than the cache", True)):
        k = ln.KeepLearner.tuned(trace(2500, 1, loops), 1000, steps=steps(300))
        new = trace(2500, 2, loops)
        rows.append(row(name, *(f"{ln.replay(new, 1000, p)['share_saved']:.1%}" for p in ("lru", "dual", k.value, "best"))))
    return {"title": "What a cache keeps, on new request lists (GL-062)", "head": ["requests", "keep the latest (LRU)", "seconds per byte (greedy dual)", "learned", "with knowledge of the future"], "rows": rows, "text": "Share of the building time that was saved, with room for about 10 entries. The request lists are made by formula. The last column is a yardstick and exact only for entries of equal size and cost."}


# ------------------------------------------------------------------ agreement of derivatives
def agreement():
    rows = []
    for m in (reuploading(2), convolutional(4), recurrent(3), graph_network(3)):
        r = np.random.default_rng(0)
        x, w = r.normal(size=(4, m.n_features)), r.normal(size=m.n_weights)
        exact = np.array([m.gradient(x[k:k + 1], w, m._z[None]) for k in range(4)])
        shift, circuits = ad.shift_rule(m, x, w)
        h = 1e-6
        numeric = np.array([(m.predict(x, w + h * e) - m.predict(x, w - h * e)) / (2 * h) for e in np.eye(m.n_weights)]).T
        noisy = tr.NoisyModel(m, tr.Noise("test", 0.01, 0.03))
        g = noisy.gradient(x, w, np.ones(4))
        n = np.array([(noisy.predict(x, w + h * e) - noisy.predict(x, w - h * e)).sum() / (2 * h) for e in np.eye(m.n_weights)])
        rows.append(row(m.name, m.n_weights, circuits // 4, f"{np.abs(shift - exact).max():.0e}", f"{np.abs(numeric - exact).max():.0e}", f"{np.abs(g - n).max():.0e}"))
    return {"title": "Agreement of derivatives (GL-052, GL-053, GL-054)", "head": ["model", "weights", "shifted circuits per row", "reverse pass against shift rule", "reverse pass against differences", "with noise, against differences"], "rows": rows, "text": "Largest difference over 4 rows and all weights. Differences with a step of 1e-6 are themselves only right to about 1e-9. PyTorch and JAX are compared in the tests."}


# ------------------------------------------------------------------ held-out comparisons
def methods(features, task):
    n = steps(80)
    q = min(max(features, 2), 4)
    fits = lambda net: [(f"{net.name}, rate {r}", net.fit(task=task, steps=n, rate=r)) for r in (0.05, 0.1)]
    ridge = lambda k: [(f"ridge {r}", st.kernel_ridge(k(), r)) for r in (1e-2, 1e-1)]
    fm = feature_map(features)
    out = {"circuit (VQC or VQR)": fits(st.circuit_net(reuploading(features, qubits=q, layers=2))), "hybrid network": fits(st.hybrid_net(features, reuploading(2, layers=1))), "fidelity kernel": ridge(lambda: FidelityKernel(fm)), "projected kernel": ridge(lambda: ProjectedKernel(fm)),
           "trained kernel": ridge(lambda: TrainedKernel(fm, steps=steps(25), max_rows=60)), "kernel from 200 shots, repaired": ridge(lambda: RepairedKernel(FidelityKernel(fm, shots=200))), "kernel with 20 landmarks": ridge(lambda: LandmarkKernel(FidelityKernel(fm), 20))}
    far = lambda width: lambda a, b: np.exp(-np.abs(a[:, None] - b[None]).sum(2) / width)
    chain = lambda bond: st.tensor_net(features, bond=bond)
    big = st.mlp(features, 16)
    classical = {**st.classical_families(features, task, trials=2, steps=n), "nearest neighbours": [(f"{k} neighbours", st.nearest(k)) for k in (3, 9)], "Laplace kernel": [(f"width {w}", st.kernel_ridge(far(w), 1e-2)) for w in (1.0, 3.0)],
                 "tensor network (classical)": [(chain(b).name, chain(b).fit(task=task, steps=n, rate=0.05)) for b in (2, 3)], "larger network": fits(big)}
    return out, classical


def compared(name, load, task):
    x, y = load()
    circuits, classical = methods(x.shape[1], task)
    assert len(circuits) == len(classical)  # the same number of tries on both sides
    r = st.compare({**circuits, **classical}, x, y, task=task, seeds=seeds())
    best = max if r["metric"] == "auc" else min
    seen = {k: float(np.mean([best(t["validation"] for t in q["trials"]) for q in r["runs"] if q["family"] == k])) for k in r["table"]}
    first, other = (best(side, key=seen.get) for side in (circuits, classical))  # chosen without the test rows
    extra = ["accuracy", "f1", "calibration_error"] if task == "classification" else ["r2"]
    extra = [e for e in extra if e in r["table"][first]]
    return {"title": f"Held-out comparison: {name}", "head": ["method", r["metric"], "spread over seeds", *extra], "rows": [row(k, float(v[r["metric"]]), float(r["spread"][k]), *(float(v[e]) for e in extra)) for k, v in r["table"].items()],
            "text": f"{len(x)} rows, {x.shape[1]} features, {len(r['seeds'])} splits, two settings per method chosen on validation rows. Best on validation rows with a circuit: {first}; without: {other}.", "winner": [name, first, r["table"][first][r["metric"]], other, r["table"][other][r["metric"]], r["metric"], max(r["spread"][first], r["spread"][other])]}


def real(name):
    from sklearn import datasets
    d = getattr(datasets, f"load_{name}")()
    x, y = d.data, d.target
    if name == "breast_cancer":
        pick = np.random.default_rng(0).permutation(len(x))[:160]
        x = (x[pick] - x[pick].mean(0)) / x[pick].std(0)
        return x[:, [0, 1, 4, 7]], y[pick].astype(float)
    pick = np.random.default_rng(0).permutation(len(x))[:160]
    return x[pick][:, [2, 3, 8, 6]], (y[pick] - y.mean()) / y.std()


# ------------------------------------------------------------------ studies
def table_of(r):
    return [row(k, float(v[r["metric"]]), float(r["spread"][k]), r.get("parameters", {}).get(k, "-")) for k, v in r["table"].items()]


def studies(kind):
    s3 = seeds(3)
    head = lambda r: ["method", r["metric"], "spread over seeds", "trained numbers"]
    if kind == "image":
        r = image_study(*st.dataset("bars", 80), steps=steps(60), seeds=s3)
        t = r["trainability"]
        return {"title": "Convolutional networks (QML-014)", "head": head(r), "rows": table_of(r), "text": f"{r['verdict']}. Per added qubit the variance of the derivative changes by a factor of {2 ** t['convolutional']['halving']:.2f} for the convolutional circuit and {2 ** t['layers on all qubits, as deep as wide']['halving']:.2f} for layers on all qubits, up to 8 qubits."}
    if kind == "sequence":
        r = sequence_study(*st.dataset("waves", 120), steps=steps(60), seeds=s3)
        return {"title": "Forecasts, tested forward in time (QML-015)", "head": head(r), "rows": table_of(r), "text": f"{r['verdict']}. Repeating the last value gives {r['last_value_rmse']:.3g}. Every test part is later than everything used for training and choice."}
    if kind == "graph":
        r = graph_study(*st.dataset("graphs", 100), 5, steps=steps(60), seeds=s3)
        return {"title": "Graphs with 5 nodes: is there a triangle? (QML-016)", "head": head(r), "rows": table_of(r), "text": r["verdict"] + "."}
    if kind == "tensor":
        r = tensor_study(*st.dataset("rings", 100), steps=steps(60), seeds=s3)
        return {"title": "Tensor networks (GL-058, QML-045)", "head": ["method", r["metric"], "spread over seeds"], "rows": [q[:3] for q in table_of(r)], "text": f"{r['verdict']}. Trained numbers: " + ", ".join(f"{k} {v}" for k, v in r["parameters"].items()) + ". Calculation: " + r["calculation"] + "."}
    if kind == "layerwise":
        x, y = st.dataset("curve", 60)
        r = tr.layerwise_study(x, np.clip(y, -1, 1), qubits=4, layers=3, steps=steps(80), seeds=s3)
        v = {k: float(np.mean([q["gradient_variance_at_start"] for q in r["runs"] if q["start"] == k])) for k in r["mean_loss"]}
        return {"title": "Starting points and growing layers (QML-024)", "head": ["method", "final loss", "variance of the derivative at the start"], "rows": [row(k, v2, v[k]) for k, v2 in r["mean_loss"].items()] + [row(k, float(v2), "-") for k, v2 in r["classical"].items()], "text": f"Every circuit had {r['budget_circuits_per_row']:,} circuit runs per row; {r['weights']} weights."}
    if kind == "ensemble":
        r = tr.ensemble_study(lambda k: st.circuit_net(reuploading(2, layers=1)), *st.dataset("moons", 100, noise=0.25), members=4, steps=steps(80), seeds=seeds())
        return {"title": "Ensembles with equal total work (QML-017)", "head": ["method", "auc", "spread over seeds", "training steps in total"], "rows": [q[:3] + [str(r["steps_in_total"][q[0]])] for q in table_of(r)], "text": r["verdict"] + "."}
    if kind == "noise":
        x, y = st.dataset("moons", 60)
        r = tr.noise_aware_study(reuploading(2, layers=2), x, 2 * y - 1, tr.Noise("invented rates, 2026-12-23", 0.01, 0.05, 0.03), steps=steps(60), seeds=s3)
        f = lambda v: f"{v['mean']:.3f} ± {v['standard_error']:.3f}"
        keys = list(r["table"]["ideal"])
        return {"title": "Training with noise in the loss (QML-026)", "head": ["trained", *keys], "rows": [[k, *(f(v[c]) for c in keys)] for k, v in r["table"].items()], "text": f"Calibration: {r['calibration']}; error rates {r['noise']}. Held-out rows, mean and standard error over seeds."}
    if kind == "transfer":
        r0 = np.random.default_rng(0)
        x = r0.normal(size=(400, 6))
        y = (x[:, 0] * 2 + x[:, 1] - x[:, 2] > 0).astype(float)
        r = tr.transfer_study((x[:360], y[:360]), (x[360:], y[360:]), steps=steps(80), seeds=seeds())
        return {"title": "Transfer from 360 rows to 40 (QML-040)", "head": ["method", "auc", "spread over seeds"], "rows": [q[:3] for q in table_of(r)], "text": f"{r['verdict']}. Trained numbers of the heads: {r['trained_numbers']}."}
    if kind == "embedding":
        r = tr.embedding_study(*st.dataset("rings", 100), seeds=seeds())
        return {"title": "Search for an embedding (QML-011, GL-044, GL-045)", "head": ["method", "auc", "spread over seeds"], "rows": [q[:3] for q in table_of(r)], "text": "Chosen on validation rows: " + ", ".join(sorted(set(r["chosen"]))) + ". Cost of loading one row: " + "; ".join(f"{k}: {v['qubits']} qubits, {v['two_qubit_gates']} two-qubit gates" for k, v in r["costs"].items()) + "."}
    if kind == "novelty":
        r0 = np.random.default_rng(0)
        a = r0.uniform(0, 2 * math.pi, 160)
        r = tr.novelty_study(np.column_stack([np.cos(a), np.sin(a)]) + 0.1 * r0.normal(size=(160, 2)), 0.3 * r0.normal(size=(20, 2)), seeds=seeds())
        return {"title": "Unusual rows (QML-037)", "head": ["method", "average precision", f"false reports at {r['recall']:.0%} recall"], "rows": [row(k, v["average_precision"], v["false_reports"]) for k, v in r["table"].items()], "text": f"Normal rows on a ring, strange ones inside. Guessing gives {r['chance_level']:.2f}."}
    if kind == "clusters":
        r0 = np.random.default_rng(1)
        truth = np.repeat([0, 1, 2], 30)
        r = tr.cluster_study(np.array([[0, 0], [2, 0], [0, 2]])[truth] + 0.5 * r0.normal(size=(90, 2)), 3, truth=truth, seeds=seeds())
        keys = [k for k, v in next(iter(r["table"].values())).items() if isinstance(v, float) and k != "seconds"]
        return {"title": "Groups without labels (QML-038)", "head": ["method", *(k.replace("_", " ") for k in keys), "kernel entries"], "rows": [row(k, *(float(v[c]) for c in keys), v["kernel_entries"]) for k, v in r["table"].items()], "text": "Stability is the agreement between seeds that each leave out a tenth of the rows."}
    if kind == "neural":
        rows = []
        for n, f in ((4, 0.5), (6, 1.0), (8, 1.0)):
            r = tr.neural_energy(n, f, steps=steps(300))
            rows.append(row(n, f, f"{r['exact']:.5f}", f"{r['energy']:.5f}", f"{r['sampled_energy']:.4f} ± {r['sampling_error']:.4f}", f"{r['circuit']['energy']:.5f}", f"{r['product_state']:.5f}", f"{r['gradient']():.0e}"))
        return {"title": "A network as wave function (GL-059)", "head": ["spins", "field", "exact energy", "network", "measured on new samples", "circuit of similar size", "best product state", "error of the derivative"], "rows": rows, "text": "Ising chain in a transverse field. The exact value is known here, so the error is visible."}
    if kind == "generators":
        p = np.zeros(8); p[[0, 7]] = 0.45, 0.35; p[[3, 4]] = 0.1
        r0, rows = np.random.default_rng(0), []
        a, b = r0.choice(8, 1000, p=p), r0.choice(8, 1000, p=p)
        for k in ("adversarial", "born", "boltzmann"):
            r = tr.generator_study(a, b, 3, kind=k, steps=steps(150), seeds=s3)
            rows += [row(k, m, v["distance"], v.get("distance_spread", math.nan), v["diversity"]) for m, v in r["table"].items()]
        m = BoltzmannMachine(4, quantum=False)
        w = np.r_[0.2, -0.1, 0, 0.3, np.array([1.5, -1, 0.5, 1.2, 0.3, -1.4])]
        d = np.abs(np.bincount(tr.tempered_samples(w, 4, 2000 if QUICK else 10000), minlength=16) / (2000 if QUICK else 10000) - m.probabilities(w)).sum() / 2
        return {"title": "Drawing bit strings (QML-042, QML-044, GL-068)", "head": ["training", "method", "distance to held-out data", "spread over seeds", "diversity, bits"], "rows": rows, "text": f"Experimental, without noise. Distance is the total variation distance, also for the training data itself. The tempered classical sampler was {d:.3f} away from a known distribution over 16 states."}
    if kind == "policies":
        move = np.zeros((4, 2, 4))
        for s in range(4):
            move[s, 0, max(s - 1, 0)] = 1; move[s, 1, min(s + 1, 3)] = 1
        reward = np.zeros((4, 2)); reward[3, 1], reward[0, 0] = 1, 0.15
        r = tr.policy_study(Task(move, reward, discount=0.9), steps=(5, 20, 60), episodes=20, length=15, seeds=seeds())
        return {"title": "Decisions (QML-039)", "head": ["method", *(f"value after {e} episodes" for e in r["episodes"]), "variance over seeds, last", "episodes to 90% of the way"], "rows": [row(k, *(float(q) for q in v["value"]), float(v["variance"][-1]), v["episodes_to_goal"] or "not reached") for k, v in r["table"].items()], "text": f"A walk over 4 places. Best possible value {r['best']:.3g}, random choice {r['random']:.3g}."}
    if kind == "compression":
        r0 = np.random.default_rng(0)
        base = np.linalg.qr(r0.normal(size=(8, 2)) + 1j * r0.normal(size=(8, 2)))[0]
        c = r0.normal(size=(60, 2)) + 1j * r0.normal(size=(60, 2))
        states = (c / np.linalg.norm(c, axis=1, keepdims=True)) @ base.T
        states = states + 0.05 * (r0.normal(size=states.shape) + 1j * r0.normal(size=states.shape))
        states /= np.linalg.norm(states, axis=1, keepdims=True)
        q = tr.compression_study(states, [1, 2], steps=steps(150), seeds=s3)
        return {"title": "Compressing states (QML-043)", "head": ["qubits kept of 3", "circuit, fidelity", "spread over seeds", "classical projection, fidelity", "circuit runs for training", "real numbers per state: projection"], "rows": [row(v["latent_qubits"], v["fidelity"], v["spread"], v["classical_projection"], f"{v['training_circuits']:,}", v["numbers_per_state"]["projection"]) for v in q], "text": "The projection is the best one possible for the training states but needs the full state as numbers; the circuit keeps qubits and needs no such readout."}
    if kind == "shots":
        x = np.linspace(-1, 1, 8)[:, None]
        m = reuploading(1, qubits=1, layers=1)
        y = m.predict(x, np.array([0.9, 0.4, -0.3, 0.8, 0.2]))
        rows = []
        for budget in ((100_000,) if QUICK else (100_000, 400_000, 1_600_000)):
            r = {k: [tr.shot_training(m, x, y, budget=budget, adaptive=k == "adaptive", seed=s)["loss"] for s in seeds()] for k in ("adaptive", "fixed")}
            f = st.linear(1e-3)(x, y, 0)
            rows.append(row(f"{budget:,}", *(float(np.median(r[k])) for k in r), float(np.mean((f(x) - y) ** 2))))
        return {"title": "Shots that grow with the noise of the derivative (GL-056)", "head": ["shots in total", "adaptive, median loss", "20 shots fixed, median loss", "linear regression"], "rows": rows, "text": "Loss calculated exactly after training; the target can be reached by the circuit, so 0 is possible."}
    if kind == "natural":
        x, y = st.dataset("curve", 80)
        r = tr.natural_study(reuploading(2, layers=2), x, np.clip(y, -1, 1), steps=steps(60), seeds=s3)
        return {"title": "Natural gradient (GL-057)", "head": ["method", "training error half way", "training error", "held-out error", "circuits per step and row"], "rows": [row(k, "-" if math.isnan(v["half_way"]) else v["half_way"], v["training"], v["test"], r["circuits_per_step"].get(k, "-")) for k, v in r["table"].items()], "text": "Mean squared errors. The natural gradient needs the metric of the states, which costs a device many more circuits per step."}
    if kind == "plateau":
        r = {"4 layers": tr.gradient_spread(lambda n: stack(n, 4), (2, 4, 6, 8), draws=100), "as deep as wide, all qubits read": tr.gradient_spread(lambda n: stack(n, 2 * n, everywhere=True), (2, 4, 6, 8), draws=100)}
        return {"title": "Vanishing derivatives (GL-055)", "head": ["circuit", *(f"{q['qubits']} qubits" for q in r["4 layers"]["rows"]), "factor per qubit", "classical network, factor"], "rows": [row(k, *(q["variance"] for q in v["rows"]), 2 ** v["halving"], 2 ** v["classical_halving"]) for k, v in r.items()], "text": "Variance of one derivative over 100 random starts. A factor near 0.5 or below means that training soon needs an exponential number of shots."}
    if kind == "landmarks":
        x, _ = st.dataset("moons", 160)
        q = landmark_study(FidelityKernel(feature_map(2)), x, (5, 10, 20, 40), seeds=s3)
        return {"title": "Fewer kernel entries (QML-033, GL-048)", "head": ["landmarks", "chosen by", "relative error", "best possible", "pairs", "pairs of the full kernel", "numbers stored", "stored in full"], "rows": [row(v["landmarks"], v["method"], v["error"], v["best_possible"], v["pairs"], v["full_pairs"], v["stored"], v["full_stored"]) for v in q], "text": "160 rows. Accuracy with 20 landmarks is in the held-out comparisons."}
    if kind == "reduction":
        r0 = np.random.default_rng(0)
        z = r0.normal(size=(160, 2))
        x = z @ r0.normal(size=(2, 6)) + 0.3 * r0.normal(size=(160, 6))
        y = (z[:, 0] * z[:, 1] > 0).astype(float)
        q = reduction_study(lambda n: [(f"rate {r}", st.circuit_net(reuploading(n, qubits=max(n, 2), layers=2)).fit(task="classification", steps=steps(60), rate=r)) for r in (0.05, 0.1)], x, y, (6, 4, 2), seeds=s3)
        a = resource_audit(reuploading(6, qubits=6, layers=2), train_rows=80, predict_rows=40, steps=60, shots=1000)
        b = resource_audit(reuploading(2, qubits=2, layers=2), train_rows=80, predict_rows=40, steps=60, shots=1000, raw_features=6)
        return {"title": "Fewer features, and what training would cost on a device (QML-005, QML-006, GL-066)", "head": ["features and qubits", "auc", "spread over seeds", "change"], "rows": [row(v["features"], float(v["value"]), float(v["spread"]), float(v["change"])) for v in q], "text": f"Training and predicting with 1,000 shots per circuit would take {a['shots']:.2g} shots with 6 qubits and {b['shots']:.2g} with 2. Logistic regression on the same rows takes about {a['classical_logistic_regression_for_comparison']:,} arithmetic operations."}
    raise ValueError(kind)


def stack(n, layers, everywhere=False):
    m = tr.stack(n, layers)
    from dataclasses import replace
    return replace(m, readout=tuple(range(n))) if everywhere else m


JOBS = [("agreement", ())] + [("compared", a) for a in ("moons", "rings", "linear", "curve")] + [("studies", k) for k in ("shots", "natural", "plateau", "landmarks", "embedding", "reduction", "layerwise", "ensemble", "noise", "transfer", "image", "sequence", "graph", "tensor", "novelty", "clusters", "neural", "generators", "policies", "compression")]


def job(item):
    global QUICK
    name, a, QUICK = item
    start = time.perf_counter()
    if name == "agreement":
        out = agreement()
    elif name == "studies":
        out = studies(a)
    elif a in ("breast_cancer", "diabetes"):
        out = compared({"breast_cancer": "breast cancer (real data, 160 rows, 4 features)", "diabetes": "diabetes (real data, 160 rows, 4 features)"}[a], lambda: real(a), "classification" if a == "breast_cancer" else "regression")
    else:
        out = compared(f"{a} (made by formula)", lambda: st.dataset(a, 160, noise=0.2), "regression" if a == "curve" else "classification")
    return {**out, "seconds": time.perf_counter() - start}


def main() -> None:
    global QUICK
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--json")
    p.add_argument("--quick", action="store_true", help="small sizes, only to see that everything runs")
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    QUICK = a.quick
    start = time.perf_counter()
    parts = [f() for f in (sweeps, controls, compiled, simulators, orders, caches)]
    jobs = list(JOBS)
    try:
        import sklearn
        jobs[5:5] = [("compared", "breast_cancer"), ("compared", "diabetes")]
    except ImportError:
        sklearn = None
    with ProcessPoolExecutor(a.jobs) as pool:
        parts += list(pool.map(job, [(*j, QUICK) for j in jobs]))
    wins = [q["winner"] for q in parts if "winner" in q]
    better = lambda w: (w[2] - w[4]) * (1 if w[5] == "auc" else -1)
    q = [w[0].split(" (")[0] for w in wins if better(w) > w[6]]
    c = [w[0].split(" (")[0] for w in wins if -better(w) > w[6]]
    lines = ["# Learning results", "", f"Sansqrit {sansqrit.__version__}, Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}" + (f", scikit-learn {sklearn.__version__}" if sklearn else "") + f"; {platform.system()} {platform.release()}, {os.cpu_count()} cores. Written by `tools/learning_report.py` in {time.perf_counter() - start:.0f} s.", "",
             "All circuits were simulated on this computer. No quantum computer, GPU or cloud was used, and nothing here is evidence of a quantum advantage. Times depend on what else the computer is doing: compare them within a table only.", "",
             "## Summary", "", "| data | with a circuit | held-out value | without | held-out value | measure |", "|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(row(w[0], w[1], float(w[2]), w[3], float(w[4]), w[5])) + " |" for w in wins]
    lines += ["", f"A difference larger than the spread over the splits was in favour of a circuit on {', '.join(q) or 'no data set'}, and in favour of a classical method on {', '.join(c) or 'no data set'}. The rest are ties. Both sides had seven methods with two settings each. The method shown is the one that was best on the validation rows; the test rows had no part in the choice.", ""]
    for part in parts:
        lines += [f"## {part['title']}", "", "| " + " | ".join(h.replace("_", " ") for h in part["head"]) + " |", "|" + "---|" * len(part["head"]), *("| " + " | ".join(r) + " |" for r in part["rows"]), "", part["text"][0].upper() + part["text"][1:], ""]
    Path(a.out).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    if a.json:
        Path(a.json).write_text(json.dumps(parts, indent=1, default=float), encoding="utf-8")
    print(f"{len(parts)} parts, {time.perf_counter() - start:.0f} s; slowest: " + ", ".join(f"{q['title'][:40]} {q['seconds']:.0f} s" for q in sorted((q for q in parts if "seconds" in q), key=lambda v: -v["seconds"])[:4]))


if __name__ == "__main__":
    main()
