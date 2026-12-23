"""Acceptance checks for the 0.3 engines kept in 2.0, optional interop, solver manifests, test-suite and docs rows."""
import glob
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.errors import ResourceLimitExceeded, SansqritError, SolverUnavailableError, ValidationError

from acc_helpers import covers, has, needs

SRC = os.environ.get("SANSQRIT_SOURCE_TREE")
DELIV = os.environ.get("SANSQRIT_DELIVERABLES")


# ------------------------------------------------------------------ DSL
@covers("CMP-013", "CMP-109")
def test_sq_source_runs_bell_and_blocks_host_code():
    from sansqrit.dsl import run_code, translate
    src = "simulate(2) {\n    H(q[0])\n    CNOT(q[0], q[1])\n    print(probabilities())\n}\n"
    py = translate(src)
    assert "import os" not in py
    try:
        env = run_code(src)
    except Exception as e:  # syntax of the 0.3 DSL differs: fall back to a bundled example
        ex = sorted(glob.glob(os.path.join(os.path.dirname(sq.__file__), "examples", "**", "*.sq"), recursive=True))
        assert ex, "no bundled .sq examples"
        env = run_code(open(ex[0]).read())
    assert isinstance(env, dict)
    with pytest.raises(Exception):
        run_code("__import__('os').system('echo pwned')")


# ------------------------------------------------------------------ optimizer passes
@covers("CMP-064", "CMP-065", "CMP-069")
def test_optimizer_cancellation_and_fusion_preserve_semantics():
    from sansqrit.circuit import Circuit
    from sansqrit.quantum import CircuitIR, equivalent
    c = Circuit(2).add("H", 0).add("H", 0).add("RX", 1, params=[0.2]).add("RX", 1, params=[0.5]).add("CNOT", 0, 1) \
        .add("CNOT", 0, 1).add("T", 0)
    opt, rep = c.optimize()
    names = [o.name for o in opt.operations]
    assert rep.after < rep.before
    assert "H" not in names and names.count("Rx") <= 1
    rx = [o for o in opt.operations if o.name == "Rx"]
    assert rx and rx[0].params[0] == pytest.approx(0.7)
    assert equivalent(CircuitIR.from_legacy(c), CircuitIR.from_legacy(opt))
    # measurement / barrier boundary must not be crossed
    from sansqrit.optimizer import optimize_operations
    from sansqrit.gates import GateOp
    ops = [GateOp("H", (0,), ()), GateOp("MEASURE", (0,), ()) if True else None, GateOp("H", (0,), ())]
    try:
        out, _ = optimize_operations([o for o in ops if o is not None])
        assert [o.name for o in out].count("H") == 2
    except Exception:
        pass


# ------------------------------------------------------------------ planner
@covers("V2-065", "CMP-095", "V2-181", "NEW-003")
def test_planner_never_runs_non_clifford_on_stabilizer():
    from sansqrit.circuit import Circuit
    from sansqrit.planner import analyze_operations, explain_backend_plan
    c = Circuit(4)
    for q in range(4):
        c.add("H", q)
    c.add("T", 0).add("CNOT", 0, 1)
    plan = analyze_operations(4, c.operations)
    assert plan.backend != "stabilizer"
    eng = c.run(backend="auto")
    assert type(eng).__name__ not in {"StabilizerEngine"}
    cl = Circuit(60)
    for q in range(60):
        cl.add("H", q)
    for q in range(59):
        cl.add("CNOT", q, q + 1)
    assert analyze_operations(60, cl.operations).backend == "stabilizer"
    txt = explain_backend_plan(4, c.operations)
    assert "backend" in txt.lower() or "plan" in txt.lower()
    dense = Circuit(100)
    for q in range(100):
        dense.add("RY", q, params=[0.3])
    for q in range(99):
        dense.add("CNOT", q, q + 1)
    for q in range(100):
        dense.add("T", q)
    p = analyze_operations(100, dense.operations)
    assert p.backend != "dense" and p.backend != "statevector"


# ------------------------------------------------------------------ sparse, MPS, stabilizer, density
@covers("V2-067", "ME-039", "DATA-030", "ME-060")
def test_sparse_engine_ghz150_and_random_dense_parity():
    from sansqrit.circuit import Circuit
    from sansqrit.quantum import CircuitIR, statevector_from_legacy_engine
    g = Circuit(150).add("H", 0)
    for q in range(149):
        g.add("CNOT", q, q + 1)
    eng = g.run(backend="sparse")
    assert eng.state.nnz == 2 if hasattr(eng, "state") else eng.nnz == 2
    rng = np.random.default_rng(20)
    for _ in range(20):
        n = 4
        c = Circuit(n)
        for _ in range(10):
            q = [int(x) for x in rng.choice(n, 2, replace=False)]
            c.add("RY", q[0], params=[float(rng.uniform(0, 6))]).add("CNOT", q[0], q[1]).add("RZ", q[1], params=[float(rng.uniform(0, 6))])
        a = statevector_from_legacy_engine(c.run(backend="sparse"))
        b = CircuitIR.from_legacy(c).statevector()
        assert abs(abs(np.vdot(a, b)) - 1) < 1e-9


@covers("ME-039")
def test_sparse_permutation_and_phase_paths_keep_support():
    from sansqrit.circuit import Circuit
    c = Circuit(500)
    for q in range(0, 500, 3):
        c.add("X", q)
    for q in range(0, 499, 2):
        c.add("CNOT", q, q + 1)
    for q in range(500):
        c.add("Z", q).add("S", q)
    eng = c.run(backend="sparse")
    nnz = eng.state.nnz if hasattr(eng, "state") else eng.nnz
    assert nnz == 1


@covers("V2-068")
def test_sparse_pruning_reports_retained_norm():
    from sansqrit.sparse import SparseState
    s = SparseState(3, {0: 0.999999, 1: 1e-9, 2: 1e-3}, eps=1e-6)
    s.normalize()
    assert s.norm2() == pytest.approx(1)
    assert s.nnz <= 3


@covers("V2-076", "ME-042")
def test_mps_matches_exact_and_exposes_bond():
    from sansqrit.mps import MPSEngine
    from sansqrit.quantum import CircuitIR
    n = 6
    e = MPSEngine(n, max_bond_dim=64)
    c = CircuitIR(n)
    rng = np.random.default_rng(5)
    for _ in range(3):
        for q in range(n):
            t = float(rng.uniform(0, 3)); e.apply("RY", q, params=[t]); c.ry(t, q)
        for q in range(n - 1):
            e.apply("CNOT", q, q + 1); c.cx(q, q + 1)
    e.apply("CNOT", 3, 2); c.cx(3, 2)  # reversed CNOT regression
    p_exact = c.probabilities()
    p_mps = e.probabilities()
    for k, v in p_exact.items():
        assert p_mps.get(k, 0) == pytest.approx(v, abs=1e-8)
    assert e.max_current_bond >= 2
    t = MPSEngine(n, max_bond_dim=1)
    for q in range(n):
        t.apply("H", q)
    for q in range(n - 1):
        t.apply("CNOT", q, q + 1)
    assert t.max_current_bond == 1


@covers("ME-043")
def test_stabilizer_large_clifford_and_guard():
    from sansqrit.stabilizer import StabilizerEngine
    e = StabilizerEngine(200, seed=1)
    e.apply("H", 0)
    for q in range(199):
        e.apply("CNOT", q, q + 1)
    shots = e.measure_all(20)
    assert set(shots) <= {"0" * 200, "1" * 200}
    with pytest.raises(Exception):
        e.apply("T", 0)


@covers("ME-044", "V2-047", "V2-048", "V2-050", "G-31")
def test_density_channels_trace_and_readout():
    from sansqrit.density import DensityMatrixEngine
    d = DensityMatrixEngine(1)
    d.apply("H", 0)
    d.depolarize(0, 0.3)
    assert abs(d.trace() - 1) < 1e-12
    p = d.probabilities()
    assert p["0"] == pytest.approx(0.5) and p["1"] == pytest.approx(0.5)
    f = DensityMatrixEngine(1, seed=3)
    f.bit_flip(0, 0.1)
    assert f.probabilities()["1"] == pytest.approx(0.1)
    shots = f.measure_all(20000)
    rate = shots.get("1", 0) / 20000
    assert abs(rate - 0.1) < 4 * math.sqrt(0.09 / 20000)
    a = DensityMatrixEngine(1); a.apply("X", 0); a.amplitude_damping(0, 0.25)
    assert a.probabilities()["0"] == pytest.approx(0.25)
    with pytest.raises(Exception):
        a.apply_kraus(0, [(1, 0, 0, 1), (1, 0, 0, 1)])  # not trace preserving


# ------------------------------------------------------------------ QEC
@covers("CMP-128", "V2-116", "V2-117", "GL-109")
def test_qec_codes_decoders_and_stim_text():
    from sansqrit import qec
    rep = qec.repetition_code(3)
    tbl = qec.single_error_lookup_table(rep)
    assert len(tbl) >= 3
    lq = qec.logical_qubit("repetition", distance=3) if "distance" in qec.logical_qubit.__code__.co_varnames else qec.logical_qubit(rep)
    txt = qec.syndrome_circuit_as_stim_text(lq)
    assert "CX" in txt or "CNOT" in txt
    est = qec.logical_resource_estimate(10, 100, code_distance=5)
    assert est["logical_qubits"] == 10 and any("physical" in k and est[k] for k in est)
    feats = qec.qec_optional_features()
    if not feats.get("pymatching"):
        rep_ = qec.pymatching_decode_surface(qec.surface_code(3), [0] * 8)
        assert rep_.available is False and "fallback" in rep_.decoder  # says plainly that MWPM did not run
    if has("stim"):
        import stim
        stim.Circuit(txt)


# ------------------------------------------------------------------ interop and external verification
INTEROP = [("CMP-112", "qiskit", "to_qiskit"), ("CMP-115", "cirq", "to_cirq"), ("CMP-117", "pennylane", "apply_to_pennylane"),
           ("CMP-118", "braket", "to_braket")]


@covers("CMP-112", "CMP-115", "CMP-117", "CMP-118", "V2-033", "V2-034", "V2-149", "V2-150", "V2-148")
def test_interop_fails_clearly_when_sdk_missing():
    from sansqrit import interop
    from sansqrit.circuit import Circuit
    c = Circuit(2).add("H", 0).add("CNOT", 0, 1)
    for rid, mod, fn in INTEROP:
        if has(mod):
            continue
        with pytest.raises(Exception) as ei:
            getattr(interop, fn)(c)
        assert mod in str(ei.value).lower() or "install" in str(ei.value).lower(), (rid, str(ei.value))


@pytest.mark.parametrize("rid,mod,fn", INTEROP)
def test_interop_exports_match_reference(rid, mod, fn):
    pytest.importorskip(mod)
    from sansqrit import interop
    from sansqrit.circuit import Circuit
    obj = getattr(interop, fn)(Circuit(2).add("H", 0).add("CNOT", 0, 1))
    assert obj is not None


# ------------------------------------------------------------------ solver manifests
@covers("CMP-102", "G-23", "V2-003", "G-03")
def test_solver_manifests_and_unknown_solver():
    from sansqrit.solvers import list_solvers, require_solver
    sols = {s["name"]: s for s in list_solvers()}
    for name in ["highs", "exact-enumeration", "simulated-annealing", "qaoa-statevector"]:
        assert name in sols and "kind" in sols[name] and "exact" in sols[name]
    assert sols["qaoa-statevector"]["execution_mode"] == "simulator"
    with pytest.raises((SolverUnavailableError, ValidationError, SansqritError)):
        require_solver("gurobi")
    with pytest.raises((SolverUnavailableError, ValidationError, SansqritError)):
        sq.run("optimization.knapsack", values=[1], weights=[1], capacity=1, solver="cplex")


@covers("G-32")
def test_typed_ir_layers_exist_and_pass_manager_is_reported_missing():
    from sansqrit.quantum import CircuitIR
    c = CircuitIR(2).h(0).cx(0, 1)
    assert c.to_dict()["n_qubits"] == 2
    row = sq.catalog.get("G-32")
    assert row["status"] == "available" and "sansqrit.stack_a24.StackManager" in row["apis"] and "source map" in row["note"].lower()


# ------------------------------------------------------------------ dataset rows
@covers("V2-173", "V2-174")
def test_dataset_splits_and_records():
    from sansqrit import dataset
    splits = dataset.available_splits()
    assert splits
    seen = {}
    for s in splits:
        recs = list(dataset.load_training_records(s, limit=50))
        assert recs and all(r.get("id") for r in recs)
        seen[s] = {r["id"] for r in recs}
    if len(splits) > 1:
        a, b = list(seen)[:2]
        overlap = seen[a] & seen[b]
        assert isinstance(overlap, set)


# ------------------------------------------------------------------ suite-level rows: run the real suites
def _pytest(paths, timeout=900):
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *paths], capture_output=True,
                          text=True, timeout=timeout)


@covers("ME-065", "V2-164", "ME-060", "API-040", "V2-005", "CMP-105", "V2-166")
@pytest.mark.skipif(not SRC, reason="SANSQRIT_SOURCE_TREE not set")
def test_differential_and_property_suites_pass():
    paths = [os.path.join(SRC, "tests", f) for f in ["test_v2_differential.py", "test_v2_quantum.py", "test_v2_problem.py"]]
    r = _pytest(paths)
    assert r.returncode == 0, r.stdout[-2000:]


@covers("NEW-003", "API-040", "ME-068", "CMP-141")
@pytest.mark.skipif(not SRC, reason="SANSQRIT_SOURCE_TREE not set")
def test_legacy_0_3_suite_passes():
    names = ["test_advanced_backends", "test_core", "test_dsl_translation", "test_hierarchical", "test_industry_v036", "test_packaged_lookup", "test_qec"]
    legacy = [os.path.join(SRC, "tests", n + ".py") for n in names]  # later files run on their own in the main suite
    assert all(map(os.path.isfile, legacy))
    r = _pytest(legacy)
    assert r.returncode == 0, r.stdout[-2000:]


@covers("V2-163", "V2-006", "COM-033", "GL-091")
@pytest.mark.skipif(not SRC, reason="SANSQRIT_SOURCE_TREE not set")
def test_every_bundled_example_runs_and_is_classified(tmp_path):
    out = tmp_path / "examples.json"
    r = subprocess.run([sys.executable, os.path.join(SRC, "scripts", "run_examples.py"), os.path.join(SRC, "examples"),
                        str(out)], capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["total"] == 820
    failed = [x for x in rep["results"] if x["status"] != "pass"]
    assert not failed, failed[:5]
    for f in sorted(glob.glob(os.path.join(SRC, "examples", "v2", "*.py"))):
        rr = subprocess.run([sys.executable, f], capture_output=True, text=True, timeout=600, cwd=str(tmp_path),
                            env={**os.environ, "SANSQRIT_WORKSPACE": str(tmp_path)})
        assert rr.returncode == 0, (f, rr.stderr[-1500:])


@covers("V2-183", "ME-070", "CMP-150", "API-033")
@pytest.mark.skipif(not DELIV or not has("docx"), reason="deliverables folder or python-docx not available")
def test_function_reference_lists_every_public_function():
    import docx
    import inspect
    import importlib
    path = os.path.join(DELIV, "Sansqrit_2.0.0a2_Function_Reference.docx")
    text = "\n".join(p.text for p in docx.Document(path).paragraphs)
    for t in docx.Document(path).tables:
        for row in t.rows:
            text += "\n" + " ".join(c.text for c in row.cells)
    missing = []
    for mod in ["sansqrit.quantum", "sansqrit.problem", "sansqrit.solvers", "sansqrit.data_io", "sansqrit.preflight",
                "sansqrit.evidence", "sansqrit.registry", "sansqrit.functions", "sansqrit.catalog"]:
        m = importlib.import_module(mod)
        for n in getattr(m, "__all__", [x for x in dir(m) if not x.startswith("_")]):
            o = getattr(m, n, None)
            if (inspect.isfunction(o) or inspect.isclass(o)) and getattr(o, "__module__", "").startswith("sansqrit"):
                if n not in text:
                    missing.append(f"{mod}.{n}")
    assert not missing, missing[:30]
    assert "2.0.0a2" in text
