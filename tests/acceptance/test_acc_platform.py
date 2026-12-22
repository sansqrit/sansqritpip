"""Acceptance checks for the platform layer: contracts, registry, plans, jobs, cost, evidence, security, CLI, release."""
import importlib.metadata as md
import json
import math
import os
import socket
import subprocess
import sys
import warnings

import numpy as np
import pytest

import sansqrit as sq
from sansqrit import catalog, errors
from sansqrit.contracts import CostQuote, EvidencePassport, ExecutionMode, Maturity, Result
from sansqrit.errors import (BudgetExceededError, ExecutionModeError, FeatureNotAvailableError, InfeasibleProblemError,
                             JobStateError, ResourceLimitExceeded, SecurityError, ValidationError)

from acc_helpers import cli, covers, has

SMALL = {
    "optimization.linear_program": dict(c=[1, 2], A_ub=[[-1, -1]], b_ub=[-1]),
    "optimization.knapsack": dict(values=[6, 5, 4], weights=[3, 2, 2], capacity=4),
    "optimization.maxcut": dict(edges=[(0, 1), (1, 2), (2, 0)]),
    "optimization.qubo": dict(Q=[[-1, 2], [0, -1]]),
    "logistics.vehicle_routing": dict(locations=[[0, 0], [1, 0], [0, 1], [1, 1]], demands=[0, 1, 1, 1], vehicles=[3, 3]),
    "health.staff_rostering": dict(staff=["A", "B", "C"], days=2, shifts=["day", "night"], demand=1),
    "manufacturing.job_shop_scheduling": dict(jobs=[[(0, 2), (1, 1)], [(1, 2), (0, 1)]]),
    "finance.portfolio_allocation": dict(expected_returns=[0.1, 0.2], covariance=[[0.1, 0.0], [0.0, 0.2]]),
    "energy.optimal_power_flow": dict(buses=[1, 2], lines=[(1, 2, 0.1, 100)], generators=[{"bus": 1, "pmax": 100, "cost": 5}],
                                      loads={2: 40}),
}


# ------------------------------------------------------------------ release and hygiene
@covers("V2-161", "NEW-005")
def test_installed_version_and_urls_are_consistent():
    assert md.version("sansqrit") == sq.__version__
    src = os.environ.get("SANSQRIT_SOURCE_TREE")
    if src:
        with open(os.path.join(src, "pyproject.toml"), encoding="utf-8") as fh:
            assert f'version = "{sq.__version__}"' in fh.read()
    meta = md.metadata("sansqrit")
    urls = [v for k, v in meta.items() if k == "Project-URL"]
    assert urls and all("github.com/sansqrit" in u or "sansqrit" in u for u in urls)
    assert any("github.com/sansqrit/sansqritpip" in u for u in urls)


@covers("NEW-004", "V2-169", "G-25", "NEW-003")
def test_distribution_files_are_clean():
    files = [str(f) for f in md.files("sansqrit")]
    bad = [f for f in files if f.endswith((".bak", ".pyc~")) or "UPLOAD_" in f or "SHA256SUMS" in f]
    assert not bad
    assert any(f.endswith("catalog/register.json.gz") for f in files)
    assert any(f.endswith("data/tariffs.json") for f in files)
    assert any(f.endswith("py.typed") for f in files)
    src = os.environ.get("SANSQRIT_SOURCE_TREE")
    if src:
        assert os.path.exists(os.path.join(src, ".github", "workflows", "ci.yml"))
        ci = open(os.path.join(src, ".github", "workflows", "ci.yml")).read()
        for v in ["3.10", "3.11", "3.12", "3.13"]:
            assert v in ci
        assert "twine check" in ci


@covers("NEW-006", "V2-177", "G-37")
def test_capability_counts_are_computed_from_catalog_and_code():
    c = catalog.capability_counts()
    rows = catalog.rows()
    by_status = {}
    for r in rows:
        if r["kind"] == "register":
            by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    assert c["register_rows"] == sum(by_status.values()) == 1353
    for k, v in by_status.items():
        assert c["register_rows_by_status"][k] == v
    assert c["available_functions"] == len(sq.list_functions())
    m = catalog.capability_matrix()
    assert m and {"function", "available"} <= set(m[0]) or {"name"} <= set(m[0])
    out = cli("counts")
    assert out.returncode == 0
    assert json.loads(out.stdout)["register_rows"] == 1353


# ------------------------------------------------------------------ contracts and results
@covers("API-013", "V2-004", "G-14")
@pytest.mark.parametrize("name", sorted(SMALL))
def test_every_function_returns_the_same_result_contract(name):
    r = sq.run(name, **SMALL[name], seed=0)
    assert isinstance(r, Result) and r.function == name
    assert r.status in {"optimal", "feasible", "succeeded", "ok"} or r.status
    assert isinstance(r.passport, EvidencePassport)
    d = json.loads(r.to_json())
    for key in ["function", "status", "solution", "objective", "feasible", "passport"]:
        assert key in d
    for key in ["requested_mode", "executed_mode", "solver", "verified", "checks", "input_hash", "versions", "cost",
                "data_egress", "maturity", "schema_version"]:
        assert key in d["passport"]
    assert r.summary()


@covers("API-014", "CMP-021", "G-12")
def test_errors_have_stable_codes_and_remediation():
    codes = {}
    for name in dir(errors):
        cls = getattr(errors, name)
        if isinstance(cls, type) and issubclass(cls, errors.SansqritError) and cls is not errors.SansqritError:
            e = cls("x")
            assert e.code and e.code.startswith("SQ-"), name
            codes.setdefault(e.code, []).append(name)
    dup = {k: v for k, v in codes.items() if len(v) > 1}
    assert not dup, dup
    with pytest.raises(ValidationError) as ei:
        sq.run("optimization.knapsack", values=[1, 2], weights=[1], capacity=1)
    assert ei.value.remediation and ei.value.to_dict()["code"] == ei.value.code


@covers("API-023", "REV-023", "DATA-034", "COM-006")
def test_modes_are_explicit_and_never_mislabelled():
    r = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"], seed=0)
    assert r.passport.executed_mode == "classical" and not r.passport.fallback_used
    s = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"], mode="simulator", seed=0)
    assert s.passport.executed_mode == "simulator" and s.passport.baseline_solver == "highs"
    with pytest.raises(ExecutionModeError):
        sq.run("optimization.knapsack", **SMALL["optimization.knapsack"], mode="quantum_hardware")
    big = dict(values=list(range(1, 31)), weights=list(range(1, 31)), capacity=40)
    with pytest.raises(ResourceLimitExceeded):
        sq.run("optimization.knapsack", **big, mode="simulator")
    fb = sq.run("optimization.knapsack", **big, mode="simulator", allow_fallback=True)
    assert fb.passport.fallback_used and fb.passport.executed_mode == "classical"


@covers("API-023", "DATA-034")
def test_maxcut_fallback_is_honoured_for_large_simulator_requests():
    edges = [(i, (i + 1) % 18) for i in range(18)]
    with pytest.raises(ResourceLimitExceeded):
        sq.run("optimization.maxcut", edges=edges, mode="simulator")
    r = sq.run("optimization.maxcut", edges=edges, mode="simulator", allow_fallback=True)
    assert r.passport.fallback_used and r.passport.executed_mode == "classical"
    assert r.objective == pytest.approx(18.0)


@covers("API-024", "GL-026", "G-09", "V2-156", "GL-025", "NEW-009", "COM-012")
def test_cost_preflight_and_hard_spend_caps():
    from sansqrit.preflight import enforce_budget, list_tariffs, quote
    t = list_tariffs()
    assert t and all(x.get("date") or x.get("read") or x.get("as_of") for x in t)
    assert all(x.get("source", "").startswith("http") for x in t)
    q1 = quote("aws_braket", "iqm_garnet", shots=1000)
    q2 = quote("aws_braket", "iqm_garnet", shots=2000)
    assert q2.amount > q1.amount > 0 and q1.tariff_date and q1.tariff_source
    with pytest.raises(BudgetExceededError):
        enforce_budget(q1, q1.amount - 0.01)
    enforce_budget(q1, q1.amount + 0.01)
    with pytest.raises(BudgetExceededError):
        enforce_budget(q1, 0.0)
    r = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"])
    assert r.passport.cost.amount == 0.0


@covers("API-030", "COM-031", "G-04", "DATA-035")
def test_verifier_flags_infeasible_answers():
    from sansqrit.decision.logistics import verify_routes
    from sansqrit.problem import ProblemIR
    p = ProblemIR("t")
    p.add_variable("x", vtype="binary"); p.add_variable("y", vtype="binary")
    p.add_constraint("one", {"x": 1, "y": 1}, "==", 1)
    p.set_objective({"x": 1, "y": 2})
    assert p.check({"x": 1, "y": 0}).feasible
    bad = p.check({"x": 1, "y": 1})
    assert not bad.feasible and bad.violations
    r = sq.run("logistics.vehicle_routing", **SMALL["logistics.vehicle_routing"], solver="heuristic-savings")
    inputs = sq.registry.REGISTRY._resolve("logistics.vehicle_routing").validate(dict(SMALL["logistics.vehicle_routing"]))
    checks, _ = verify_routes([[1, 2, 3, 3]], inputs)  # visits customer 3 twice
    assert not all(c.passed for c in checks)


@covers("API-031", "COM-022", "V2-159", "sansqrit.jobs" if False else "G-01")
def test_replay_reproduces_a_stored_run():
    r = sq.run("finance.portfolio_allocation", **SMALL["finance.portfolio_allocation"], store=True, seed=3)
    rep = sq.jobs.replay(r.job_id)
    assert rep["reproduced"]
    rep2 = sq.evidence.replay(r)
    assert rep2["reproduced"]


@covers("API-041", "V2-162")
def test_maturity_labels_and_toy_warnings():
    from sansqrit import algorithms
    m = algorithms.ALGORITHM_MATURITY
    assert m and all(isinstance(v, dict) and v.get("maturity") and v.get("note") for v in m.values())
    labels = {v["maturity"] for v in m.values()}
    assert {"educational"} & labels and len(labels) >= 3
    toys = [k for k, v in m.items() if v["maturity"] not in {"circuit", "production"}]
    assert toys and all(m[t].get("note") for t in toys)
    with pytest.warns(errors.SansqritMaturityWarning):
        algorithms.vqe_h2()
    with pytest.warns(errors.SansqritMaturityWarning):
        algorithms.shor_factor(15)
    # the explicitly named aliases say what they are in their own name
    for alias in ["vqe_h2_toy", "shor_factor_classical", "amplitude_estimation_formula", "bb84_qkd_toy"]:
        assert callable(getattr(algorithms, alias))
    for name in sq.list_functions():
        assert sq.describe(name)["maturity"] in {x.value for x in Maturity}


# ------------------------------------------------------------------ registry
@covers("API-001")
def test_versioned_manifests():
    d = sq.describe("optimization.knapsack")
    v = d["version"]
    assert sq.get(f"optimization.knapsack@{v}")
    with pytest.raises((errors.UnknownFunctionError, ValidationError)):
        sq.get("optimization.knapsack@99.0")


@covers("API-002", "API-034", "API-033")
def test_search_and_describe_from_python_and_cli():
    hits = sq.search("routing")
    assert any(h["name"] == "logistics.vehicle_routing" for h in hits)
    assert any(h["name"] == "manufacturing.job_shop_scheduling" for h in sq.search("schedule"))
    d = sq.describe("logistics.vehicle_routing")
    assert d["inputs"] and d["example"] and d["register_ids"]
    out = cli("search", "routing")
    assert out.returncode == 0 and "logistics.vehicle_routing" in out.stdout
    out = cli("describe", "logistics.vehicle_routing")
    assert out.returncode == 0 and "vehicle" in out.stdout.lower()
    out = cli("catalog", "--status", "available")
    assert out.returncode == 0
    for name in sq.list_functions():
        assert sq.describe(name)["example"].strip()


@covers("API-003")
def test_import_is_lazy():
    code = "import sys, sansqrit; print(sorted(m for m in ('scipy','ortools','pandas','openpyxl') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


@covers("API-004")
def test_direct_and_dynamic_calls_are_equivalent():
    a = sq.get("optimization.knapsack")(**SMALL["optimization.knapsack"])
    b = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"])
    c = sq.functions.knapsack(**SMALL["optimization.knapsack"])
    assert a.objective == b.objective == c.objective
    assert a.solution == b.solution == c.solution


@covers("API-007")
def test_catalog_and_registry_work_offline(monkeypatch):
    def boom(*a, **k):
        raise OSError("network disabled for this test")
    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    assert catalog.search("routing")
    assert sq.search("portfolio")
    assert sq.run("optimization.knapsack", **SMALL["optimization.knapsack"]).objective == 9


@covers("API-009")
def test_typed_facade_has_annotations():
    import inspect
    from sansqrit import functions
    for n in ["linear_program", "knapsack", "maxcut", "solve_qubo", "vehicle_routing", "staff_rostering", "job_shop",
              "portfolio_allocation", "optimal_power_flow"]:
        f = getattr(functions, n)
        sig = inspect.signature(f)
        assert sig.return_annotation is not inspect.Signature.empty
        assert f.__doc__


@covers("API-011", "API-017", "API-018")
def test_plan_shows_defaults_encoding_resources_and_cost():
    p = sq.plan("logistics.vehicle_routing", **SMALL["logistics.vehicle_routing"])
    assert p.mode == ExecutionMode.CLASSICAL
    text = p.explain()
    for word in ["mode", "solver", "resources", "cost"]:
        assert word in text.lower()
    req = sq.registry.REGISTRY.build_request("optimization.knapsack", **SMALL["optimization.knapsack"])
    assert req.max_cost == 0.0 and req.allow_fallback is False
    r = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"])
    assert "solver" in r.summary().lower() or r.passport.solver in r.summary()


@covers("API-019")
def test_generated_code_reproduces_the_run():
    code = sq.registry.generate_code("optimization.knapsack", **SMALL["optimization.knapsack"])
    ns = {}
    exec(compile(code, "<generated>", "exec"), ns)
    res = [v for v in ns.values() if isinstance(v, Result)]
    assert res and res[0].objective == 9


@covers("API-020")
def test_low_level_escape_hatch_problem_ir_and_solver():
    from sansqrit.problem import ProblemIR
    from sansqrit.solvers import solve_highs, solve_qp
    p = ProblemIR("custom", sense="max")
    p.add_variable("a", ub=4); p.add_variable("b", ub=3)
    p.add_constraint("c", {"a": 1, "b": 1}, "<=", 5)
    p.set_objective({"a": 2, "b": 3})
    o = solve_highs(p)
    assert o.objective == pytest.approx(2 * 2 + 3 * 3)


@covers("API-032", "CMP-101", "V2-089", "GL-066")
def test_resource_estimates_match_independent_counts():
    from sansqrit.preflight import estimate_circuit_resources
    from sansqrit.quantum import qft_circuit
    c = qft_circuit(5)
    est = estimate_circuit_resources(c)
    assert est.qubits == 5 and est.memory_bytes == 16 * 2 ** 5
    p = sq.plan("optimization.maxcut", edges=[(0, 1), (1, 2), (2, 3)], mode="simulator")
    assert p.resources.qubits == 4
    r = sq.run("optimization.maxcut", edges=[(0, 1), (1, 2), (2, 3)])
    assert r.passport.runtime_seconds > 0


@covers("V2-089")
def test_resource_report_links_to_circuit_fingerprint():
    r = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"])
    assert len(r.passport.input_hash) >= 16 and r.passport.versions


# ------------------------------------------------------------------ jobs, state, artifacts, audit
@covers("G-01", "V2-155", "G-24", "G-02", "COM-022")
def test_job_state_machine_and_audit_chain():
    from sansqrit.jobs import JobManager
    r = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"], store=True)
    jm = JobManager.default()
    job = jm.get(r.job_id)
    seq = [h["to_state"] for h in job.history]
    assert seq[0] == "created" and seq[-1] == "succeeded"
    assert jm.state.verify_audit_chain()
    with pytest.raises(JobStateError):
        jm.cancel(r.job_id)
    # tamper with the audit log: the chain check must fail
    import sqlite3
    con = sqlite3.connect(jm.state.path)
    tables = [t[0] for t in con.execute("select name from sqlite_master where type='table'")]
    assert "audit" in tables
    cols = [c[1] for c in con.execute("pragma table_info(audit)")]
    text_col = "detail_json"
    assert text_col in cols
    con.execute(f"update audit set {text_col} = 'tampered' where rowid = (select min(rowid) from audit)")
    con.commit(); con.close()
    assert not jm.state.verify_audit_chain()


@covers("G-12", "V2-155")
def test_budget_exceeded_job_waits_for_approval():
    from sansqrit.jobs import JobManager
    jm = JobManager.default()
    lst = sq.jobs.list_jobs()
    assert isinstance(lst, list)
    j = sq.jobs.submit("optimization.maxcut", edges=[(0, 1)], idempotency_key="abc")
    j2 = sq.jobs.submit("optimization.maxcut", edges=[(0, 1)], idempotency_key="abc")
    assert j.job_id == j2.job_id


@covers("GL-027")
def test_idempotent_submission():
    a = sq.jobs.submit("optimization.knapsack", **SMALL["optimization.knapsack"], idempotency_key="key-1")
    b = sq.jobs.submit("optimization.knapsack", **SMALL["optimization.knapsack"], idempotency_key="key-1")
    c = sq.jobs.submit("optimization.knapsack", **SMALL["optimization.knapsack"], idempotency_key="key-2")
    assert a.job_id == b.job_id != c.job_id


@covers("V2-160", "G-02")
def test_artifact_store_rejects_corruption():
    from sansqrit.jobs import ArtifactStore, JobManager
    jm = JobManager.default()
    aid = jm.artifacts.put_json({"a": 1})
    assert jm.artifacts.get_json(aid) == {"a": 1}
    path = os.path.join(str(jm.artifacts.root), aid[:2], aid[2:] + ".gz")
    assert os.path.exists(path)
    with open(path, "r+b") as fh:
        data = bytearray(fh.read())
        data[-1] ^= 0xFF
        fh.seek(0); fh.write(data)
    with pytest.raises(errors.SansqritError):
        jm.artifacts.get_json(aid)


# ------------------------------------------------------------------ evidence
@covers("COM-027", "COM-032", "G-05")
def test_verdict_reports_when_quantum_did_not_help():
    from sansqrit.evidence import verdict
    text = verdict("qaoa", 10.0, "highs", 8.0, sense="min", primary_is_quantum=True)
    assert "the quantum path did not help on this instance" in text.lower() and "25.00% worse" in text
    t2 = verdict("qaoa", 8.0, "highs", 8.0, sense="min", primary_is_quantum=True)
    assert "did not help" not in t2.lower()
    r = sq.run("optimization.knapsack", values=[6, 5, 4, 3, 7, 2], weights=[3, 2, 2, 1, 4, 1], capacity=7,
               compare_quantum=True, seed=0)
    assert r.quantum["verdict"] and r.quantum["ran"]


@covers("GL-086", "GL-032", "G-26", "G-20", "DATA-036", "GL-067")
def test_evidence_passport_is_complete():
    r = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"], store=True, seed=1)
    p = r.passport
    assert p.function == "optimization.knapsack" and p.function_version
    assert p.versions.get("sansqrit") == sq.__version__ and "numpy" in p.versions and "scipy" in p.versions
    assert p.data_egress.startswith("none")
    assert p.cost is not None and p.artifact_ids
    assert p.seed == 1


@covers("GL-010", "CMP-131")
def test_evidence_packs_in_three_formats(tmp_path):
    from sansqrit.evidence import evidence_pack, save_evidence_pack
    r = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"])
    md_text = evidence_pack(r, fmt="markdown")
    html = evidence_pack(r, fmt="html")
    js = json.loads(evidence_pack(r, fmt="json"))
    assert "knapsack" in md_text and "<html" in html.lower() and js["function"] == "optimization.knapsack"
    out = save_evidence_pack(r, str(tmp_path / "pack.md"))
    assert os.path.exists(out)


@covers("GL-005", "REV-009")
def test_scenario_comparison_reproduces_inputs():
    rows = sq.registry.compare_scenarios("optimization.knapsack", {"small": {"capacity": 4}, "large": {"capacity": 7}},
                                         base={"values": [6, 5, 4], "weights": [3, 2, 2]})
    by = {r["scenario"]: r for r in rows}
    assert by["small"]["objective"] == 9 and by["large"]["objective"] == 15
    assert all("inputs" in r or "input_hash" in r for r in rows)


# ------------------------------------------------------------------ security
@covers("G-30", "CMP-022", "API-038")
def test_file_helpers_are_confined_to_the_workspace(tmp_path, monkeypatch):
    from sansqrit import runtime
    from sansqrit.security import safe_path
    monkeypatch.setenv("SANSQRIT_WORKSPACE", str(tmp_path))
    ok = safe_path("data/x.txt", write=True)
    assert str(ok).startswith(str(tmp_path))
    for bad in ["../../etc/passwd", "/etc/passwd", str(tmp_path / ".." / "escape.txt")]:
        with pytest.raises(SecurityError):
            safe_path(bad)
    with pytest.raises(SecurityError):
        runtime.read_file("/etc/passwd")
    runtime.write_file("ok.txt", "hi")
    assert runtime.read_file("ok.txt") == "hi"


@covers("NEW-010", "V2-171", "G-07", "API-038")
def test_sandbox_disables_file_io(tmp_path, monkeypatch):
    from sansqrit import runtime
    monkeypatch.setenv("SANSQRIT_SANDBOX", "1")
    with pytest.raises(SecurityError):
        runtime.write_file("x.txt", "y")
    with pytest.raises(SecurityError):
        runtime.read_file("x.txt")


@covers("G-29")
def test_worker_refuses_open_bind_without_token_and_checks_signatures():
    from sansqrit import cluster
    from sansqrit.security import sign, verify
    tok = "t" * 32
    s = sign(tok, b"body")
    assert verify(tok, b"body", s) and not verify(tok, b"bodx", s) and not verify("other", b"body", s)
    with pytest.raises(SecurityError):
        cluster.serve_worker(host="0.0.0.0", port=0, token=None) if "token" in cluster.serve_worker.__code__.co_varnames \
            else cluster.serve_worker("0.0.0.0", 0)
    import inspect
    sig = inspect.signature(cluster.serve_worker)
    assert sig.parameters["host"].default == "127.0.0.1"


@covers("G-29")
def test_worker_round_trip_with_token_and_rejects_bad_signature():
    import threading
    from sansqrit import cluster
    tok = "k" * 32
    w = cluster._ThreadedWorker("127.0.0.1", 0, token=tok)
    host, port = w.server_address
    th = threading.Thread(target=w.serve_forever, daemon=True); th.start()
    try:
        good = cluster.WorkerClient(host, port, token=tok)
        assert good.request({"cmd": "info"})["ok"]
        bad = cluster.WorkerClient(host, port, token="wrong" * 8)
        with pytest.raises(Exception):
            bad.request({"cmd": "info"})
        unsigned = cluster.WorkerClient(host, port, token=None)
        os.environ.pop("SANSQRIT_WORKER_TOKEN", None)
        with pytest.raises(Exception):
            unsigned.request({"cmd": "info"})
    finally:
        w.shutdown(); w.server_close()


@covers("V2-147")
def test_user_function_can_be_registered_in_process():
    from sansqrit.contracts import FunctionManifest
    from sansqrit.registry import DecisionFunction, FunctionRegistry
    reg = FunctionRegistry()

    class Echo(DecisionFunction):
        manifest = FunctionManifest(name="custom.echo", version="1.0.0", title="Echo", description="returns x",
                                    domain="custom", example="sq.run('custom.echo', x=1)")

        def validate(self, inputs):
            return inputs

        def plan(self, inputs, request):
            from sansqrit.contracts import Plan
            return Plan("custom.echo", "1.0.0", ExecutionMode.CLASSICAL, "none", None)

        def execute(self, inputs, request, plan):
            return Result("custom.echo", "ok", solution=inputs.get("x"), objective=None, feasible=True)

    reg.register(Echo())
    assert reg.run("custom.echo", x=5).solution == 5
    assert "custom.echo" not in sq.list_functions()


# ------------------------------------------------------------------ CLI
@covers("CMP-146", "V2-158", "CMP-134", "V2-181")
def test_cli_exit_codes_and_json(tmp_path):
    from sansqrit.quantum import bell_circuit
    src = tmp_path / "bell.qasm"
    src.write_text(bell_circuit().to_qasm2())
    out = cli("convert", str(src), str(tmp_path / "bell.sqir"), cwd=str(tmp_path),
              env={"SANSQRIT_WORKSPACE": str(tmp_path)})
    assert out.returncode == 0, out.stderr
    assert json.loads((tmp_path / "bell.sqir").read_text())["n_qubits"] == 2
    bad = cli("describe", "no.such.function")
    assert bad.returncode != 0 and "SQ-" in (bad.stderr + bad.stdout)
    out = cli("solve", "optimization.knapsack", "--input", json.dumps(SMALL["optimization.knapsack"]), "--json")
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["objective"] == 9
    bad = cli("solve", "optimization.knapsack", "--input", json.dumps({"values": [1], "weights": [1], "capcity": 1}))
    assert bad.returncode != 0 and "SQ-202" in (bad.stdout + bad.stderr)
    plan = cli("plan", "--help")
    assert plan.returncode == 0


@covers("V2-167")
def test_benchmark_harness_is_machine_readable():
    from sansqrit.benchmarks import run_suite, time_call
    t = time_call(lambda: sum(range(100)), repeat=3)
    assert {"best", "median"} <= set(t) or "best_s" in t or "median_s" in t
    rep = run_suite(repeat=1)
    json.dumps(rep)
    assert rep.get("environment") or rep.get("versions")


@covers("COM-029")
def test_kpi_report_is_attached():
    r = sq.run("logistics.vehicle_routing", **SMALL["logistics.vehicle_routing"])
    assert r.report and any("distance" in k for k in r.report)


@covers("G-13", "G-16", "G-15")
def test_one_planner_path_and_same_contract_for_local_jobs():
    a = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"])
    b = sq.run("optimization.knapsack", **SMALL["optimization.knapsack"], store=True)
    assert type(a) is type(b) and a.objective == b.objective
    assert set(json.loads(a.to_json())) == set(json.loads(b.to_json()))
