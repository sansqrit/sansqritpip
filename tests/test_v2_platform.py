import json
import os
import socket
import warnings

import pytest

import sansqrit as sq
from sansqrit.errors import FeatureNotAvailableError, JobStateError, SecurityError, UnknownFunctionError, ValidationError


def test_version_is_aligned():
    import importlib.metadata as md
    pyproject = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")
    with open(pyproject, encoding="utf-8") as fh:
        assert f'version = "{sq.__version__}"' in fh.read()
    try:
        assert md.version("sansqrit") == sq.__version__
    except md.PackageNotFoundError:
        pass


def test_search_describe_plan_get():
    names = [r["name"] for r in sq.search("vehicle routing")]
    assert "logistics.vehicle_routing" in names
    d = sq.describe("logistics.vehicle_routing")
    assert d["available"] and "IND-065" in d["register_ids"]
    p = sq.plan("optimization.knapsack", values=[1, 2], weights=[1, 1], capacity=1)
    assert p.solver == "highs" and "Plan for" in p.explain()
    fn = sq.get("optimization.maxcut")
    assert fn(edges=[(0, 1)]).objective == 1.0


def test_aliases_and_versions():
    assert sq.describe("workforce.rostering")["name"] == "health.staff_rostering"
    assert sq.describe("optimization.knapsack@1.0.0")["version"] == "1.0.0"
    with pytest.raises(UnknownFunctionError):
        sq.describe("nope.nothing")


@pytest.fixture
def placeholder():
    """Every shipped name is runnable since Alpha 7, so register a roadmap-only function to test the refusal path."""
    from sansqrit.contracts import FunctionManifest, Maturity
    from sansqrit.registry import REGISTRY, UnavailableFunction
    name = "chemistry.roadmap_only"
    sq.list_functions()
    REGISTRY.register(UnavailableFunction(FunctionManifest(name, "1.0.0", "t", "d", "chemistry", Maturity.NOT_AVAILABLE), "not built"))
    yield name
    del REGISTRY._entries[name]


def test_unavailable_functions_raise_not_fake(placeholder):
    assert placeholder not in sq.list_functions()
    d = sq.describe(placeholder)
    assert d["available"] is False and d["maturity"] == "not_available"
    with pytest.raises(FeatureNotAvailableError) as e:
        sq.run(placeholder, {"molecule": "H2"})
    assert e.value.code == "SQ-300"
    with pytest.raises(FeatureNotAvailableError):
        sq.get(placeholder)


def test_catalog_covers_every_register_row():
    s = sq.catalog.summary()
    assert s["rows"] == 1353 and s["gaps"] == 40
    assert sum(s["by_status"].values()) == 1353
    assert sq.catalog.get("G-29")["status"] == "available"
    assert sq.catalog.get("IND-065")["status"] == "available"
    unbuilt = sq.catalog.rows(status="not_available")
    assert unbuilt
    for r in unbuilt:
        with pytest.raises(FeatureNotAvailableError):
            sq.catalog.require(r["id"])
    assert sq.catalog.search("shell injection")[0]["status"] == "out_of_package"


def test_catalog_apis_point_at_real_functions():
    reg_names = set(sq.list_functions(include_unavailable=True))
    for r in sq.catalog.rows(status="available"):
        for api in r["apis"]:
            api = api.split()[0]
            if api.count(".") == 1 and api.split(".")[0] in {"optimization", "logistics", "health", "manufacturing", "finance", "energy"}:
                assert api in reg_names, (r["id"], api)


def test_capability_counts_from_code(tmp_path):
    c = sq.catalog.capability_counts()
    assert c["available_functions"] == len(sq.list_functions()) >= 113 and c["register_rows"] == 1353
    out = sq.catalog.export("catalog.csv")
    assert out.endswith("catalog.csv")


def test_job_lifecycle_store_artifacts_audit_and_replay():
    from sansqrit.jobs import JobManager
    r = sq.run("optimization.knapsack", values=[6, 5, 4], weights=[3, 2, 2], capacity=4, store=True, seed=1)
    assert r.job_id
    jm = JobManager.default()
    job = jm.get(r.job_id)
    assert job.state.value == "succeeded"
    states = [h["to_state"] for h in job.history]
    assert states == ["created", "validated", "planned", "queued", "running", "verifying", "succeeded"]
    assert len(r.passport.artifact_ids) == 2
    for aid in r.passport.artifact_ids:
        assert jm.artifacts.get_json(aid)
    assert jm.state.verify_audit_chain()
    rep = jm.replay(r.job_id)
    assert rep["reproduced"]
    with pytest.raises(JobStateError):
        jm.cancel(r.job_id)


def test_idempotency_key_returns_same_job():
    a = sq.jobs.submit("optimization.maxcut", edges=[(0, 1), (1, 2)], idempotency_key="k1")
    b = sq.jobs.submit("optimization.maxcut", edges=[(0, 1), (1, 2)], idempotency_key="k1")
    assert a.job_id == b.job_id


def test_failed_validation_is_rejected_in_store():
    from sansqrit.jobs import JobManager
    with pytest.raises(ValidationError):
        sq.run("optimization.knapsack", values=[1, 2], weights=[1], capacity=1, store=True)
    jobs = JobManager.default().list()
    assert jobs[0]["state"] == "rejected"


def test_budget_cap_moves_job_to_awaiting_approval():
    from sansqrit.contracts import CostQuote
    from sansqrit.errors import BudgetExceededError
    from sansqrit.jobs import JobManager
    from sansqrit.decision.optimization import Knapsack
    import sansqrit.decision.optimization as opt
    orig = Knapsack.plan

    def costly(self, inputs, request):
        p = orig(self, inputs, request)
        p.cost = CostQuote(amount=5.0, basis="test quote")
        return p
    Knapsack.plan = costly
    try:
        with pytest.raises(BudgetExceededError):
            sq.run("optimization.knapsack", values=[1], weights=[1], capacity=1, store=True)
        j = JobManager.default().list()[0]
        assert j["state"] == "awaiting_approval"
        r = JobManager.default().approve(j["id"], max_cost=10.0)
        assert r.passport.cost.amount == 5.0
    finally:
        Knapsack.plan = orig


def test_evidence_pack_formats(tmp_path):
    r = sq.run("optimization.knapsack", values=[6, 5, 4], weights=[3, 2, 2], capacity=4)
    md = sq.evidence_pack(r)
    assert "Evidence pack" in md and "Verdict" in md
    assert "<table>" in sq.evidence_pack(r, fmt="html")
    json.loads(sq.evidence_pack(r, fmt="json"))
    assert sq.save_evidence_pack(r, "pack.html").endswith("pack.html")


def test_passport_fields():
    r = sq.run("optimization.maxcut", edges=[(0, 1), (1, 2), (2, 0)], seed=3)
    p = r.passport
    assert p.executed_mode == "classical" and p.requested_mode == "auto"
    assert p.input_hash and p.versions["sansqrit"] == sq.__version__ and p.seed == 3
    assert p.data_egress.startswith("none")


def test_generate_code_and_scenarios():
    code = sq.generate_code("optimization.knapsack", values=[6, 5], weights=[3, 2], capacity=4)
    ns: dict = {}
    exec(compile(code, "<gen>", "exec"), ns)  # the generated script runs as-is
    rows = sq.compare_scenarios("optimization.knapsack", {"tight": {"capacity": 2}, "loose": {"capacity": 9}},
                                base={"values": [6, 5, 4], "weights": [3, 2, 2]})
    assert [r["objective"] for r in rows] == [5.0, 15.0]


def test_safe_path_blocks_escape(tmp_path, monkeypatch):
    from sansqrit.security import safe_path
    assert safe_path("a/b.txt", write=True).parent.exists()
    with pytest.raises(SecurityError):
        safe_path("../outside.txt")
    with pytest.raises(SecurityError):
        safe_path("/etc/passwd")
    monkeypatch.setenv("SANSQRIT_SANDBOX", "1")
    with pytest.raises(SecurityError):
        safe_path("x.txt")


def test_sq_file_helpers_are_confined():
    from sansqrit import runtime
    runtime.write_file("ok.txt", "hi")
    assert runtime.read_file("ok.txt") == "hi"
    with pytest.raises(SecurityError):
        runtime.read_file("../../etc/hostname")


def test_worker_refuses_public_bind_without_token_and_checks_auth():
    from sansqrit.cluster import WorkerClient, _ThreadedWorker, start_worker_in_thread
    with pytest.raises(SecurityError):
        _ThreadedWorker("0.0.0.0", 0)
    server, thread, (host, port) = start_worker_in_thread(token="s3cret")
    try:
        ok = WorkerClient(host, port, token="s3cret").request({"cmd": "ping"})
        assert ok["ok"]
        from sansqrit.errors import QuantumError
        with pytest.raises(QuantumError):
            WorkerClient(host, port, token="wrong").request({"cmd": "ping"})
        with pytest.raises(QuantumError):
            WorkerClient(host, port).request({"cmd": "ping"})
        with pytest.raises(QuantumError):
            WorkerClient(host, port, token="s3cret").request({"cmd": "checkpoint", "path": "../../escape.json.gz"})
    finally:
        server.shutdown()


def test_worker_payload_limit():
    from sansqrit.cluster import _ThreadedWorker
    import threading
    w = _ThreadedWorker("127.0.0.1", 0, max_payload=1000)
    t = threading.Thread(target=w.serve_forever, daemon=True); t.start()
    try:
        with socket.create_connection(w.server_address, timeout=2) as s:
            s.sendall(b'{"cmd":"set_state","state":"' + b"x" * 5000 + b'"}\n')
            resp = s.makefile("rb").readline()
        assert b"exceeds" in resp
    finally:
        w.shutdown()


def test_data_io_csv_schema_and_errors(tmp_path):
    from sansqrit.data_io import Field, Schema, apply_schema, convert_units, load_table, profile, snapshot_id
    (tmp_path / "o.csv").write_text("Customer,Qty\nA,3\nB,\nC,x\n", encoding="utf-8")
    rows = load_table("o.csv")
    sch = Schema("orders", [Field("id", "str", aliases=("customer",)), Field("demand", "float", aliases=("qty",))])
    with pytest.raises(ValidationError) as e:
        apply_schema(rows, sch)
    assert "row 2" in str(e.value.details) or "row 2" in str(e.value)
    ok, rep = apply_schema(rows[:1], sch)
    assert ok == [{"id": "A", "demand": 3.0}] and rep.ok and rep.snapshot_id == snapshot_id(ok)
    assert convert_units(5, "km", "m") == 5000
    with pytest.raises(ValidationError):
        convert_units(1, "km", "kg")
    assert profile(rows)["Qty"]["missing"] == 1


def test_legacy_algorithm_labels_warn_and_aliases_do_not():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sq.algorithms.vqe_h2()
        sq.algorithms.vqe_h2_toy()
    cats = [x.category.__name__ for x in w]
    assert cats.count("SansqritMaturityWarning") == 1
    assert sq.algorithms.algorithm_maturity("hhl_solve")["maturity"] == "classical_shortcut"
    assert sq.algorithms.bernstein_vazirani("1101") == [1, 1, 0, 1]
    assert sq.algorithms.simon_algorithm("011") == [0, 1, 1]


def test_auto_backend_never_runs_extended_stabilizer_on_tableau():
    from sansqrit.circuit import Circuit
    e = Circuit(120).H(0).CNOT(0, 1).add("T", 2).add("H", 2).run(backend="auto")
    probs = e.probabilities()
    assert len(probs) == 4 and abs(sum(probs.values()) - 1) < 1e-12


def test_cli_entry_points(capsys, placeholder):
    from sansqrit.cli import main
    assert main(["search", "portfolio"]) == 0
    assert "finance.portfolio_allocation" in capsys.readouterr().out
    assert main(["solve", "optimization.maxcut", "--set", "edges=[[0,1],[1,2],[2,0]]", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["objective"] == 2.0
    assert main(["catalog", "--id", "IND-001"]) == 0
    assert main(["solve", placeholder]) == 1
    assert "SQ-300" in capsys.readouterr().err


def test_cli_convert(tmp_path):
    from sansqrit.cli import main
    from sansqrit.quantum import qft_circuit
    (tmp_path / "q.qasm").write_text(qft_circuit(3).to_qasm2(), encoding="utf-8")
    assert main(["convert", "q.qasm", "q.sqir"]) == 0
    assert main(["convert", "q.sqir", "back.qasm", "--qasm-version", "2"]) == 0
    from sansqrit.quantum import CircuitIR, equivalent
    assert equivalent(CircuitIR.from_qasm((tmp_path / "back.qasm").read_text()), qft_circuit(3))
