"""Alpha 37: the circuit designer and the record of training runs. The page scripts run in Node where it is installed."""
import json
import math
import re
import shutil
import subprocess
from importlib import resources

import numpy as np
import pytest

from sansqrit.errors import JobStateError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.learn_a24 import Model, Turn, convolutional, fit, reuploading
from sansqrit.metrics_a30 import MetricLog
from sansqrit.pages_a37 import Design, design_model, designer_page, model_circuit, read_design, train_logged, training_page, watched
from sansqrit.quantum.circuit_ir import CircuitIR

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node is not installed")


def node(script, name, data):
    path = resources.files("sansqrit").joinpath("web", name)
    code = f"const core = require({json.dumps(str(path))}); const data = JSON.parse(require('fs').readFileSync(0, 'utf8')); console.log(JSON.stringify((() => {{ {script} }})()));"
    run = subprocess.run([NODE, "-e", code], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def block(page, name):
    return json.loads(re.search(rf'<script type="application/json" id="{name}">(.*?)</script>', page, re.S).group(1))


def saved(circuit, values, readout=(0,), z=None):
    d = Design(circuit, dict(values), tuple(readout))
    return json.dumps({"schema": "sansqrit.design/1", "circuit": circuit.to_dict(), "values": dict(values), "readout": list(readout), "result": {"z": list(d.result() if z is None else z)}})


# ---------------------------------------------------------------- designer
@needs_node
def test_page_script_calculates_every_gate_like_python():
    rng, circuits = np.random.default_rng(1), []
    from sansqrit.pages_a37 import _DRAWN
    from sansqrit.quantum.circuit_ir import INSTRUCTION_SET
    for name in sorted(_DRAWN):
        n, p = INSTRUCTION_SET[name]
        for _ in range(3):
            c = CircuitIR(4)
            for q in range(4):
                c.append("U3", [q], rng.uniform(-3, 3, 3))
            c.append(name, [int(q) for q in rng.permutation(4)[:n]], rng.uniform(-3, 3, p))
            c.cx(3, 0)
            circuits.append(c)
    out = node("return data.map(c => { const s = core.simulate(c, {}); return [Array.from(s.re), Array.from(s.im)]; });", "designer.js", [c.to_dict() for c in circuits])
    for c, (re_, im) in zip(circuits, out):
        assert np.abs(np.array(re_) + 1j * np.array(im) - c.statevector()).max() < 1e-12, c.instructions[4]


@needs_node
def test_named_angles_round_trip_between_page_and_python():
    """The row's own case: a turn and an entangler are placed, bound and carried to Python with the same result."""
    script = """
      let serial = 0; const names = new Map();
      const symbol = n => { if (!names.has(n)) names.set(n, {op: "sym", name: n, uid: ++serial}); return names.get(n); };
      let c = data;
      c = core.insert(c, {name: "Rx", qubits: [0], params: [core.parse("2*w0 + x1/4 - pi/8", symbol)]}, 0);
      c = core.insert(c, {name: "RXX", qubits: [0, 1], params: [core.parse("-w1 * (x0 + 1)", symbol)]}, 1);
      c = core.insert(c, {name: "Ry", qubits: [1], params: [core.parse("sin(w0)**2", symbol)]}, 0);
      const values = {w0: 0.3, w1: -0.7, x0: 0.9, x1: 1.4};
      return {schema: "sansqrit.design/1", circuit: c, values, readout: [1], result: {z: core.outcome(c, values).z}};"""
    d = node(script, "designer.js", block(designer_page(CircuitIR(2)), "design")["circuit"])
    design = read_design(json.dumps(d))
    assert [i.name for i in design.circuit] == ["Ry", "Rx", "RXX"]  # a new gate goes before those of its column
    hand = CircuitIR(2).rx(2 * 0.3 + 1.4 / 4 - math.pi / 8, 0).ry(math.sin(0.3) ** 2, 1).rxx(0.7 * 1.9, 0, 1)
    assert np.abs(design.bound().statevector() - hand.statevector()).max() < 1e-12
    assert np.abs(np.array(d["result"]["z"]) - design.result()).max() < 1e-12
    again = block(designer_page(design.circuit, design.values, readout=design.readout), "design")
    assert again["circuit"] == design.circuit.to_dict() and again["values"] == design.values


@needs_node
def test_angle_text_reads_back_and_bad_text_is_refused():
    texts = ["w0", "-w0**2", "(w0 + 1) * -x1", "w0 - (x1 - 2)", "w0 / (2 / x1)", "2**(w0*x1)", "(-w0)**2", "exp(-w0) + cos(pi*x1)", "1e-3*w0", "w0*-1"]
    script = """const s = n => ({op: "sym", name: n, uid: 1}), v = {w0: 0.37, x1: 1.9};
      return data.good.map(t => { const e = core.parse(t, s), u = core.show(e); return [core.value(e, v), core.value(core.parse(u, s), v), u]; })
        .concat(data.bad.map(t => { try { core.parse(t, s); return "accepted " + t; } catch (e) { return "refused"; } }));"""
    out = node(script, "designer.js", {"good": texts, "bad": ["", "w0 +", "(w0", "w0 w1", "sin w0", "alert(1)", "a;b", "__proto__", "constructor.x", "1..2"]})
    env = {"w0": 0.37, "x1": 1.9}
    from sansqrit.quantum.parameters import parse_expression
    for t, (a, b, shown) in zip(texts, out):
        e = parse_expression(t)
        assert a == pytest.approx(e.evaluate({p: env[p.name] for p in e.parameters}), rel=1e-12), t
        assert b == pytest.approx(a, rel=1e-12), (t, shown)
    assert out[len(texts):] == ["refused"] * 10


@needs_node
def test_inserting_keeps_the_order_on_each_wire():
    script = """let c = data;
      const at = core.columns(c), before = core.insert(c, {name: "X", qubits: [1]}, 1), after = core.insert(c, {name: "X", qubits: [1]}, 9);
      return [at, before.instructions.map(g => g.name), after.instructions.map(g => g.name), core.outcome(c, {}).z];"""
    c = CircuitIR(3).h(0).cx(0, 2).ry(0.4, 1).h(0)
    at, before, after, z = node(script, "designer.js", c.to_dict())
    assert at == [0, 1, 2, 2]  # the CNOT passes over wire 1, so the turn stands behind it
    assert before == ["H", "X", "CNOT", "Ry", "H"] and after == ["H", "CNOT", "Ry", "H", "X"]
    assert z == pytest.approx(Design(c, {}, (0,)).result().tolist(), abs=1e-12)


def test_models_go_through_the_designer_and_can_be_trained():
    for model in (reuploading(2, qubits=2, layers=2), convolutional(4), Model("mixed", 3, 2, 2, (Turn("RXX", (0, 2), 0, None, 1, 0.3), Turn("CRy", (1, 0), 1), Turn("Rz", (2,), offset=0.2), Turn("CNOT", (0, 1))), (1,))):
        rng = np.random.default_rng(0)
        w, x = rng.normal(size=model.n_weights), rng.normal(size=(4, model.n_features))
        c = model_circuit(model)
        values = {**{f"w{k}": float(v) for k, v in enumerate(w)}, **{f"x{k}": float(v) for k, v in enumerate(x[0])}}
        values = {p.name: values[p.name] for p in c.parameters}  # "mixed" does not use its feature x0
        design = read_design(saved(c, values, model.readout))
        back, weights = design_model(design)
        assert np.array_equal(weights, w) and back.turns == model.turns
        assert np.abs(back.predict(x, weights) - model.predict(x, w)).max() < 1e-14
        assert abs(design.result()[list(model.readout)].mean() - model.predict(x[:1], w)[0]) < 1e-12
    x = np.linspace(-1, 1, 12)[:, None]
    c = CircuitIR(1).append("Ry", [0], ["w0 + w1*x0"])
    model, _ = design_model(read_design(saved(c, {"w0": 0.1, "w1": 0.2, "x0": 0.0})))
    assert fit(model, x, np.cos(0.4 + 1.3 * x[:, 0]), steps=200)["losses"][-1] < 1e-4


def test_angles_that_cannot_be_trained_are_named():
    for text in ("2*w0", "w0*w1", "w0 + w1", "sin(w0)", "x0*x1", "w0/x0", "w0*x0 + x1"):
        c = CircuitIR(1).append("Ry", [0], [text])
        with pytest.raises(ValidationError):
            design_model(Design(c, {p.name: 0.1 for p in c.parameters}, (0,)))
    with pytest.raises(ValidationError, match="not a gate of trainable"):
        design_model(Design(CircuitIR(1).h(0), {}, (0,)))


def test_design_files_are_checked():
    c = CircuitIR(2).append("Rx", [0], ["w0"]).cx(0, 1)
    good = json.loads(saved(c, {"w0": 0.4}))
    assert read_design(json.dumps(good)).values == {"w0": 0.4}
    changed = json.loads(json.dumps(good))
    changed["values"]["w0"] = 0.5
    with pytest.raises(VerificationError):
        read_design(json.dumps(changed))
    for edit in (lambda d: d.pop("result"), lambda d: d.update(schema="other"), lambda d: d["values"].update(w9=1.0), lambda d: d["values"].update(w0=float("nan")), lambda d: d.update(readout=[5]), lambda d: d["circuit"]["instructions"].append({"name": "Q", "qubits": [0]}), lambda d: d.update(circuit=[])):
        d = json.loads(json.dumps(good))
        edit(d)
        with pytest.raises(ValidationError):
            read_design(json.dumps(d))
    for text in ("", "[]", "3", "{" * 100_000):
        with pytest.raises(ValidationError):
            read_design(text)
    assert block(designer_page(CircuitIR(3)), "design")["circuit"]["n_qubits"] == 3
    with pytest.raises(ValidationError, match="measure"):
        designer_page(CircuitIR(1, 1).measure(0, 0))
    with pytest.raises(ResourceLimitExceeded):
        designer_page(CircuitIR(11))
    with pytest.raises(ValidationError, match="no q"):
        designer_page(c, {"q": 1.0})


# ---------------------------------------------------------------- runs
def _data():
    x = np.random.default_rng(0).uniform(-1, 1, (24, 1))
    return x, np.cos(1.5 * x[:, 0] + 0.3)


def test_page_shows_exactly_what_a_real_run_wrote(tmp_path):
    log = MetricLog(tmp_path / "m.db")
    x, y = _data()
    model = reuploading(1, qubits=1, layers=1)
    r = train_logged(model, x, y, log, "team", "good", steps=30, seed=3)
    page = training_page(log, "team", ["good"])
    run = block(page, "runs")[0]
    events = [e for e in log.read("team", "good") if e.kind == "gauge"]
    drawn = {(f"{c['title']}.{s['name']}" if s["name"] != c["title"] else c["title"], p[0], p[1]) for c in run["charts"] for s in c["series"] for p in s["points"]}
    assert drawn == {(e.name, e.step, e.value) for e in events} and len(drawn) == 120
    assert run["state"] == "Done" and run["skipped"] == run["replaced"] == run["restarts"] == 0
    seen = np.setdiff1d(np.arange(24), r["held_out"])
    first = next(e.value for e in events if e.name == "loss.training")
    start = np.random.default_rng(3).normal(0, 0.5, model.n_weights)
    assert first == pytest.approx(np.mean((model.predict(x[seen], start) - y[seen]) ** 2), rel=1e-12)
    last = [e.value for e in events if e.name == "loss.held-out"][-1]
    assert last < 0.05 and f"{last:.4g}" in page
    log.close()


def test_failures_show_their_reason(tmp_path):
    log = MetricLog(tmp_path / "m.db")
    x, y = _data()

    class Broken(Model):
        calls = 0

        def gradient(self, *a):
            object.__setattr__(self, "calls", self.calls + 1)
            if self.calls == 4:
                raise FloatingPointError("the <device> gave no answer & stopped")
            return super().gradient(*a)
    m = reuploading(1, qubits=1, layers=1)
    with pytest.raises(FloatingPointError):
        train_logged(Broken(m.name, m.n_qubits, m.n_weights, m.n_features, m.turns, m.readout), x, y, log, "team", "bad", steps=30)
    page = training_page(log, "team", ["bad"])
    run = block(page, "runs")[0]
    assert run["state"] == "Failed" and run["reason"] == "FloatingPointError: the <device> gave no answer & stopped"
    assert "FloatingPointError: the &lt;device&gt; gave no answer &amp; stopped" in page and "<device>" not in page
    assert max(p[0] for c in run["charts"] for s in c["series"] for p in s["points"]) == 3  # no value for the step that failed
    with pytest.raises(JobStateError), watched(log, "team", "stopped") as w:
        w.emit("loss", 1.0, step=1)
        log.cancel("team", "stopped")
        w.emit("loss", 0.5, step=2)
    w = log.writer("team", "killed")  # a program that vanished
    w.emit("loss", 2.0, step=1)
    log.writer("team", "empty").end()
    page = training_page(log, "team", ["stopped", "killed", "empty"], refresh=5)
    runs = block(page, "runs")
    assert [r["state"] for r in runs] == ["Cancelled", "No end recorded", "Done"] and "still running, or it was killed" in runs[1]["reason"]
    assert "recorded no measurements" in page and 'http-equiv="refresh" content="5"' in page and runs[2]["charts"] == []
    with pytest.raises(JobStateError):
        training_page(log, "other-team", ["killed"])
    for jobs, more in (("killed", {}), ([], {}), (["killed"], {"refresh": 0})):
        with pytest.raises(ValidationError):
            training_page(log, "team", jobs, **more)
    with pytest.raises(ResourceLimitExceeded):
        training_page(log, "team", ["killed"], max_events=0)
    log.close()


def test_interrupted_training_goes_on_and_says_so(tmp_path):
    x, y = _data()
    model = reuploading(1, qubits=1, layers=1)
    whole = train_logged(model, x, y, MetricLog(tmp_path / "a.db"), "t", "j", steps=25)["weights"]

    class Killed(Model):
        calls = 0

        def gradient(self, *a):
            object.__setattr__(self, "calls", self.calls + 1)
            if self.calls == 18:
                raise SystemExit  # the log is not told: the writer's end is taken away below
            return super().gradient(*a)
    log = MetricLog(tmp_path / "b.db")
    from sansqrit import pages_a37
    end, pages_a37.MetricWriter.end = pages_a37.MetricWriter.end, lambda self, outcome="done": None
    try:
        with pytest.raises(SystemExit):
            train_logged(Killed(model.name, 1, model.n_weights, 1, model.turns, model.readout), x, y, log, "t", "j", steps=25)
    finally:
        pages_a37.MetricWriter.end = end
    with pytest.raises(ValidationError, match="other settings"):
        # Checked before anything is written, but the job then counts as failed, so use a copy of the log.
        copy = MetricLog(tmp_path / "c.db")
        log._db.backup(copy._db)
        train_logged(model, x, y, copy, "t", "j", steps=25, rate=0.2)
    r = train_logged(model, x, y, log, "t", "j", steps=25)
    assert r["first_step"] == 11 and np.array_equal(r["weights"], whole)
    run = block(training_page(log, "t", ["j"]), "runs")[0]
    loss = next(c for c in run["charts"] if c["title"] == "loss")["series"][0]["points"]
    assert run["restarts"] == 1 and run["replaced"] >= 7 * 3 and [p[0] for p in loss] == list(range(1, 26))
    assert "repeated after a restart" in training_page(log, "t", ["j"])
    log.close()


def test_pages_load_nothing_and_cannot_be_broken_out_of(tmp_path):
    log = MetricLog(tmp_path / "m.db")
    w = log.writer("t", "j")
    w.emit("note", "</script><script>alert(1)</script>", kind="state")
    w.emit("shots", 500, kind="counter")
    w.emit("shots", 700, kind="counter")
    w.end()
    page = training_page(log, "t", ["j"])
    c = CircuitIR(1, name="</script><img src=x onerror=alert(1)>").append("Rx", [0], ["w0"])
    for text in (page, designer_page(c)):
        assert text.count("<script") == 2 and "alert(1)</script>" not in text and "<img" not in text
        assert not re.search(r'(src|href)="?https?:', text) and "default-src 'none'" in text
    assert "1,200" in page
    log.close()


@needs_node
def test_axis_marks_are_round_and_cover_the_data():
    ranges = [[0.013, 0.98], [5, 5], [0, 0], [-3.2, 1e4], [1e-9, 3e-9], [-7, -7]]
    for (lo, hi), t in zip(ranges, node("return data.map(r => core.ticks(r[0], r[1]));", "training.js", ranges)):
        assert t[0] <= lo and t[-1] >= hi and 2 <= len(t) <= 12 and np.allclose(np.diff(t), t[1] - t[0])


# ---------------------------------------------------------------- the release
def test_version_and_rows():
    import importlib

    import sansqrit as sq
    from sansqrit import catalog
    from sansqrit.catalog.status_a37 import CHANGES
    from sansqrit.errors import FeatureNotAvailableError
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a37" and len(CHANGES) == 29
    assert all(rows[k]["status"] == v[0] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            try:
                found = importlib.import_module("sansqrit." + module)
            except FeatureNotAvailableError as exc:
                assert module in ("torch_a28", "jax_a28", "keras_a37") and "pip install" in str(exc)
                continue
            assert getattr(found, name)
    for name in ("AutoQML", "designer_page", "embed", "train_gradient", "training_page"):
        assert callable(getattr(sq, name))
